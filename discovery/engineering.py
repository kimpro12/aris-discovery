"""Review, measure and freeze executable experiment recipes."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from .execution import BudgetExceeded
from .monitor import cleanup_disk, diagnose_job_failure, job_log_tail
from .providers import ProviderError


class EngineeringBlocked(RuntimeError):
    """An experiment has not cleared its executable engineering gates."""


_AUDIT_FOCUS = (
    ("mathematical intent and algorithm", "reproducibility and numeric correctness"),
    ("evaluation, baseline fairness and leakage", "edge cases and implementation defects"),
    ("GPU performance and numerical equivalence", "reproducibility and checkpointing"),
    ("adversarial bug finding", "evaluation artifacts and result measurement"),
    ("GPU-specific hardware and throughput", "data sampling and controls"),
)
_BLOCKERS = {"CRITICAL", "HIGH"}
_SEVERITIES = _BLOCKERS | {"MEDIUM", "LOW", "INFO"}
_JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_HF_REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
_NON_HF_PREFIXES = frozenset({"sklearn", "scipy", "torch", "torchvision", "numpy", "xgboost", "lightgbm", "catboost", "statsmodels"})
UNPINNED_CODE_AUDIT_KEYS = frozenset({"auditor_count", "pilot_auditor_count", "skip_redundant_release_audit", "checks_before_audit", "max_high_blocking_cycles", "max_audit_cycles"})
_MODEL_TIER_SUFFIX = re.compile(r"-(?:low|medium|high|xhigh)\Z")


def normalize_pinned_models(models):
    if not isinstance(models, dict):
        return models
    out = {}
    for role, spec in models.items():
        if not isinstance(spec, dict):
            out[role] = spec
            continue
        cleaned = {k: v for k, v in spec.items() if k != "effort"}
        if role in {"executor", "code_auditor"} and isinstance(cleaned.get("model"), str):
            cleaned["model"] = _MODEL_TIER_SUFFIX.sub("", cleaned["model"])
        out[role] = cleaned
    return out
UNPINNED_PERFORMANCE_KEYS = frozenset({
    "enabled",
    "optimize_pilots",
    "min_estimated_gpu_hours_for_optimization",
    "precheck_hf_access",
    "equivalence_abs_tolerance",
    "equivalence_rel_tolerance",
})
_EXECUTION_CONTRACT = {
    "python": "Executable entry points and arguments only, no shell recipes.",
    "working_directory": "The job directory. Use RESEARCH_SOURCE to locate bundled files.",
    "artifact_paths": "Put all generated files in RESEARCH_JOB_DIR or RESEARCH_CHECKPOINT.",
    "results": (
        "Write one finite JSON object at RESEARCH_RESULT. When job.required_metrics is listed, "
        "emit every listed key verbatim at the top level as a finite number and verify them in "
        "the sanity check. Check commands return passed: true on success."
    ),
    "benchmark": (
        "Run comparable warmed representative inputs with the same workload, seed, units and metric definitions. "
        "Record measured throughput and peak_vram_mb (or peak_hbm_mb on TPU, with peak_vram_mb set to measured/estimated HBM MB) "
        "plus the scientific results being compared for equivalence. "
        "Include conditions (sample count, fixture and seed) and throughput_unit to record comparability. "
        "For obvious low-payoff optimization, omit the benchmark and explain why."
    ),
    "gpu_utilization": (
        "When CUDA GPUs (including Colab NVIDIA L4 24GB) are allocated, saturate the target GPU from the first implementation: use "
        "hardware-native precision (bf16/TF32 on L4/Ampere+, fp16 where scientifically safe), cudnn.benchmark=True, "
        "torch.inference_mode(), batched forward/generation sized to 50-80% of free VRAM (SDPA "
        "attention and left-padding for causal LMs), pin_memory=True with non_blocking=True, and "
        "zero per-batch .item()/.cpu()/.numpy() host-device sync stalls inside hot loops."
    ),
    "preflight": (
        "Use CPU checks (use_gpu: false) where scientifically feasible so they run locally in seconds at zero remote cost, "
        "and minimal accelerator checks only when device-specific behavior must be verified."
    ),
}

_TPU_V6E1_CONTRACT_SECTION = (
    "TARGET ACCELERATOR IS GOOGLE CLOUD TPU v6e-1 (Trillium, 32 GB HBM, 918 TFLOPs BF16, 1.6 TB/s, 2x 256x256 MXUs). "
    "Follow these mandatory TorchTPU correctness and saturation rules: "
    "(1) Backend & device: import torch and torch_tpu and use device = torch.device('tpu') (with clean fallback to "
    "torch_xla.core.xla_model.xla_device() ONLY if torch_tpu is absent). NEVER call torch.cuda.* APIs, NEVER use "
    "bitsandbytes/flash_attn/triton/xformers, and NEVER pass device_map='auto' (use device_map='tpu' or explicit .to(device)). "
    "(2) Precision: load models in torch.bfloat16 (Trillium MXU native); never use float16 on TPU; perform final scalar metric "
    "aggregations on CPU in float64 after batched TPU scoring. "
    "(3) Static shapes & zero recompilation: compile hot forward/scoring/train steps with torch.compile(fn, backend='tpu', dynamic=False), "
    "bucket sequence lengths to a small fixed power-of-2 set (e.g. 128, 256, 512, 1024, 2048), pad EVERY batch including the final "
    "partial batch to the exact static (batch_size, bucket_len) with an attention mask and slice away padded rows after transfer, "
    "prefer batch/hidden/seq dimensions that are multiples of 128/256 for MXU alignment, use static KV-cache (cache_implementation='static') "
    "for generation, and avoid data-dependent Python branching / boolean indexing / torch.nonzero inside compiled regions (use torch.where). "
    "(4) Zero sync stalls & HBM saturation: NEVER call .item()/.cpu()/.numpy() per step inside hot loops; accumulate results on TPU or "
    "transfer once per chunk; size static batch_size to utilize 50-80% of 32 GB HBM without HBM OOM. "
    "(5) Preflight checks: write CPU-runnable (use_gpu: false) correctness & sanity tests that validate static-shape bucketing, last-batch "
    "padding/masking equivalence, zero torch.cuda calls in the TPU code path, and exact required_metrics keys so preflight burns 0 Colab units."
)

_GPU_L4_CONTRACT_SECTION = (
    "TARGET ACCELERATOR IS COLAB NVIDIA L4 (Ada Lovelace sm_89, 23.0 GB VRAM, ~53 GB host RAM, ~235 GB disk, native BF16/TF32/SDPA). "
    "Follow these mandatory L4 optimization & memory-safety rules: "
    "(1) Precision & model sizing on 23.0 GB VRAM: load <=7B models (e.g. Qwen2.5-3B/7B, Mistral-7B, MiniLM) in native torch.bfloat16 "
    "with device_map={'': 0} and low_cpu_mem_usage=True (~15 GB for 7B); NEVER load >=14B models in raw bf16/fp16 (14B bf16 = 28 GB, "
    "32B bf16 = 64 GB -> immediate CUDA OOM on 23 GB L4!). Instead, ALWAYS load 14B (~9.5 GB VRAM) and 32B (~19.0 GB VRAM) models with "
    "4-bit NF4 quantization via bitsandbytes (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', "
    "bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)), low_cpu_mem_usage=True, and device_map={'': 0}. "
    "(2) Logit & KV-cache memory hygiene (especially for 32B on 23 GB VRAM): ALWAYS slice hidden_states[:, -1:, :] before lm_head "
    "(or pass logits_to_keep=1) to avoid multi-GB full-vocab logit allocations; ALWAYS run a representative worst-case-length batch-size "
    "probe (falling back down to batch_size=2 or 1 for 32B!) before full evaluation; NEVER call output_hidden_states=True on 7B+ long prompts. "
    "(3) Throughput & cleanup: enable torch.backends.cuda.matmul.allow_tf32=True, torch.backends.cudnn.allow_tf32=True, "
    "torch.backends.cudnn.benchmark=True, attn_implementation='sdpa', torch.inference_mode(), left-padding for causal LMs, "
    "del model, tokenizer; gc.collect(); torch.cuda.empty_cache() between models (and clear HF snapshot cache after finishing huge 14B/32B "
    "models so disk never fills), zero per-batch .item()/.cpu()/.numpy() sync stalls, and CPU-runnable (use_gpu: false) preflight checks."
)


_GPU_T4_CONTRACT_SECTION = (
    "TARGET ACCELERATOR IS COLAB NVIDIA TESLA T4 (Turing sm_75, 15.3 GB VRAM, 12.7 GB host RAM, 235 GB disk). "
    "Follow these mandatory T4 correctness and memory-safety rules: "
    "(1) Precision: Turing sm_75 has native FP16 Tensor Cores and NO native BF16/TF32 — ALWAYS use torch.float16 "
    "(NEVER torch.bfloat16) for models <= 3B (e.g. Qwen2.5-3B, MiniLM, DeBERTa) and cast final metric reductions to float32/float64. "
    "(2) 7B+ LLMs on 15.3 GB VRAM / 12.7 GB Host RAM: NEVER load 7B+ weights in raw fp16/fp32 (causes VRAM or host RAM OOM); "
    "load 7B models with 4-bit NF4 quantization via bitsandbytes (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', "
    "bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)), low_cpu_mem_usage=True, and device_map={'': 0} (~4.8 GB VRAM). "
    "(3) Throughput & memory hygiene: use torch.inference_mode(), torch.backends.cudnn.benchmark=True, attn_implementation='sdpa', "
    "left-padding for causal LMs, batch sizes targeting 50-75% of 15 GB VRAM, del model + gc.collect() + torch.cuda.empty_cache() "
    "between models/arms, zero per-batch .item()/.cpu()/.numpy() host-device sync stalls, and CPU-only (use_gpu: false) preflight checks "
    "whenever feasible so preflight runs locally on VPS at 0 Colab compute units. "
    "(4) Hidden-state probing & long prompts on 7B: NEVER call model(..., output_hidden_states=True) over long prompts on 15.3 GB T4 "
    "(materializing all 28+ layer tensors simultaneously causes CUDA OOM); instead register forward hooks on ONLY the target layers, "
    "immediately slice the needed token position(s), and .detach().cpu() inside the hook, and ALWAYS run a representative worst-case-length "
    "batch-size probe (falling back down to batch_size=2 or 1) before running the full sweep."
)


_GPU_A100_CONTRACT_SECTION = (
    "TARGET ACCELERATOR IS COLAB NVIDIA A100-SXM4-80GB (Ampere sm_80, 81.9 GB VRAM, 167 GB host RAM, 236 GB free disk, "
    "native BF16 + TF32 + SDPA). Follow these mandatory A100-80GB scaling & memory-safety rules: "
    "(1) Precision & model sizing: load <=14B models (e.g. Qwen2.5-7B/14B, Mistral-7B, Gemma-2-9B) in native torch.bfloat16 "
    "with device_map={'': 0} and low_cpu_mem_usage=True; for 24B-32B models (e.g. Qwen2.5-32B-Instruct ~64 GB in bf16), "
    "use torch.bfloat16 with modest batch sizes + logits_to_keep=1 (or slice hidden_states[:, -1:, :] before lm_head to avoid "
    "multi-GB full-vocab logit allocations) OR 4-bit NF4 via bitsandbytes (bnb_4bit_compute_dtype=torch.bfloat16, ~19 GB VRAM) "
    "if long prompts/large batches need extra KV-cache headroom; for 70B+ models always use 4-bit NF4 (~40 GB VRAM). "
    "(2) Throughput & Ampere optimization: enable torch.backends.cuda.matmul.allow_tf32=True, torch.backends.cudnn.allow_tf32=True, "
    "torch.backends.cudnn.benchmark=True, attn_implementation='sdpa', torch.inference_mode(), left-padding for causal LMs, "
    "zero per-batch .item()/.cpu()/.numpy() sync stalls, and representative-length batch-size probing targeting 55-80% of 80 GB VRAM. "
    "(3) Cleanup & disk hygiene (236 GB free): ALWAYS run del model, tokenizer; gc.collect(); torch.cuda.empty_cache() between models; "
    "if loading multiple >=14B models sequentially (each 32B model is ~65 GB on disk), remove previous huge model snapshots from HF cache "
    "after finishing that model so /content never fills 236 GB disk. Keep preflight checks CPU-only (use_gpu: false) where feasible."
)


_GPU_G4_CONTRACT_SECTION = (
    "TARGET ACCELERATOR IS COLAB NVIDIA RTX PRO 6000 BLACKWELL SERVER EDITION (Blackwell sm_120, 97,887 MiB / ~96 GB VRAM, "
    "176 GiB host RAM, 236 GB free disk, CUDA 13.0 / PyTorch 2.14, native BF16 + TF32 + FP8 + SDPA). "
    "Follow these mandatory Blackwell 96 GB scaling & memory-safety rules: "
    "(1) Precision & model sizing on 96 GB VRAM: load ALL <=32B models (e.g. Qwen2.5-3B ~6 GB, 7B ~15 GB, 14B ~28 GB, "
    "32B-Instruct ~64 GB VRAM) NATIVELY in torch.bfloat16 with device_map={'': 0} and low_cpu_mem_usage=True — NO 4-bit "
    "quantization needed for <=32B (32B in BF16 leaves ~32 GB VRAM free for KV-cache and activations!). Only use 4-bit NF4 "
    "via bitsandbytes (bnb_4bit_compute_dtype=torch.bfloat16, ~40 GB VRAM) if running 70B-72B models. "
    "(2) Blackwell throughput & logit hygiene: enable torch.backends.cuda.matmul.allow_tf32=True, "
    "torch.backends.cudnn.allow_tf32=True, torch.backends.cudnn.benchmark=True, attn_implementation='sdpa', "
    "torch.inference_mode(), left-padding for causal LMs, slice hidden_states[:, -1:, :] before lm_head (or pass "
    "logits_to_keep=1) to eliminate multi-GB full-vocab logit allocations on 32B models, run a representative worst-case-length "
    "batch-size probe targeting 55-80% of 96 GB VRAM, and avoid per-batch .item()/.cpu()/.numpy() host-device sync stalls. "
    "(3) Cleanup & 236 GB disk hygiene: ALWAYS run del model, tokenizer; gc.collect(); torch.cuda.empty_cache() between models; "
    "when sweeping multiple large models sequentially (e.g. 14B ~29 GB + 32B ~65 GB on disk), delete completed >=14B HF cache "
    "snapshots before downloading the next huge model so /content never fills 236 GB disk. Keep preflight checks CPU-only "
    "(use_gpu: false) wherever feasible so preflight runs locally on VPS at 0 Colab compute units."
)


def execution_contract_for(hardware):
    """Return an execution contract specialized for local GPU, Colab TPU v6e-1, L4, T4, A100-80GB, or G4 Blackwell 96GB."""
    contract = dict(_EXECUTION_CONTRACT)
    acc_type = (hardware or {}).get("accelerator_type")
    acc_id = (hardware or {}).get("accelerator_id")
    if acc_type == "tpu":
        contract["tpu_v6e1"] = _TPU_V6E1_CONTRACT_SECTION
    elif acc_id == "gpu_l4":
        contract["gpu_l4"] = _GPU_L4_CONTRACT_SECTION
    elif acc_id == "gpu_t4":
        contract["gpu_t4"] = _GPU_T4_CONTRACT_SECTION
    elif acc_id == "gpu_a100":
        contract["gpu_a100"] = _GPU_A100_CONTRACT_SECTION
    elif acc_id == "gpu_g4":
        contract["gpu_g4"] = _GPU_G4_CONTRACT_SECTION
    return contract


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False)


def _fingerprint(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            print(_json(value), file=stream)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _device_precisions(capability):
    types = ["fp32", "fp64"]
    try:
        major, minor = [int(part) for part in capability.split(".")]
    except (ValueError, AttributeError):
        return types
    if (major, minor) >= (5, 3):
        types.append("fp16")
    if major >= 8:
        types.extend(("bf16", "tf32"))
    if (major, minor) >= (8, 9):
        types.append("fp8_hardware")
    return types


def detect_hardware():
    """Probe installed software and physical devices without launching a workload."""
    report = {
        "platform": sys.platform,
        "python": sys.version.split()[0],
        "cpu_cores": os.cpu_count(),
        "total_ram_mb": None,
        "gpus": [],
        "packages": {},
    }
    try:
        report["total_ram_mb"] = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES")) // 2**20
    except (AttributeError, OSError, ValueError):
        pass
    for name in ("torch", "triton", "flash-attn", "xformers", "numpy"):
        try:
            report["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    if "torch" in report["packages"]:
        try:
            result = subprocess.run(
                [sys.executable, "-c", "import torch; print(torch.version.cuda or '')"],
                capture_output=True, text=True, check=True, timeout=12,
            )
            report["torch_cuda_build"] = result.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            report["torch_cuda_build"] = None
    if not shutil.which("nvidia-smi"):
        return report
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,compute_cap,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, check=True, timeout=8,
        )
        for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
            device_id, name, capability, total, free, driver = row
            report["gpus"].append(
                {
                    "index": int(device_id),
                    "name": name,
                    "compute_capability": capability,
                    "total_vram_mb": int(total),
                    "free_vram_mb": int(free),
                    "driver": driver,
                    "hardware_precisions": _device_precisions(capability),
                }
            )
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        report["gpu_probe_error"] = type(exc).__name__
    return report


def _bundle_path(name):
    if not isinstance(name, str) or len(name) > 240 or "\\" in name or "\x00" in name:
        raise EngineeringBlocked("A bundle filename is invalid")
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or path.as_posix() != name or any(
        part in {"..", "."} or part.startswith(".") for part in path.parts
    ):
        raise EngineeringBlocked(f"Invalid bundle path: {name!r}")
    return path


def _recipe(value, files):
    if not isinstance(value, dict):
        raise EngineeringBlocked("A command recipe must be an object")
    script = value.get("script")
    args = value.get("args", [])
    if (
        not isinstance(script, str)
        or not script.endswith(".py")
        or script not in files
        or not isinstance(args, list)
        or any(not isinstance(arg, str) or "\x00" in arg for arg in args)
        or not isinstance(value.get("use_gpu", True), bool)
    ):
        raise EngineeringBlocked("A recipe must name a bundled Python file and valid argument list")
    return {"script": script, "args": args, "use_gpu": value.get("use_gpu", True)}


def _bundle(response):
    files = response.get("files")
    if not isinstance(files, dict) or not files or len(files) > 64:
        raise EngineeringBlocked("Provider response requires 1–64 bundled source files")
    total_bytes = 0
    paths = set()
    for name, content in files.items():
        path = _bundle_path(name)
        paths.add(path)
        if not isinstance(content, str) or "\x00" in content:
            raise EngineeringBlocked(f"File {name!r} must contain UTF-8 text")
        total_bytes += len(content.encode("utf-8"))
    if total_bytes > 500_000 or any(set(path.parents) & paths for path in paths):
        raise EngineeringBlocked("The source bundle is too large or has overlapping paths")
    tests = response.get("tests")
    if not isinstance(tests, list) or not 2 <= len(tests) <= 12:
        raise EngineeringBlocked("Provide 2–12 required correctness and sanity checks")
    valid_tests = []
    for test in tests:
        recipe = _recipe(test, files)
        kind = test.get("kind")
        if kind not in {"correctness", "sanity"}:
            raise EngineeringBlocked("Check kind must be correctness or sanity")
        if recipe["script"] == response.get("script") and recipe["args"] == response.get("args", []):
            raise EngineeringBlocked("The full experiment cannot serve as its own preflight check")
        valid_tests.append({**recipe, "kind": kind})
    if {test["kind"] for test in valid_tests} != {"correctness", "sanity"}:
        raise EngineeringBlocked("Both correctness and sanity checks are required")
    benchmark = response.get("benchmark")
    equivalence = response.get("equivalence_metrics", [])
    if not isinstance(equivalence, list) or any(
        not isinstance(key, str) or not key or key in {"throughput", "peak_vram_mb", "unstable"}
        for key in equivalence
    ) or len(set(equivalence)) != len(equivalence):
        raise EngineeringBlocked("Equivalence metrics must be distinct scientific result fields")
    if benchmark is not None:
        benchmark = _recipe(benchmark, files)
        if not equivalence:
            raise EngineeringBlocked("A benchmark needs scientific equivalence metrics")
        if benchmark["script"] == response.get("script") and benchmark["args"] == response.get("args", []):
            raise EngineeringBlocked("Benchmark recipe must be smaller than the full experiment")
    return {
        **_recipe(response, files),
        "files": files,
        "tests": valid_tests,
        "benchmark": benchmark,
        "equivalence_metrics": equivalence,
        "rationale": str(response.get("rationale", "")),
    }


def _audit_findings(response, files):
    findings = response.get("findings")
    if not isinstance(findings, list):
        raise EngineeringBlocked("Audit must return findings as a list")
    fields = ("finding_id", "severity", "file", "description", "evidence", "scientific_impact", "recommended_fix")
    found = set()
    normalized = []
    for raw in findings:
        if not isinstance(raw, dict) or any(
            not isinstance(raw.get(field), str) or not raw[field].strip() for field in fields
        ):
            raise EngineeringBlocked("Audit contains an incomplete finding")
        finding = dict(raw)
        code = files.get(finding["file"])
        lines = finding.get("line_range")
        line_count = max(1, len(code.splitlines())) if code is not None else 0
        if (
            code is None
            or finding["severity"] not in _SEVERITIES
            or not isinstance(lines, list)
            or len(lines) != 2
            or any(type(line) is not int or line < 1 for line in lines)
        ):
            raise EngineeringBlocked("Audit finding must have a distinct ID, valid severity and source line range")
        lo, hi = (lines[0], lines[1]) if lines[0] <= lines[1] else (lines[1], lines[0])
        finding["line_range"] = [min(lo, line_count), min(hi, line_count)]
        fid = finding["finding_id"]
        if fid in found:
            suffix = 2
            while f"{fid}-{suffix}" in found:
                suffix += 1
            fid = f"{fid}-{suffix}"
            finding["finding_id"] = fid
        found.add(fid)
        normalized.append(finding)
    return normalized


def _equivalent(reference, candidate, absolute, relative):
    if isinstance(reference, bool) or isinstance(candidate, bool):
        return type(reference) is type(candidate) and reference == candidate
    if isinstance(reference, (int, float)) and isinstance(candidate, (int, float)):
        return math.isclose(reference, candidate, rel_tol=relative, abs_tol=absolute)
    if isinstance(reference, list) and isinstance(candidate, list):
        return len(reference) == len(candidate) and all(
            _equivalent(a, b, absolute, relative) for a, b in zip(reference, candidate)
        )
    if isinstance(reference, dict) and isinstance(candidate, dict):
        return reference.keys() == candidate.keys() and all(
            _equivalent(value, candidate[key], absolute, relative) for key, value in reference.items()
        )
    return type(reference) is type(candidate) and reference == candidate


def _numeric(value):
    try:
        return type(value) in {int, float} and math.isfinite(value)
    except OverflowError:
        return False


def _valid_benchmark(metrics, fields, ran_on_gpu):
    return (
        isinstance(metrics, dict)
        and _numeric(metrics.get("throughput"))
        and metrics["throughput"] > 0
        and _numeric(metrics.get("peak_vram_mb"))
        and metrics["peak_vram_mb"] >= 0
        and (not ran_on_gpu or metrics["peak_vram_mb"] > 0)
        and all(field in metrics for field in fields)
    )


def _hf_cache_roots():
    roots = []
    if os.environ.get("HF_HUB_CACHE"):
        roots.append(Path(os.environ["HF_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        roots.append(Path(os.environ["HF_HOME"]) / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    return roots


def _hf_is_cached(repo_id):
    folder = f"models--{repo_id.replace('/', '--')}"
    for base in _hf_cache_roots():
        snaps = base / folder / "snapshots"
        if snaps.is_dir() and any(p.is_file() for p in snaps.rglob("*")):
            return True
    return False


def _extract_hf_repo_ids(models):
    repos = []
    if not isinstance(models, list):
        return repos
    for entry in models:
        if not isinstance(entry, str):
            continue
        for token in re.split(r"[\s,;()\[\]]+", entry.strip()):
            token = token.strip("'\"")
            if not _HF_REPO_ID.fullmatch(token):
                continue
            org = token.split("/", 1)[0].lower()
            if org in _NON_HF_PREFIXES:
                continue
            if token not in repos:
                repos.append(token)
    return repos


def check_hf_model_access(models, *, timeout=5):
    """Return (repo_id, reason) if a specified HuggingFace model is gated and unaccessible."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    headers = {"User-Agent": "aris-discovery/0.1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    for repo_id in _extract_hf_repo_ids(models):
        if _hf_is_cached(repo_id):
            continue
        url = f"https://huggingface.co/api/models/{repo_id}"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in {401, 403}:
                return repo_id, f"HTTP {exc.code} (gated or private model requires HF_TOKEN with approved access)"
            continue
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("gated"):
            if not token:
                return repo_id, "gated HuggingFace model requires HF_TOKEN (not set in environment)"
            probe = urllib.request.Request(
                f"https://huggingface.co/{repo_id}/resolve/main/config.json",
                headers=headers,
                method="HEAD",
            )
            try:
                with urllib.request.urlopen(probe, timeout=timeout):
                    pass
            except urllib.error.HTTPError as exc:
                if exc.code in {401, 403}:
                    return repo_id, f"HTTP {exc.code} (HF_TOKEN lacks approved access to gated model)"
            except (urllib.error.URLError, TimeoutError, OSError):
                pass
    return None


class _Preparation:
    def __init__(self, root, job, provider, runner, config, before_step, exec_lock=None):
        if not isinstance(job.get("id"), str) or not _JOB_ID.fullmatch(job["id"]):
            raise EngineeringBlocked("Experiment ID contains unsupported characters")
        self.job = {key: val for key, val in job.items() if key not in {"script", "args"}}
        self.folder = Path(root) / "engineering" / self.job["id"]
        self.provider = provider
        self.runner = runner
        self.before_step = before_step
        self.exec_lock = exec_lock
        self.config = config.get("performance", {})
        self.audit = config.get("code_audit", {})
        self.monitoring = config.get("monitoring", {})
        self.runner_config = config.get("execution", {})
        self.root = Path(root)
        self.gpus = self.job.get("gpu_ids", self.runner_config.get("gpu_ids", []))
        self.kernel_policy = config.get("models", {})
        self.folder.mkdir(parents=True, exist_ok=True)
        pinned_perf = {k: v for k, v in self.config.items() if k not in UNPINNED_PERFORMANCE_KEYS}
        pinned_audit = {k: v for k, v in self.audit.items() if k not in UNPINNED_CODE_AUDIT_KEYS}
        pinned_models = normalize_pinned_models(self.kernel_policy)
        pinned_job = {k: v for k, v in self.job.items() if k != "heartbeat_seconds"}
        self.context = _fingerprint(
            {"job": pinned_job, "performance": pinned_perf, "audit": pinned_audit,
             "gpu_ids": self.gpus, "models": pinned_models}
        )
        pointer = self.folder / "context.json"
        if pointer.exists() and _read(pointer) != self.context:
            raise EngineeringBlocked("Experiment ID already committed to another specification; use a new ID")
        if not pointer.exists():
            _write(pointer, self.context)
        snapshot = self.folder / "hardware.json"
        if not snapshot.exists():
            if hasattr(self.runner, "target_hardware"):
                _write(snapshot, self.runner.target_hardware(self.job))
            else:
                _write(snapshot, detect_hardware())
        self.hardware = _read(snapshot)
        self.is_remote_colab = self.hardware.get("execution_backend") == "colab" or self.runner_config.get("backend") in {"colab", "hybrid"}
        self.is_tpu = self.hardware.get("accelerator_type") == "tpu"
        if not self.is_remote_colab:
            detected_ids = {gpu["index"] for gpu in self.hardware.get("gpus", [])}
            if set(self.gpus) - detected_ids:
                raise EngineeringBlocked("A requested GPU was absent from the local NVIDIA device probe")

    def _call(self, role, stage, task, payload, *, fresh=False):
        self.before_step()
        path = self.folder / "provider_responses" / f"{stage}.json"
        # Exclude operational prompt prose (execution_contract) from cache fingerprint so harness
        # wording updates never invalidate in-flight resumable engineering stages.
        cache_payload = (
            {k: v for k, v in payload.items() if k != "execution_contract"}
            if isinstance(payload, dict)
            else payload
        )
        request = {"role": role, "task": task, "payload": cache_payload, "fresh": fresh}
        if path.exists():
            cached = _read(path)
            legacy_request = {"role": role, "task": task, "payload": payload, "fresh": fresh}
            if cached["request"] not in {_fingerprint(request), _fingerprint(legacy_request)}:
                raise EngineeringBlocked(f"Provider context for {stage} changed while resuming")
            return cached["response"]
        result = self.provider.ask(role, task, payload, fresh=fresh)
        if not isinstance(result, dict):
            raise EngineeringBlocked(f"Provider returned a non-object for {stage}")
        _write(path, {"request": _fingerprint(request), "response": result})
        return result

    def _build(self, label, task, details):
        response = self._call(
            "executor", f"{label}-{task}", task,
            {"job": self.job, "hardware": self.hardware, "details": details,
             "execution_contract": execution_contract_for(self.hardware)},
        )
        if task == "optimize" and response.get("skip") is True:
            return None, str(response.get("rationale", "Provider deferred optimization"))
        bundle = _bundle(response)
        if self.gpus and not bundle["use_gpu"]:
            raise EngineeringBlocked("An implementation cannot change the experiment's GPU allocation")
        folder = self.folder / label
        manifest = folder / "bundle.json"
        source = folder / "source"
        if not manifest.exists():
            for name, text in bundle["files"].items():
                target = source / name
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_text(text, encoding="utf-8")
            _write(manifest, bundle)
        if _read(manifest) != bundle:
            raise EngineeringBlocked("On-disk source manifest has changed")
        self._verify_source(source, bundle)
        return bundle, source

    @staticmethod
    def _verify_source(source, bundle):
        if source.is_symlink() or not source.is_dir():
            raise EngineeringBlocked("The staged code directory is unavailable or linked")
        all_paths = list(source.rglob("*"))
        if any(path.is_symlink() for path in all_paths):
            raise EngineeringBlocked("Code snapshot contains a symlink")
        if {path.relative_to(source).as_posix() for path in all_paths if not path.is_dir()} != bundle["files"].keys():
            raise EngineeringBlocked("Code snapshot does not match its audited file inventory")
        if any(
            (source / name).read_bytes().decode("utf-8") != content for name, content in bundle["files"].items()
        ):
            raise EngineeringBlocked("Code snapshot was edited after staging")

    def _audits(self, label, bundle, stage):
        if self.job.get("phase") == "pilot" and "pilot_auditor_count" in self.audit:
            requested = self.audit["pilot_auditor_count"]
        else:
            requested = self.audit.get("auditor_count", "adaptive")
        count = requested if requested != "adaptive" else (3 if sum(map(len, bundle["files"].values())) > 24000 else 2)
        if type(count) is not int or not 1 <= count <= len(_AUDIT_FOCUS):
            raise EngineeringBlocked("Set code_audit.auditor_count to adaptive or an integer from 1 to 5")
        focus = [[] for _ in range(count)]
        for index, areas in enumerate(_AUDIT_FOCUS):
            focus[index % count].extend(areas)
        fingerprint = _fingerprint(bundle)

        def inspect(index):
            key = f"{label}-{stage}-{index + 1}"
            payload = {
                "job": self.job, "bundle": bundle, "source_hash": fingerprint,
                "hardware": self.hardware, "focus": focus[index], "stage": stage, "version": label,
                "execution_contract": execution_contract_for(self.hardware),
                "line_range_format": "inclusive [first_line, last_line] in a provided source file",
            }
            response = self._call("code_auditor", key, "audit", payload, fresh=True)
            findings = _audit_findings(response, bundle["files"])
            _write(
                self.folder / "audits" / f"{key}.json",
                {"focus": focus[index], "source_hash": fingerprint,
                 "stage": stage, "fresh_context_requested": True, "findings": findings},
            )
            return findings

        with ThreadPoolExecutor(max_workers=count) as pool:
            reports = list(pool.map(inspect, range(count)))
        return [finding for report in reports for finding in report]

    def _run_recipe(self, label, bundle, source, recipe, *, category):
        self.before_step()
        self._verify_source(source, bundle)
        path = self.folder / category / f"{label}.json"
        if path.exists():
            return _read(path)
        limit_key = "benchmark_timeout_seconds" if category == "benchmarks" else "check_timeout_seconds"
        timeout = min(self.job["timeout_seconds"], self.config.get(limit_key, 40))
        run_id = f"{self.job['id'][:55]}.eng.{self.context[:20]}.{label}"
        job = {
            **self.job,
            "id": run_id, "script": recipe["script"], "args": recipe["args"],
            "timeout_seconds": timeout, "gpu_ids": self.gpus if recipe["use_gpu"] else [],
        }
        if not recipe["use_gpu"]:
            job["target_accelerator"] = "cpu"
        # A checkpoint of the main job belongs to the main recipe.
        job.pop("resume_from", None)
        lock = self.exec_lock if self.exec_lock is not None else contextlib.nullcontext()
        with lock:
            result = self.runner.run(job, source)
        self._verify_source(source, bundle)
        _write(path, result)
        return result

    def _checks(self, label, bundle, source, stage):
        failures = []
        for index, recipe in enumerate(bundle["tests"], 1):
            result = self._run_recipe(
                f"{label}-{stage}-{index}", bundle, source, recipe, category="checks",
            )
            if result.get("status") != "succeeded" or (result.get("metrics") or {}).get("passed") is not True:
                entry = {"recipe": recipe, "result": result}
                diagnosis = diagnose_job_failure(result.get("job_dir"))
                if diagnosis is not None:
                    entry["diagnosis"] = diagnosis
                    if diagnosis["kind"] == "gated_repo":
                        raise EngineeringBlocked(
                            f"Gated model repository requires authentication (HF_TOKEN): {diagnosis['pattern']}"
                        )
                    if diagnosis["kind"] == "disk_full" and self.monitoring.get("auto_cleanup_disk", True):
                        entry["disk_cleanup_actions"] = cleanup_disk(
                            self.root,
                            runner_status=self.runner.status(),
                            target_free_gb=float(self.monitoring.get("target_free_disk_gb", 12)),
                        )
                elif not (result.get("metrics") or {}).get("error"):
                    tail = job_log_tail(result.get("job_dir"))
                    if tail:
                        entry["log_tail"] = tail
                failures.append(entry)
        return failures

    def _benchmark(self, label, bundle, source, *, return_failure=False):
        recipe = bundle["benchmark"]
        if recipe is None:
            return (None, None) if return_failure else None
        result = self._run_recipe(label, bundle, source, recipe, category="benchmarks")
        metrics = result.get("metrics")
        if result.get("status") != "succeeded" or not _valid_benchmark(
            metrics, bundle["equivalence_metrics"], bool(self.gpus and recipe["use_gpu"] and not self.is_tpu)
        ):
            if return_failure and result.get("status") == "failed":
                entry = {"recipe": recipe, "result": result}
                diagnosis = diagnose_job_failure(result.get("job_dir"))
                if diagnosis is not None:
                    entry["diagnosis"] = diagnosis
                else:
                    tail = job_log_tail(result.get("job_dir"))
                    if tail:
                        entry["log_tail"] = tail
                return None, entry
            return (None, None) if return_failure else None
        out = {"metrics": metrics, "elapsed_seconds": result.get("elapsed_seconds")}
        return (out, None) if return_failure else out

    def _blocking_severities(self, cycle):
        limit = self.audit.get("max_high_blocking_cycles")
        if isinstance(limit, int) and limit >= 0 and cycle > limit:
            return {"CRITICAL"}
        return _BLOCKERS

    def _references(self):
        cycles = self.audit.get("max_audit_cycles", 10)
        if type(cycles) is not int or not 1 <= cycles <= 99:
            raise EngineeringBlocked("Set code_audit.max_audit_cycles to an integer from 1 to 99")
        checks_first = bool(self.audit.get("checks_before_audit", False))
        task, details = "implement", {}
        for cycle in range(1, cycles + 1):
            label = f"reference-{cycle:02d}"
            block_levels = self._blocking_severities(cycle)
            bundle, source = self._build(label, task, details)
            if checks_first:
                failures = self._checks(label, bundle, source, "preflight")
                if failures:
                    task, details = "repair", {"bundle": bundle, "failed_checks": failures}
                    continue
                preliminary = self._audits(label, bundle, "preflight")
                blockers = [finding for finding in preliminary if finding["severity"] in block_levels]
                if blockers:
                    task, details = "repair", {"bundle": bundle, "blocking_findings": blockers}
                    continue
            else:
                preliminary = self._audits(label, bundle, "preflight")
                blockers = [finding for finding in preliminary if finding["severity"] in block_levels]
                if blockers:
                    task, details = "repair", {"bundle": bundle, "blocking_findings": blockers}
                    continue
                failures = self._checks(label, bundle, source, "preflight")
                if failures:
                    task, details = "repair", {"bundle": bundle, "failed_checks": failures}
                    continue
            # Skip duplicate release audit on identical unmodified source when configured.
            if not self.audit.get("skip_redundant_release_audit", False):
                final = self._audits(label, bundle, "release")
                blockers = [finding for finding in final if finding["severity"] in block_levels]
                if blockers:
                    task, details = "repair", {"bundle": bundle, "blocking_findings": blockers}
                    continue
            return label, bundle, source
        raise EngineeringBlocked("Audit cycle limit reached with unresolved findings or required-check failures")

    def _choose_implementation(self, label, reference, reference_source):
        if not self.config.get("enabled", True) or reference["benchmark"] is None:
            return label, reference, reference_source, {"outcome": "SKIPPED", "reason": "Disabled or no benchmark supplied"}
        if self.job.get("phase") == "pilot" and not self.config.get("optimize_pilots", True):
            return label, reference, reference_source, {
                "outcome": "SKIPPED", "reason": "Pilot optimization disabled; reference implements direct GPU optimization",
            }
        min_hours = float(self.config.get("min_estimated_gpu_hours_for_optimization", 0.0) or 0.0)
        est_hours = (self.job.get("spec") or {}).get("estimated_gpu_hours")
        if min_hours > 0 and _numeric(est_hours) and est_hours < min_hours:
            return label, reference, reference_source, {
                "outcome": "SKIPPED",
                "reason": f"Estimated runtime ({est_hours:.3f} GPU-h) below optimization threshold ({min_hours:.3f} GPU-h)",
            }
        baseline_result, bench_crash = self._benchmark(label, reference, reference_source, return_failure=True)
        if bench_crash is not None:
            # A real runtime crash in the reference benchmark (e.g. broken model fixture or
            # missing dataset namespace) will also crash the main job; repair it once before launch.
            fix_label = f"{label}-benchfix"
            fixed, fixed_source = self._build(
                fix_label,
                "repair",
                {"bundle": reference, "failed_checks": [bench_crash]},
            )
            failures = self._checks(fix_label, fixed, fixed_source, "preflight")
            if not failures:
                audits = self._audits(fix_label, fixed, "preflight")
                if not any(f["severity"] == "CRITICAL" for f in audits):
                    label, reference, reference_source = fix_label, fixed, fixed_source
                    baseline_result, _ = self._benchmark(label, reference, reference_source, return_failure=True)
        if baseline_result is None:
            return label, reference, reference_source, {
                "outcome": "SKIPPED", "reason": "Reference benchmark failed or lacked usable measurements",
            }
        candidate_label = "optimization"
        candidate, source_or_reason = self._build(
            candidate_label, "optimize",
            {"bundle": reference, "reference_benchmark": baseline_result,
             "min_speedup": self.config.get("min_speedup", 1.05)},
        )
        verdict = {"outcome": "REJECTED", "reference": baseline_result}
        if candidate is None:
            return label, reference, reference_source, {**verdict, "outcome": "SKIPPED", "reason": source_or_reason}
        fixtures = [reference["benchmark"], *reference["tests"]]
        if (
            candidate["benchmark"] != reference["benchmark"]
            or candidate["tests"] != reference["tests"]
            or set(candidate["equivalence_metrics"]) != set(reference["equivalence_metrics"])
            or candidate["use_gpu"] != reference["use_gpu"]
            or any(candidate["files"].get(recipe["script"]) != reference["files"][recipe["script"]]
                   for recipe in fixtures)
        ):
            return label, reference, reference_source, {
                **verdict, "reason": "Candidate changed the benchmark/equivalence contract",
            }
        checks_first = bool(self.audit.get("checks_before_audit", False))
        if not checks_first:
            preliminary = self._audits(candidate_label, candidate, "preflight")
            if any(finding["severity"] in _BLOCKERS for finding in preliminary):
                return label, reference, reference_source, {**verdict, "reason": "Optimization audit reported blockers"}
        source = source_or_reason
        failures = self._checks(candidate_label, candidate, source, "preflight")
        if failures:
            return label, reference, reference_source, {**verdict, "reason": "Candidate failed required checks"}
        candidate_result = self._benchmark(candidate_label, candidate, source)
        if candidate_result is None:
            return label, reference, reference_source, {**verdict, "reason": "Candidate benchmark lacked usable measurements"}
        absolute = self.config.get("equivalence_abs_tolerance", 1e-8)
        relative = self.config.get("equivalence_rel_tolerance", 1e-6)
        baseline = baseline_result["metrics"]
        measured = candidate_result["metrics"]
        if any(
            baseline.get(key) != measured.get(key)
            for key in ("conditions", "throughput_unit")
            if key in baseline or key in measured
        ):
            return label, reference, reference_source, {
                **verdict, "candidate": candidate_result, "reason": "Candidate benchmark workload or units changed",
            }
        speedup = measured["throughput"] / baseline["throughput"]
        if not _numeric(speedup):
            return label, reference, reference_source, {**verdict, "reason": "Throughput ratio was not finite"}
        verdict.update({"candidate": candidate_result, "speedup": speedup})
        if not all(
            _equivalent(baseline[key], measured[key], absolute, relative) for key in reference["equivalence_metrics"]
        ):
            return label, reference, reference_source, {**verdict, "reason": "Scientific outputs diverged from the reference"}
        if speedup < self.config.get("min_speedup", 1.05):
            return label, reference, reference_source, {**verdict, "reason": "Measured speedup fell below configured threshold"}
        if checks_first:
            # Audit only after candidate passes checks, equivalence, and speedup threshold.
            preliminary = self._audits(candidate_label, candidate, "preflight")
            if any(finding["severity"] in _BLOCKERS for finding in preliminary):
                return label, reference, reference_source, {**verdict, "reason": "Optimization audit reported blockers"}
        if not self.audit.get("skip_redundant_release_audit", False):
            final = self._audits(candidate_label, candidate, "release")
            if any(finding["severity"] in _BLOCKERS for finding in final):
                return label, reference, reference_source, {**verdict, "reason": "Optimization release audit reported blockers"}
        return candidate_label, candidate, source, {**verdict, "outcome": "ACCEPTED"}

    def _check_model_access(self):
        if not self.config.get("precheck_hf_access", False):
            return
        if self.kernel_policy.get("executor", {}).get("provider") == "mock":
            return
        models = (self.job.get("spec") or {}).get("models")
        blocked = check_hf_model_access(models)
        if blocked is not None:
            repo_id, reason = blocked
            raise EngineeringBlocked(f"Gated model repository '{repo_id}' unavailable before coding: {reason}")

    def run(self):
        gate = self.folder / "gate.json"
        if gate.exists():
            selected = _read(gate)
            source = self.folder / selected["source_dir"]
            bundle = _read(source.parent / "bundle.json")
            if selected["source_hash"] != _fingerprint(bundle):
                raise EngineeringBlocked("Saved approval no longer matches the staged code")
            self._verify_source(source, bundle)
            return source, bundle
        self._check_model_access()
        reference_label, reference, reference_source = self._references()
        try:
            label, bundle, source, verdict = self._choose_implementation(reference_label, reference, reference_source)
        except (BudgetExceeded, EngineeringBlocked, ProviderError) as exc:
            label, bundle, source = reference_label, reference, reference_source
            verdict = {"outcome": "SKIPPED" if isinstance(exc, (BudgetExceeded, ProviderError)) else "REJECTED", "reason": str(exc)}
        self._verify_source(source, bundle)
        _write(self.folder / "benchmarks" / "decision.json", verdict)
        _write(
            gate,
            {"source_dir": source.relative_to(self.folder).as_posix(), "source_hash": _fingerprint(bundle),
             "script": bundle["script"], "args": bundle["args"], "unresolved_critical": 0, "unresolved_high": 0,
             "checks": "PASS", "passed": True, "audit_scope": label, "optimization": verdict["outcome"]},
        )
        (self.folder / "blocked.json").unlink(missing_ok=True)
        return source, bundle


def prepare(root, job, provider, runner, config, *, before_step=None, exec_lock=None):
    """Return code that passed required checks and independent release audits.

    The caller launches the returned snapshot with the recipe copied into `job`.
    """
    controller = _Preparation(root, job, provider, runner, config, before_step or (lambda: None), exec_lock=exec_lock)
    try:
        source, bundle = controller.run()
    except EngineeringBlocked as exc:
        _write(controller.folder / "blocked.json", {"reason": str(exc)})
        raise
    job.update({"script": bundle["script"], "args": bundle["args"]})
    return source
