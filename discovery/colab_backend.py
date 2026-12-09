"""Google Colab CLI execution backend for TPU v6e-1 and NVIDIA L4 accelerators."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import math
import os
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import uuid
from pathlib import Path

from .execution import (
    BudgetExceeded,
    ExecutionError,
    Runner,
    _JOB_ID,
    _connect,
    _json,
    _positive,
    _read_metrics,
    _transaction,
)

COLAB_ACCELERATORS = {
    "tpu_v6e1": {
        "cli_flag": "--tpu",
        "cli_value": "V6E1",
        "variant": "TPU",
        "kind": "tpu",
        "display_name": "Google Cloud TPU v6e-1 (Trillium)",
        "hbm_mb": 32768,
        "usable_hbm_mb": 32000,
        "hbm_bandwidth_gbps": 1638,
        "bf16_tflops": 918,
        "mxu_shape": [256, 256],
        "mxu_count": 2,
        "hardware_precisions": ["bf16", "fp32", "int8"],
    },
    "tpu_v5e1": {
        "cli_flag": "--tpu",
        "cli_value": "V5E1",
        "variant": "TPU",
        "kind": "tpu",
        "display_name": "Google Cloud TPU v5e-1",
        "hbm_mb": 16384,
        "usable_hbm_mb": 15800,
        "hbm_bandwidth_gbps": 819,
        "bf16_tflops": 197,
        "mxu_shape": [128, 128],
        "mxu_count": 4,
        "hardware_precisions": ["bf16", "fp32", "int8"],
    },
    "gpu_l4": {
        "cli_flag": "--gpu",
        "cli_value": "L4",
        "variant": "GPU",
        "kind": "gpu",
        "display_name": "NVIDIA L4",
        "compute_capability": "8.9",
        "total_vram_mb": 23034,
        "free_vram_mb": 22500,
        "hardware_precisions": ["fp32", "fp64", "fp16", "bf16", "tf32", "fp8_hardware"],
    },
    "gpu_t4": {
        "cli_flag": "--gpu",
        "cli_value": "T4",
        "variant": "GPU",
        "kind": "gpu",
        "display_name": "NVIDIA T4",
        "compute_capability": "7.5",
        "total_vram_mb": 15360,
        "free_vram_mb": 14800,
        "hardware_precisions": ["fp32", "fp64", "fp16"],
    },
    "gpu_a100": {
        "cli_flag": "--gpu",
        "cli_value": "A100",
        "variant": "GPU",
        "kind": "gpu",
        "display_name": "NVIDIA A100-SXM4-80GB",
        "compute_capability": "8.0",
        "total_vram_mb": 81920,
        "free_vram_mb": 80000,
        "hardware_precisions": ["fp32", "fp64", "fp16", "bf16", "tf32"],
    },
    "gpu_h100": {
        "cli_flag": "--gpu",
        "cli_value": "H100",
        "variant": "GPU",
        "kind": "gpu",
        "display_name": "NVIDIA H100-80GB",
        "compute_capability": "9.0",
        "total_vram_mb": 81920,
        "free_vram_mb": 80000,
        "hardware_precisions": ["fp32", "fp64", "fp16", "bf16", "tf32", "fp8_hardware"],
    },
    "gpu_g4": {
        "cli_flag": "--gpu",
        "cli_value": "G4",
        "variant": "GPU",
        "kind": "gpu",
        "display_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "compute_capability": "12.0",
        "total_vram_mb": 97887,
        "free_vram_mb": 96500,
        "hardware_precisions": ["fp32", "fp64", "fp16", "bf16", "tf32", "fp8_hardware"],
    },
}

_CUDA_ONLY_RE = re.compile(
    r"\b(?:bitsandbytes|bnb|nf4|4-?bit|8-?bit|qlora|triton|flash[-_]?attn|xformers|"
    r"tabpfn|vllm|awq|gptq|cuda[-_]?only|cugraph|cuml|cupy|exllamav2)\b",
    re.IGNORECASE,
)
_HEAVY_LLM_RE = re.compile(
    r"(?:7b|8b|9b|12b|13b|14b|qwen2\.5|qwen3|llama-?3|mistral-?7b|gemma-?2|deepseek)",
    re.IGNORECASE,
)
_BALANCE_RE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_RATE_RE = re.compile(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_ACTIVE_RE = re.compile(r"Active assignments:\s*(\d+)", re.IGNORECASE)
_SESSION_LINE_RE = re.compile(
    r"^\[([^\]]+)\]\s+(\S+)\s+\|\s+Hardware:\s*([^|]+)\|\s+Shape:\s*([^|]+)\|\s+Variant:\s*(\S+)",
    re.IGNORECASE,
)
_RETRY_AFTER_RE = re.compile(r"Retry-After\s*[:=]\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_AUTH_ERROR_RE = re.compile(
    r"\b(?:401|403|unauthorized|forbidden|permission denied|invalid_grant|access denied)\b|"
    r"failed to obtain valid adc|not authenticated",
    re.IGNORECASE,
)
_QUOTA_ERROR_RE = re.compile(
    r"\b(?:412|toomanyassignmentserror|quota exceeded|insufficient compute units|"
    r"out of compute units|no compute units|balance is 0)\b",
    re.IGNORECASE,
)
_RATE_LIMIT_RE = re.compile(r"\b(?:429|too many requests|rate[- ]?limit)\b", re.IGNORECASE)
_TIMEOUT_RE = re.compile(
    r"\b(?:timed out|timeout|readtimeout|connecttimeout|connectionerror|"
    r"connection aborted|connection reset)\b",
    re.IGNORECASE,
)
_SERVER_5XX_RE = re.compile(
    r"\b(?:500|502|503|504|service unavailable|bad gateway|internal server error|gateway timeout)\b",
    re.IGNORECASE,
)
_HTTP_400_RE = re.compile(r"\b(?:http\s*400|400\s+bad request|bad request)\b", re.IGNORECASE)
_RESOURCE_400_RE = re.compile(
    r"\b(?:capacity|unavailable|exhausted|no available|resource|overloaded|busy|slot)\b",
    re.IGNORECASE,
)
_GLOBAL_ALLOC_LOCK = threading.Lock()


def classify_allocation_error(text: str, *, returncode: int = 1, balance: float | None = None) -> dict:
    """Classify a Colab allocation error into permanent, rate-limited, timeout, 5xx, or retryable."""
    msg = (text or "").strip()
    if balance is not None and balance <= 0:
        return {
            "kind": "quota_exhausted",
            "permanent": True,
            "is_rate_limited": False,
            "is_timeout": False,
            "retry_after": None,
            "detail": f"Compute unit balance exhausted ({balance})",
        }
    if _AUTH_ERROR_RE.search(msg):
        return {
            "kind": "auth_error",
            "permanent": True,
            "is_rate_limited": False,
            "is_timeout": False,
            "retry_after": None,
            "detail": msg[-300:],
        }
    if _QUOTA_ERROR_RE.search(msg):
        return {
            "kind": "quota_exhausted",
            "permanent": True,
            "is_rate_limited": False,
            "is_timeout": False,
            "retry_after": None,
            "detail": msg[-300:],
        }
    if _RATE_LIMIT_RE.search(msg):
        m = _RETRY_AFTER_RE.search(msg)
        retry_after = float(m.group(1)) if m else None
        return {
            "kind": "rate_limited",
            "permanent": False,
            "is_rate_limited": True,
            "is_timeout": False,
            "retry_after": retry_after,
            "detail": msg[-300:],
        }
    if _TIMEOUT_RE.search(msg):
        return {
            "kind": "timeout",
            "permanent": False,
            "is_rate_limited": False,
            "is_timeout": True,
            "retry_after": None,
            "detail": msg[-300:],
        }
    if _SERVER_5XX_RE.search(msg):
        return {
            "kind": "server_5xx",
            "permanent": False,
            "is_rate_limited": False,
            "is_timeout": False,
            "retry_after": None,
            "detail": msg[-300:],
        }
    if _HTTP_400_RE.search(msg):
        retryable = bool(_RESOURCE_400_RE.search(msg))
        return {
            "kind": "unavailable_400" if retryable else "bad_request",
            "permanent": not retryable,
            "is_rate_limited": False,
            "is_timeout": False,
            "retry_after": None,
            "detail": msg[-300:],
        }
    return {
        "kind": "unavailable",
        "permanent": False,
        "is_rate_limited": False,
        "is_timeout": False,
        "retry_after": None,
        "detail": msg[-300:] or f"returncode={returncode}",
    }


def acceptable_accelerators_for(target: str, colab_cfg: dict | None = None) -> list[str]:
    """Return ordered acceptable Colab accelerators compatible with the job's target architecture."""
    cfg = colab_cfg or {}
    enabled = [a for a in cfg.get("accelerators", ["tpu_v6e1", "gpu_l4"]) if a in COLAB_ACCELERATORS]
    if target not in COLAB_ACCELERATORS:
        return [target]
    kind = COLAB_ACCELERATORS[target]["kind"]
    if kind == "tpu":
        # TPU code (TorchTPU / static shapes) must strictly stay on matching TPU targets.
        tpu_order = cfg.get("tpu_acceptable_accelerators")
        if isinstance(tpu_order, list) and tpu_order:
            out = [a for a in tpu_order if a in COLAB_ACCELERATORS and COLAB_ACCELERATORS[a]["kind"] == "tpu"]
            if out:
                return out
        return [target]
    # For CUDA GPU jobs, allow upgrading to larger enabled GPUs if target tier is congested.
    tier_map = {
        "gpu_t4": ("gpu_t4", "gpu_l4", "gpu_a100", "gpu_h100", "gpu_g4"),
        "gpu_l4": ("gpu_l4", "gpu_a100", "gpu_h100", "gpu_g4"),
        "gpu_a100": ("gpu_a100", "gpu_h100", "gpu_g4"),
        "gpu_h100": ("gpu_h100", "gpu_g4"),
        "gpu_g4": ("gpu_g4",),
    }
    candidates = [a for a in tier_map.get(target, (target,)) if a in enabled]
    return candidates or [target]


def session_matches_accelerator(session: dict, accelerator: str) -> bool:
    """Verify whether a parsed `colab sessions` entry matches the requested Colab accelerator."""
    spec = COLAB_ACCELERATORS.get(accelerator)
    if not spec or not isinstance(session, dict):
        return False
    hw = str(session.get("hardware", "")).upper()
    var = str(session.get("variant", "")).upper()
    return var == spec["variant"].upper() and spec["cli_value"].upper() in hw


def detect_colab_hardware(accelerator: str) -> dict:
    """Return a structured hardware profile for a Colab TPU v6e-1 or GPU target."""
    if accelerator == "cpu":
        return {
            "platform": "linux",
            "execution_backend": "local_cpu",
            "accelerator_type": "cpu",
            "accelerator_id": "cpu",
            "cpu_cores": os.cpu_count(),
            "gpus": [],
            "tpus": [],
            "packages": {},
        }
    spec = COLAB_ACCELERATORS.get(accelerator)
    if spec is None:
        raise ExecutionError(f"Unsupported Colab accelerator: {accelerator!r}")
    if spec["kind"] == "tpu":
        return {
            "platform": "linux-colab",
            "execution_backend": "colab",
            "accelerator_type": "tpu",
            "accelerator_id": accelerator,
            "colab_variant": spec["cli_value"],
            "cpu_cores": 44 if accelerator == "tpu_v6e1" else 24,
            "total_ram_mb": 176000 if accelerator == "tpu_v6e1" else 48000,
            "gpus": [],
            "tpus": [
                {
                    "index": 0,
                    "name": spec["display_name"],
                    "architecture": accelerator,
                    "hbm_mb": spec["hbm_mb"],
                    "usable_hbm_mb": spec["usable_hbm_mb"],
                    "hbm_bandwidth_gbps": spec["hbm_bandwidth_gbps"],
                    "bf16_tflops": spec["bf16_tflops"],
                    "mxu_shape": list(spec["mxu_shape"]),
                    "mxu_count": spec["mxu_count"],
                    "hardware_precisions": list(spec["hardware_precisions"]),
                    "pytorch_backend": "torch_tpu",
                    "fallback_backend": "torch_xla",
                    "device_string": "tpu",
                }
            ],
            "packages": {
                "torch_tpu": "colab-bootstrap",
                "transformers": "colab-bootstrap",
                "datasets": "colab-bootstrap",
                "accelerate": "colab-bootstrap",
            },
        }
    ram_by_gpu = {
        "gpu_t4": 13000,
        "gpu_l4": 53000,
        "gpu_a100": 85000,
        "gpu_h100": 167000,
        "gpu_g4": 180224,
    }
    disk_by_gpu = {
        "gpu_t4": 235,
        "gpu_l4": 235,
        "gpu_a100": 113,
        "gpu_h100": 236,
        "gpu_g4": 236,
    }
    cores_by_gpu = {
        "gpu_t4": 2,
        "gpu_l4": 12,
        "gpu_a100": 12,
        "gpu_h100": 24,
        "gpu_g4": 24,
    }
    return {
        "platform": "linux-colab",
        "execution_backend": "colab",
        "accelerator_type": "gpu",
        "accelerator_id": accelerator,
        "colab_variant": spec["cli_value"],
        "cpu_cores": cores_by_gpu.get(accelerator, 12),
        "total_ram_mb": ram_by_gpu.get(accelerator, 53000),
        "disk_free_gb": disk_by_gpu.get(accelerator, 110),
        "tpus": [],
        "gpus": [
            {
                "index": 0,
                "name": spec["display_name"],
                "compute_capability": spec["compute_capability"],
                "total_vram_mb": spec["total_vram_mb"],
                "free_vram_mb": spec["free_vram_mb"],
                "driver": "colab-managed",
                "hardware_precisions": list(spec["hardware_precisions"]),
            }
        ],
        "packages": {
            "torch": "colab-preinstalled",
            "transformers": "colab-bootstrap",
            "datasets": "colab-bootstrap",
            "accelerate": "colab-bootstrap",
        },
    }


def _job_text_blob(job: dict) -> str:
    spec = job.get("spec") or {}
    parts = [
        json.dumps(spec.get("models") or [], ensure_ascii=False),
        str(spec.get("scientific_question") or ""),
        json.dumps(spec.get("minimum_viable_configuration") or {}, ensure_ascii=False),
        json.dumps(spec.get("required_controls") or [], ensure_ascii=False),
        str(spec.get("model_selection_justification") or ""),
    ]
    return "\n".join(parts)


def route_accelerator(job: dict, colab_cfg: dict | None = None) -> str:
    """Route a job to 'cpu' (local VPS, 0 units), 'gpu_l4' (lightweight/CUDA-only), or 'tpu_v6e1' (heavy)."""
    cfg = colab_cfg or {}
    allowed = [a for a in cfg.get("accelerators", ["tpu_v6e1", "gpu_l4"]) if a in COLAB_ACCELERATORS]
    if not allowed:
        allowed = ["tpu_v6e1", "gpu_l4"]

    spec = job.get("spec") or {}
    mvc = spec.get("minimum_viable_configuration") or {}

    # 1. Explicit CPU-only jobs or CPU preflight checks always run locally on VPS (0 Colab units).
    if job.get("gpu_ids") == [] or mvc.get("use_gpu") is False:
        return "cpu"

    # 2. Explicit job-level target accelerator override (also inherited by .eng. checks/benchmarks).
    explicit = job.get("target_accelerator") or mvc.get("target_accelerator")
    if isinstance(explicit, str):
        explicit_norm = explicit.strip().lower()
        if explicit_norm == "cpu":
            return "cpu"
        if explicit_norm in COLAB_ACCELERATORS and explicit_norm in allowed:
            return explicit_norm

    blob = _job_text_blob(job)
    has_l4 = "gpu_l4" in allowed
    has_tpu = "tpu_v6e1" in allowed
    gpu_choices = [a for a in allowed if COLAB_ACCELERATORS[a]["kind"] == "gpu"]
    tpu_choices = [a for a in allowed if COLAB_ACCELERATORS[a]["kind"] == "tpu"]

    # 3. CUDA-only libraries (bitsandbytes 4-bit/8-bit, triton, flash-attn, xformers, TabPFN, vLLM) -> GPU.
    if _CUDA_ONLY_RE.search(blob) and gpu_choices:
        return "gpu_l4" if has_l4 else gpu_choices[0]

    # 4. Global default accelerator override if not 'auto'.
    default_acc = str(cfg.get("default_accelerator", "auto")).strip().lower()
    if default_acc != "auto" and default_acc in allowed:
        return default_acc

    # 5. Smart workload routing: TPU v6e-1 for heavy BF16/LLM/multi-seed, L4 for lightweight GPU jobs.
    l4_threshold = float(cfg.get("l4_max_estimated_gpu_hours", 0.25))
    est_hours = spec.get("estimated_gpu_hours")
    est_val = float(est_hours) if isinstance(est_hours, (int, float)) and math.isfinite(est_hours) else None
    num_seeds = spec.get("num_seeds")
    seeds_val = int(num_seeds) if isinstance(num_seeds, int) else 1
    has_heavy_llm = bool(_HEAVY_LLM_RE.search(blob))

    if has_tpu:
        if has_heavy_llm:
            return "tpu_v6e1"
        if est_val is not None and est_val > l4_threshold:
            return "tpu_v6e1"
        if job.get("phase") == "research" and seeds_val >= 4 and (est_val is None or est_val > 0.15):
            return "tpu_v6e1"
    if has_l4:
        return "gpu_l4"
    if tpu_choices:
        return tpu_choices[0]
    return allowed[0]


def parse_colab_usage(text: str) -> dict:
    """Parse `colab usage` output into structured compute unit balance and burn rate."""
    bal = _BALANCE_RE.search(text or "")
    rate = _RATE_RE.search(text or "")
    active = _ACTIVE_RE.search(text or "")
    return {
        "balance": float(bal.group(1)) if bal else None,
        "rate_per_hour": float(rate.group(1)) if rate else None,
        "active_assignments": int(active.group(1)) if active else None,
    }


def parse_colab_sessions(text: str) -> list[dict]:
    """Parse `colab sessions` output into a list of active sessions."""
    sessions = []
    for line in (text or "").splitlines():
        m = _SESSION_LINE_RE.match(line.strip())
        if not m:
            continue
        sessions.append(
            {
                "name": m.group(1).strip(),
                "endpoint": m.group(2).strip(),
                "hardware": m.group(3).strip(),
                "shape": m.group(4).strip(),
                "variant": m.group(5).strip().upper(),
            }
        )
    return sessions


def _build_remote_driver(
    *,
    remote_dir: str,
    bundle_path: str,
    script_rel: str,
    args: list[str],
    timeout_seconds: float,
    accelerator: str,
    packages: list[str],
    install_torch_tpu: bool,
) -> str:
    """Generate a self-contained Python bootstrapper executed via `colab exec -f`."""
    payload = {
        "remote_dir": remote_dir,
        "bundle_path": bundle_path,
        "script_rel": script_rel,
        "args": args,
        "timeout_seconds": float(timeout_seconds),
        "accelerator": accelerator,
        "packages": list(packages),
        "install_torch_tpu": bool(install_torch_tpu),
    }
    return f"""import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

CFG = json.loads({json.dumps(json.dumps(payload, ensure_ascii=False))})
REMOTE_DIR = Path(CFG["remote_dir"])
SOURCE_DIR = REMOTE_DIR / "source"
JOB_DIR = REMOTE_DIR / "job"
CKPT_DIR = JOB_DIR / "checkpoint"
RESULT_PATH = JOB_DIR / "result.json"
HEARTBEAT_PATH = JOB_DIR / "heartbeat"
LOG_PATH = REMOTE_DIR / "output.log"
META_PATH = REMOTE_DIR / "meta.json"
BUNDLE_PATH = Path(CFG["bundle_path"])
CKPT_ARCHIVE = REMOTE_DIR / "checkpoint.tar.gz"

SOURCE_DIR.mkdir(parents=True, exist_ok=True)
JOB_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

with tarfile.open(BUNDLE_PATH, "r:gz") as tar:
    for member in tar.getmembers():
        dest = (REMOTE_DIR / member.name).resolve()
        if not str(dest).startswith(str(REMOTE_DIR.resolve())):
            raise RuntimeError(f"Unsafe archive member: {{member.name}}")
    tar.extractall(REMOTE_DIR)

def _ensure_packages():
    import importlib
    if CFG["install_torch_tpu"]:
        try:
            importlib.import_module("torch_tpu")
            print("[colab-driver] torch_tpu already available", flush=True)
        except Exception:
            print("[colab-driver] Installing torch_tpu...", flush=True)
            proc = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "torch-tpu",
                 "--extra-index-url", "https://download.pytorch.org/whl/cpu"],
                capture_output=True, text=True, check=False,
            )
            if proc.returncode != 0:
                print("[colab-driver] torch-tpu install warning:", (proc.stderr or proc.stdout)[-400:], flush=True)
    missing = []
    import_map = {{
        "huggingface-hub": "huggingface_hub",
        "scikit-learn": "sklearn",
        "sentence-transformers": "sentence_transformers",
        "pyyaml": "yaml",
    }}
    for pkg in CFG["packages"]:
        base = pkg.split("==")[0].split(">=")[0].split("<=")[0].split("[")[0].strip()
        mod_name = import_map.get(base.lower(), base.replace("-", "_"))
        try:
            importlib.import_module(mod_name)
        except Exception:
            missing.append(pkg)
    if missing:
        print(f"[colab-driver] Installing missing packages: {{missing}}", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", *missing],
            check=False,
        )

_ensure_packages()

hw_info = {{"accelerator": CFG["accelerator"], "python": sys.version.split()[0]}}
if CFG["accelerator"].startswith("tpu"):
    try:
        import torch
        hw_info["torch"] = torch.__version__
        try:
            import torch_tpu  # noqa: F401
            hw_info["tpu_backend"] = "torch_tpu"
            hw_info["tpu_available"] = True
        except Exception as e1:
            hw_info["torch_tpu_error"] = str(e1)
            try:
                import torch_xla.core.xla_model as xm
                hw_info["tpu_backend"] = "torch_xla"
                hw_info["xla_device"] = str(xm.xla_device())
            except Exception as e2:
                hw_info["torch_xla_error"] = str(e2)
    except Exception as e:
        hw_info["torch_error"] = str(e)
else:
    try:
        import torch
        hw_info["torch"] = torch.__version__
        hw_info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            hw_info["gpu_name"] = torch.cuda.get_device_name(0)
            hw_info["bf16_supported"] = torch.cuda.is_bf16_supported()
    except Exception as e:
        hw_info["torch_error"] = str(e)
print("[colab-driver] Hardware:", json.dumps(hw_info), flush=True)

env = os.environ.copy()
env.update({{
    "RESEARCH_JOB_ID": os.environ.get("RESEARCH_JOB_ID", "colab-job"),
    "RESEARCH_SOURCE": str(SOURCE_DIR),
    "RESEARCH_JOB_DIR": str(JOB_DIR),
    "RESEARCH_CHECKPOINT": str(CKPT_DIR),
    "RESEARCH_RESULT": str(RESULT_PATH),
    "RESEARCH_HEARTBEAT": str(HEARTBEAT_PATH),
    "RESEARCH_ACCELERATOR": CFG["accelerator"],
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONUNBUFFERED": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "HF_HOME": env.get("HF_HOME", "/content/hf_cache"),
}})
if CFG["accelerator"].startswith("tpu"):
    env.setdefault("TORCH_TPU_DEFER_AND_FUSE", "1")
    env.setdefault("PJRT_DEVICE", "TPU")
    env.setdefault("XLA_USE_BF16", "1")
else:
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

script_path = SOURCE_DIR / CFG["script_rel"]
cmd = [sys.executable, str(script_path), *CFG["args"]]
started = time.monotonic()
timed_out = False
returncode = 1
with LOG_PATH.open("w", encoding="utf-8", buffering=1) as log_fh:
    proc = subprocess.Popen(
        cmd,
        cwd=str(JOB_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    deadline = started + CFG["timeout_seconds"]
    try:
        for line in proc.stdout:
            log_fh.write(line)
            sys.stdout.write(line)
            sys.stdout.flush()
            if time.monotonic() > deadline:
                timed_out = True
                proc.kill()
                break
        remaining = max(1.0, deadline - time.monotonic())
        returncode = proc.wait(timeout=remaining)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        proc.wait(timeout=15)
        returncode = -9

elapsed = round(time.monotonic() - started, 3)
has_checkpoint = any(CKPT_DIR.rglob("*"))
if has_checkpoint:
    with tarfile.open(CKPT_ARCHIVE, "w:gz") as tar:
        tar.add(CKPT_DIR, arcname=".")

meta = {{
    "returncode": returncode,
    "elapsed_seconds": elapsed,
    "timed_out": timed_out,
    "has_result": RESULT_PATH.is_file(),
    "has_checkpoint": has_checkpoint,
    "hardware": hw_info,
}}
META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("[colab-driver] Done:", json.dumps(meta), flush=True)
"""


def _safe_extract_tar(archive: Path, target_dir: Path) -> None:
    target = Path(target_dir).resolve()
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            dest = (target / member.name).resolve()
            if not dest.is_relative_to(target):
                raise ExecutionError(f"Unsafe archive member path: {member.name!r}")
        tar.extractall(target)


class ColabRunner:
    """Budgeted Colab CLI runner supporting TPU v6e-1, NVIDIA L4, and local VPS CPU jobs."""

    def __init__(
        self,
        root,
        limits,
        *,
        colab_cfg=None,
        storage=None,
        cli_runner=None,
        sleep_fn=None,
        rand_fn=None,
        clock_fn=None,
    ):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.database = self.root / "execution.sqlite3"
        self.limits = dict(limits or {})
        self.colab_cfg = dict(colab_cfg or {})
        self.storage = storage
        self._cli_runner = cli_runner
        self._sleep = sleep_fn or time.sleep
        self._rand = rand_fn or random.uniform
        self._clock = clock_fn or time.monotonic
        self.backend_mode = str(self.limits.get("backend", "colab"))
        self.gpus = list(self.limits.get("gpu_ids", [0]))
        self.parallel = int(self.limits.get("max_parallel_jobs", 1))
        self.max_timeout = _positive(
            self.limits.get("max_job_timeout_seconds", 14400),
            "max_job_timeout_seconds",
        )
        self.caps = {
            "total": float(self.limits.get("max_total_gpu_hours", 48)),
            "pilot": float(self.limits.get("max_total_pilot_gpu_hours", 8)),
            "hypothesis": float(self.limits.get("max_hypothesis_gpu_hours", 24)),
            "round": float(self.limits.get("max_round_gpu_hours", 8)),
        }
        self.max_compute_units = float(self.colab_cfg.get("max_total_compute_units", 800))
        self.auth = str(self.colab_cfg.get("auth", "adc"))
        self.binary = str(self.colab_cfg.get("binary", "colab"))
        self.session_config_path = self.root / "colab_sessions.json"
        self.auto_stop_after_job = bool(self.colab_cfg.get("auto_stop_after_job", True))
        self.attach_existing_session = bool(self.colab_cfg.get("attach_existing_session", True))
        self.high_mem = bool(self.colab_cfg.get("high_mem", False))
        self.kernel_warmup_seconds = float(self.colab_cfg.get("kernel_warmup_seconds", 5.0))
        self.request_timeout = int(self.colab_cfg.get("request_timeout_seconds", 120))
        self.assign_retries = int(self.colab_cfg.get("assign_retries", 0))
        self.retry_initial_delay = float(self.colab_cfg.get("retry_initial_delay_seconds", 180))
        self.retry_backoff_multiplier = float(self.colab_cfg.get("retry_backoff_multiplier", 1.5))
        self.retry_max_delay = float(self.colab_cfg.get("retry_max_delay_seconds", 1200))
        self.retry_jitter = float(self.colab_cfg.get("retry_jitter_fraction", 0.2))
        self.retry_max_total = float(self.colab_cfg.get("retry_max_total_seconds", 86400))
        self.rate_limit_wait = float(self.colab_cfg.get("rate_limit_default_wait_seconds", 1800))
        self._active_sessions: dict[str, str] = {}
        self._in_flight_jobs: set[str] = set()
        self._lock = threading.Lock()
        self._gpu_semaphore = threading.BoundedSemaphore(max(1, self.parallel))

        # Local CPU runner handles CPU-only jobs & CPU preflight checks at 0 compute units.
        cpu_limits = dict(self.limits)
        cpu_limits["backend"] = "local"
        cpu_limits["gpu_ids"] = []
        self._local_cpu_runner = Runner(self.root / "local_cpu", cpu_limits)

        with contextlib.closing(_connect(self.database)) as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS controls (
                    name TEXT PRIMARY KEY, value INTEGER NOT NULL
                );
                INSERT OR IGNORE INTO controls VALUES ('stopped', 0);
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    spec TEXT NOT NULL,
                    job_dir TEXT NOT NULL,
                    status TEXT NOT NULL,
                    accelerator TEXT NOT NULL DEFAULT 'tpu_v6e1',
                    reserved REAL NOT NULL,
                    billed REAL NOT NULL DEFAULT 0,
                    compute_units REAL NOT NULL DEFAULT 0,
                    token TEXT NOT NULL DEFAULT '',
                    boot_id TEXT NOT NULL DEFAULT 'colab',
                    session_name TEXT,
                    cancel INTEGER NOT NULL DEFAULT 0,
                    result TEXT
                );
                """
            )
            # Migrate execution.sqlite3 created by local Runner seamlessly when switching to ColabRunner.
            existing_cols = {row[1] for row in db.execute("PRAGMA table_info(jobs)")}
            if "accelerator" not in existing_cols:
                db.execute("ALTER TABLE jobs ADD COLUMN accelerator TEXT NOT NULL DEFAULT 'local'")
            if "compute_units" not in existing_cols:
                db.execute("ALTER TABLE jobs ADD COLUMN compute_units REAL NOT NULL DEFAULT 0")
            if "session_name" not in existing_cols:
                db.execute("ALTER TABLE jobs ADD COLUMN session_name TEXT")
            if "token" not in existing_cols:
                db.execute("ALTER TABLE jobs ADD COLUMN token TEXT NOT NULL DEFAULT ''")
            if "boot_id" not in existing_cols:
                db.execute("ALTER TABLE jobs ADD COLUMN boot_id TEXT NOT NULL DEFAULT 'colab'")

    def target_hardware(self, job: dict) -> dict:
        accelerator = route_accelerator(job, self.colab_cfg)
        return detect_colab_hardware(accelerator)

    def _base_cmd(self) -> list[str]:
        return [
            self.binary,
            f"--auth={self.auth}",
            "--config",
            str(self.session_config_path),
        ]

    def _colab_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["COLAB_CLI_REQUEST_TIMEOUT"] = str(self.request_timeout)
        env["COLAB_CLI_ASSIGN_RETRIES"] = str(self.assign_retries)
        return env

    def _run_cli(self, subargs: list[str], *, timeout: float | None = 300) -> subprocess.CompletedProcess:
        cmd = [*self._base_cmd(), *subargs]
        if self._cli_runner is not None:
            return self._cli_runner(cmd, timeout=timeout, env=self._colab_env())
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=self._colab_env(),
            check=False,
        )

    def query_usage(self) -> dict:
        try:
            proc = self._run_cli(["usage"], timeout=30)
            if proc.returncode == 0:
                return parse_colab_usage(proc.stdout)
        except (OSError, subprocess.SubprocessError):
            pass
        return {"balance": None, "rate_per_hour": None, "active_assignments": None}

    def list_sessions(self) -> list[dict]:
        try:
            proc = self._run_cli(["sessions"], timeout=30)
            if proc.returncode == 0:
                return parse_colab_sessions(proc.stdout)
        except (OSError, subprocess.SubprocessError):
            pass
        return []

    def _stop_session(self, session_name: str) -> None:
        lock_file = self.root / "colab_alloc.lock"
        try:
            with _GLOBAL_ALLOC_LOCK:
                with lock_file.open("a") as lfh:
                    fcntl.flock(lfh, fcntl.LOCK_EX)
                    try:
                        self._run_cli(["stop", "-s", session_name], timeout=60)
                    finally:
                        fcntl.flock(lfh, fcntl.LOCK_UN)
        except (OSError, subprocess.SubprocessError):
            pass

    def _spec(self, job: dict, source: Path | str, accelerator: str) -> dict:
        spec = dict(job)
        job_id = spec.get("id")
        if not isinstance(job_id, str) or not _JOB_ID.fullmatch(job_id):
            raise ExecutionError("Invalid execution job ID")
        for field in ("hypothesis_id", "phase"):
            if not isinstance(spec.get(field), str) or not spec[field]:
                raise ExecutionError(f"{field} is required")
        if type(spec.get("round")) is not int or spec["round"] < 0:
            raise ExecutionError("round must be a nonnegative integer")
        if _positive(spec.get("timeout_seconds"), "timeout_seconds") > self.max_timeout:
            raise ExecutionError("timeout_seconds exceeds max_job_timeout_seconds")
        spec.setdefault("args", [])
        if not isinstance(spec["args"], list) or not all(
            isinstance(arg, str) and "\0" not in arg for arg in spec["args"]
        ):
            raise ExecutionError("args must be an array of strings without NULs")
        source_path = Path(source).resolve()
        rel_script = spec.get("script")
        if not isinstance(rel_script, str) or not rel_script or Path(rel_script).is_absolute():
            raise ExecutionError("script must be a nonempty relative Python path")
        script_path = (source_path / rel_script).resolve()
        if not script_path.is_relative_to(source_path) or script_path.suffix != ".py" or not script_path.is_file():
            raise ExecutionError("script must select a Python file within the experiment source")
        spec["source"] = str(source_path)
        spec["script_rel"] = rel_script
        spec["script"] = str(script_path)
        spec["script_sha256"] = hashlib.sha256(script_path.read_bytes()).hexdigest()
        spec["target_accelerator"] = accelerator
        return spec

    def _usage(self, db: sqlite3.Connection, target_spec: dict | None = None) -> dict:
        totals = {
            "total": {"spent": 0.0, "reserved": 0.0},
            "pilot": {"spent": 0.0, "reserved": 0.0},
            "compute_units": 0.0,
        }
        if target_spec is not None:
            totals["hypothesis"] = {"spent": 0.0, "reserved": 0.0}
            totals["round"] = {"spent": 0.0, "reserved": 0.0}
        for row in db.execute("SELECT spec, status, reserved, billed, compute_units FROM jobs"):
            meta = json.loads(row["spec"])
            bucket = "reserved" if row["status"] in ("starting", "running") else "spent"
            amount = row["reserved"] if bucket == "reserved" else row["billed"]
            totals["total"][bucket] += amount
            totals["compute_units"] += float(row["compute_units"] or 0.0)
            if meta.get("phase") == "pilot":
                totals["pilot"][bucket] += amount
            if target_spec is not None:
                if meta.get("hypothesis_id") == target_spec["hypothesis_id"]:
                    totals["hypothesis"][bucket] += amount
                if meta.get("round") == target_spec["round"] and meta.get("phase") == target_spec["phase"]:
                    totals["round"][bucket] += amount
        return totals

    def _claimed_session_names(self) -> set[str]:
        with self._lock:
            return set(self._active_sessions.values())

    def _adopt_unmanaged_web_session(self, endpoint: str, accelerator: str) -> str | None:
        """Register an active server-side Colab Web session ([?]) into session_config_path."""
        if self._cli_runner is not None:
            return None
        colab_py = Path(shutil.which(self.binary) or self.binary)
        try:
            first_line = colab_py.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
            py_exe = first_line[2:].strip() if first_line.startswith("#!") else sys.executable
        except OSError:
            return None
        adopt_name = f"web-{accelerator.replace('_', '-')}-{re.sub(r'[^a-zA-Z0-9]', '', endpoint)[-6:]}"
        helper = (
            "from colab_cli.common import state\n"
            "from colab_cli.state import SessionState\n"
            "import sys\n"
            "cfg, ep, name = sys.argv[1], sys.argv[2], sys.argv[3]\n"
            "state.auth_provider = sys.argv[4]\n"
            "state.config_path = cfg\n"
            "for a in state.client.list_assignments():\n"
            "    if a.endpoint == ep and a.runtime_proxy_info and a.runtime_proxy_info.url:\n"
            "        pi = a.runtime_proxy_info\n"
            "        state.store.add(SessionState(name=name, url=pi.url, token=pi.token, endpoint=a.endpoint, "
            "token_expires_at=pi.expires_at(), variant=a.variant.name, accelerator=a.accelerator.value, "
            "machine_shape=a.machine_shape.name))\n"
            "        print(name)\n"
            "        break\n"
        )
        try:
            proc = subprocess.run(
                [py_exe, "-c", helper, str(self.session_config_path), endpoint, adopt_name, self.auth],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode == 0 and adopt_name in (proc.stdout or ""):
                return adopt_name
        except (OSError, subprocess.SubprocessError):
            pass
        return None

    def _find_reusable_session(self, acceptable: list[str], *, job_id: str | None = None) -> tuple[str, str] | None:
        if not self.attach_existing_session:
            return None
        sessions = self.list_sessions()
        with self._lock:
            claimed = set(self._active_sessions.values())
            for sess in sessions:
                sname = sess["name"]
                if sname != "?" and sname in claimed:
                    continue
                for acc in acceptable:
                    if session_matches_accelerator(sess, acc):
                        if sname == "?":
                            adopted = self._adopt_unmanaged_web_session(sess["endpoint"], acc)
                            if not adopted or adopted in claimed:
                                continue
                            sname = adopted
                        if job_id is not None:
                            self._active_sessions[job_id] = sname
                        return sname, acc
        return None

    def _is_emergency_stopped(self) -> bool:
        try:
            with contextlib.closing(_connect(self.database)) as db:
                row = db.execute("SELECT value FROM controls WHERE name='stopped'").fetchone()
                return bool(row and row[0])
        except Exception:
            return False

    def _reconcile_session_after_timeout(
        self,
        session_name: str,
        acceptable: list[str],
        *,
        job_id: str | None = None,
    ) -> tuple[str, str, bool] | None:
        """Check `colab sessions` after a read/connection timeout to recover or release assigned VMs."""
        sessions = self.list_sessions()
        for sess in sessions:
            if sess["name"] == session_name:
                for acc in acceptable:
                    if session_matches_accelerator(sess, acc):
                        if job_id is not None:
                            with self._lock:
                                self._active_sessions[job_id] = sess["name"]
                        return sess["name"], acc, True
                # Wrong hardware was assigned for our session; release immediately!
                self._stop_session(sess["name"])
                return None
        if self.attach_existing_session:
            with self._lock:
                claimed = set(self._active_sessions.values())
                for sess in sessions:
                    if sess["name"] in claimed:
                        continue
                    for acc in acceptable:
                        if session_matches_accelerator(sess, acc):
                            if job_id is not None:
                                self._active_sessions[job_id] = sess["name"]
                            return sess["name"], acc, False
        return None

    def allocate_session(
        self,
        session_name: str,
        target_accelerator: str,
        *,
        acceptable: list[str] | None = None,
        log_path: Path | None = None,
        job_id: str | None = None,
    ) -> tuple[str, str, bool, list[dict]]:
        """Allocate or attach a verified Colab runtime using adaptive exponential backoff + jitter.

        Guarantees at most 1 concurrent allocation request across threads/processes, reconciles
        existing sessions on timeout, verifies assigned hardware (releasing wrong hardware
        immediately), and stops permanently on 401/403/quota/bad-400 errors.
        """
        candidates = list(acceptable or acceptable_accelerators_for(target_accelerator, self.colab_cfg))
        delay = max(0.0, float(self.retry_initial_delay))
        max_delay = max(delay, float(self.retry_max_delay))
        multiplier = max(1.0, float(self.retry_backoff_multiplier))
        jitter_frac = min(0.95, max(0.0, float(self.retry_jitter)))
        max_total = max(0.0, float(self.retry_max_total))
        rate_wait_default = max(0.0, float(self.rate_limit_wait))

        start_ts = self._clock()
        attempts: list[dict] = []
        lock_file = self.root / "colab_alloc.lock"

        def _log(msg: str) -> None:
            if log_path is not None:
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(f"[colab-alloc] {msg}\n")

        attempt_idx = 0
        server_5xx_count = 0
        while True:
            if self._is_emergency_stopped():
                raise ExecutionError("Emergency stop is set during Colab allocation retry")

            usage_now = self.query_usage()
            balance_now = usage_now.get("balance")
            if balance_now is not None and balance_now <= 0:
                raise ExecutionError(f"Colab compute units exhausted (balance={balance_now})")

            reused = self._find_reusable_session(candidates, job_id=job_id)
            if reused is not None:
                sname, matched_acc = reused
                _log(f"Reusing active Colab session '{sname}' verified as {matched_acc}")
                return sname, matched_acc, False, attempts

            candidate = candidates[attempt_idx % len(candidates)]
            acc_spec = COLAB_ACCELERATORS[candidate]
            attempt_idx += 1

            # Pre-claim our dedicated session_name BEFORE calling `colab new` so no concurrent
            # worker can ever see and steal this session during allocation/verification.
            if job_id is not None:
                with self._lock:
                    self._active_sessions[job_id] = session_name

            with _GLOBAL_ALLOC_LOCK:
                with lock_file.open("a") as lfh:
                    fcntl.flock(lfh, fcntl.LOCK_EX)
                    try:
                        new_args = ["new", "-s", session_name, acc_spec["cli_flag"], acc_spec["cli_value"]]
                        if self.high_mem and candidate in {"gpu_t4", "gpu_a100", "gpu_h100"}:
                            new_args.append("--high-mem")
                        try:
                            new_proc = self._run_cli(
                                new_args,
                                timeout=self.request_timeout + 30,
                            )
                            rc = new_proc.returncode
                            out_text = ((new_proc.stderr or "") + "\n" + (new_proc.stdout or "")).strip()
                        except subprocess.TimeoutExpired as exc:
                            rc = -1
                            out_text = f"TimeoutExpired: {exc}"
                    finally:
                        fcntl.flock(lfh, fcntl.LOCK_UN)

            if rc == 0:
                # Verify assigned hardware via `colab sessions` (release immediately if mismatched!).
                sessions = self.list_sessions()
                matched_session = next((s for s in sessions if s["name"] == session_name), None)
                if matched_session is not None:
                    verified_acc = next(
                        (a for a in candidates if session_matches_accelerator(matched_session, a)),
                        None,
                    )
                    if verified_acc is None:
                        _log(
                            f"Attempt {attempt_idx}: got wrong hardware {matched_session['hardware']} "
                            f"({matched_session['variant']}); releasing '{session_name}'"
                        )
                        self._stop_session(session_name)
                        if job_id is not None:
                            with self._lock:
                                self._active_sessions.pop(job_id, None)
                        attempts.append(
                            {"attempt": attempt_idx, "candidate": candidate, "kind": "wrong_hardware"}
                        )
                    else:
                        attempts.append(
                            {"attempt": attempt_idx, "candidate": verified_acc, "kind": "allocated"}
                        )
                        _log(f"Attempt {attempt_idx}: allocated and verified {verified_acc} ('{session_name}')")
                        return session_name, verified_acc, True, attempts
                else:
                    attempts.append({"attempt": attempt_idx, "candidate": candidate, "kind": "allocated"})
                    _log(f"Attempt {attempt_idx}: allocated {candidate} ('{session_name}')")
                    return session_name, candidate, True, attempts
            else:
                if job_id is not None:
                    with self._lock:
                        self._active_sessions.pop(job_id, None)
                info = classify_allocation_error(out_text, returncode=rc, balance=balance_now)
                attempts.append(
                    {"attempt": attempt_idx, "candidate": candidate, "kind": info["kind"], "detail": info["detail"]}
                )
                _log(f"Attempt {attempt_idx} ({candidate}) -> {info['kind']}: {info['detail']}")

                if info["permanent"]:
                    raise ExecutionError(
                        f"Permanent Colab allocation error ({info['kind']}) for {candidate}: {info['detail']}"
                    )
                if info["is_timeout"]:
                    reconciled = self._reconcile_session_after_timeout(session_name, candidates, job_id=job_id)
                    if reconciled is not None:
                        r_name, r_acc, r_owned = reconciled
                        _log(f"Reconciled existing runtime '{r_name}' ({r_acc}) after timeout")
                        return r_name, r_acc, r_owned, attempts

                elapsed = self._clock() - start_ts
                remaining = max_total - elapsed
                if remaining <= 0:
                    raise ExecutionError(
                        f"Failed to allocate Colab {target_accelerator} after {attempt_idx} attempts "
                        f"({elapsed:.0f}s): last={info['kind']}"
                    )

                if info["is_rate_limited"]:
                    sleep_for = min(remaining, float(info["retry_after"] or rate_wait_default))
                    _log(f"Rate limited (HTTP 429); sleeping {sleep_for:.1f}s")
                    self._sleep(sleep_for)
                    continue

                if info["kind"] == "server_5xx":
                    server_5xx_count += 1
                    if server_5xx_count == 1:
                        sleep_for = min(remaining, max(0.0, float(self.retry_initial_delay)))
                    else:
                        extra_s = max(0.0, float(self._rand(60.0, 180.0)))
                        sleep_for = min(remaining, max(0.0, float(self.retry_initial_delay) + extra_s))
                    _log(f"HTTP 5xx #{server_5xx_count}; sleeping {sleep_for:.1f}s")
                    self._sleep(sleep_for)
                    continue

                jitter_mult = self._rand(1.0 - jitter_frac, 1.0 + jitter_frac)
                sleep_for = min(remaining, max(0.0, delay * jitter_mult))
                _log(f"Backing off {sleep_for:.1f}s (base={delay:.1f}s, jitter={jitter_mult:.3f})")
                self._sleep(sleep_for)
                delay = min(delay * multiplier, max_delay)
                continue

            # Wrong-hardware path falls through here to backoff cleanly.
            elapsed = self._clock() - start_ts
            remaining = max_total - elapsed
            if remaining <= 0:
                raise ExecutionError(
                    f"Failed to obtain verified Colab {target_accelerator} within {max_total:.0f}s"
                )
            jitter_mult = self._rand(1.0 - jitter_frac, 1.0 + jitter_frac)
            self._sleep(min(remaining, max(0.0, delay * jitter_mult)))
            delay = min(delay * multiplier, max_delay)

    def _packages_for(self, accelerator: str) -> list[str]:
        if accelerator.startswith("tpu"):
            return list(
                self.colab_cfg.get(
                    "tpu_packages",
                    ["transformers", "datasets", "accelerate", "huggingface-hub", "sentence-transformers", "scipy", "scikit-learn"],
                )
            )
        if accelerator in {"gpu_t4", "gpu_a100", "gpu_h100", "gpu_g4"}:
            pkg_key = {
                "gpu_t4": "t4_packages",
                "gpu_g4": "g4_packages",
            }.get(accelerator, "a100_packages")
            return list(
                self.colab_cfg.get(
                    pkg_key,
                    ["bitsandbytes", "transformers", "datasets", "accelerate", "huggingface-hub", "sentence-transformers", "scipy", "scikit-learn"],
                )
            )
        return list(
            self.colab_cfg.get(
                "l4_packages",
                ["bitsandbytes", "transformers", "datasets", "accelerate", "huggingface-hub", "sentence-transformers", "scipy", "scikit-learn"],
            )
        )

    def _prepare_resume_checkpoint(self, db: sqlite3.Connection, spec: dict, dest_ckpt: Path) -> None:
        predecessor = spec.get("resume_from")
        if not predecessor:
            return
        row = db.execute("SELECT * FROM jobs WHERE id = ?", (predecessor,)).fetchone()
        if row is None or row["status"] in ("starting", "running", "succeeded"):
            raise ExecutionError("resume_from must name a terminal failed attempt with a checkpoint")
        pred_spec = json.loads(row["spec"])
        if pred_spec.get("hypothesis_id") != spec["hypothesis_id"]:
            raise ExecutionError("resume_from hypothesis_id mismatch")
        pred_dir = Path(row["job_dir"])
        if self.storage is not None and self.storage.enabled:
            self.storage.hydrate_job_checkpoint(pred_dir, predecessor)
        pred_ckpt = pred_dir / "checkpoint"
        if not pred_ckpt.is_dir():
            raise ExecutionError("resume_from checkpoint directory is missing")
        shutil.copytree(pred_ckpt, dest_ckpt, dirs_exist_ok=True)

    def run(self, job: dict, source: Path | str) -> dict:
        accelerator = route_accelerator(job, self.colab_cfg)
        if accelerator == "cpu":
            cpu_job = dict(job, gpu_ids=[])
            result = self._local_cpu_runner.run(cpu_job, source)
            return {**result, "accelerator": "cpu", "backend": "local_cpu"}

        spec = self._spec(job, source, accelerator)
        spec_text = _json(spec)
        job_id = spec["id"]
        job_dir = self.root / "jobs" / job_id
        ckpt_dir = job_dir / "checkpoint"
        reserved = float(spec["timeout_seconds"]) / 3600.0

        with _transaction(self.database) as db:
            if db.execute("SELECT value FROM controls WHERE name='stopped'").fetchone()[0]:
                raise ExecutionError("Emergency stop is set")
            row = db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row:
                if row["spec"] != spec_text:
                    raise ExecutionError(f"Job {job_id} already exists with a different specification")
                if row["result"] is not None:
                    return json.loads(row["result"])
            totals = self._usage(db, spec)
            for scope, cap in self.caps.items():
                if scope in totals and totals[scope]["spent"] + totals[scope]["reserved"] + reserved > cap:
                    raise BudgetExceeded(f"Job {job_id} exceeds the remaining {scope} GPU-hour budget")
            if self.max_compute_units > 0 and totals["compute_units"] >= self.max_compute_units:
                raise BudgetExceeded(
                    f"Colab compute-unit cap reached ({totals['compute_units']:.2f}/{self.max_compute_units:.2f} units)"
                )
            job_dir.mkdir(parents=True, exist_ok=True)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            self._prepare_resume_checkpoint(db, spec, ckpt_dir)
            session_name = f"aris-{re.sub(r'[^a-zA-Z0-9_-]', '-', job_id)[:24]}-{uuid.uuid4().hex[:6]}"
            db.execute(
                "INSERT INTO jobs (id, spec, job_dir, status, accelerator, reserved, token, boot_id, session_name)"
                " VALUES (?, ?, ?, 'starting', ?, ?, ?, 'colab', ?)",
                (job_id, spec_text, str(job_dir), accelerator, reserved, uuid.uuid4().hex, session_name),
            )

        usage_before = self.query_usage()
        balance_before = usage_before.get("balance")
        owned_session = False
        session_created = False
        active_session = session_name
        allocated_accelerator = accelerator
        wall_started = self._clock()
        exec_started: float | None = None

        status = "failed"
        message = ""
        metrics = None
        remote_hw = None
        returncode = 1
        timed_out = False

        semaphore_acquired = False
        with self._lock:
            self._in_flight_jobs.add(job_id)
        try:
            self._gpu_semaphore.acquire()
            semaphore_acquired = True
            active_session, allocated_accelerator, owned_session, _alloc_log = self.allocate_session(
                session_name,
                accelerator,
                log_path=job_dir / "worker.log",
                job_id=job_id,
            )
            session_created = owned_session
            exec_started = self._clock()
            if owned_session and self.kernel_warmup_seconds > 0:
                self._sleep(self.kernel_warmup_seconds)
            with self._lock:
                self._active_sessions[job_id] = active_session
            with _transaction(self.database) as db:
                db.execute(
                    "UPDATE jobs SET status='running', accelerator=?, session_name=? WHERE id=?",
                    (allocated_accelerator, active_session, job_id),
                )

            safe_jid = re.sub(r"[^a-zA-Z0-9_.-]", "_", job_id)
            remote_dir = f"/content/aris_jobs/{safe_jid}"
            remote_bundle = f"/content/aris_bundle_{safe_jid}.tar.gz"
            with tempfile.TemporaryDirectory(prefix="aris-colab-stage-") as tmp:
                tmp_path = Path(tmp)
                bundle_tar = tmp_path / "bundle.tar.gz"
                with tarfile.open(bundle_tar, "w:gz") as tar:
                    tar.add(Path(spec["source"]), arcname="source")
                    if any(ckpt_dir.rglob("*")):
                        tar.add(ckpt_dir, arcname="job/checkpoint")

                up_proc = self._run_cli(
                    ["upload", "-s", active_session, str(bundle_tar), remote_bundle],
                    timeout=300,
                )
                if up_proc.returncode != 0:
                    err = re.sub(r"colab-runtime-proxy-token=[^\s&]+", "colab-runtime-proxy-token=REDACTED", (up_proc.stderr or up_proc.stdout))
                    raise ExecutionError(f"Colab upload failed: {err[-400:]}")

                driver_script = tmp_path / "remote_driver.py"
                driver_script.write_text(
                    _build_remote_driver(
                        remote_dir=remote_dir,
                        bundle_path=remote_bundle,
                        script_rel=spec["script_rel"],
                        args=spec["args"],
                        timeout_seconds=spec["timeout_seconds"],
                        accelerator=allocated_accelerator,
                        packages=self._packages_for(allocated_accelerator),
                        install_torch_tpu=allocated_accelerator.startswith("tpu"),
                    ),
                    encoding="utf-8",
                )

                exec_cmd = [
                    "exec",
                    "-s",
                    active_session,
                    "--timeout",
                    "0",
                    "--env",
                    f"RESEARCH_JOB_ID={job_id}",
                    "--env",
                    f"RESEARCH_ACCELERATOR={allocated_accelerator}",
                ]
                hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
                if hf_token:
                    exec_cmd.extend(["--env", f"HF_TOKEN={hf_token}"])
                exec_cmd.extend(["-f", str(driver_script)])

                exec_proc = self._run_cli(exec_cmd, timeout=float(spec["timeout_seconds"]) + 600)
                if (
                    exec_proc.returncode != 0
                    and "Connection was lost" in ((exec_proc.stderr or "") + (exec_proc.stdout or ""))
                ):
                    self._sleep(5.0)
                    exec_proc = self._run_cli(exec_cmd, timeout=float(spec["timeout_seconds"]) + 600)
                (job_dir / "worker.log").write_text(
                    (exec_proc.stdout or "") + ("\n--- STDERR ---\n" + exec_proc.stderr if exec_proc.stderr else ""),
                    encoding="utf-8",
                )

                # Pull remote logs, meta, result, and checkpoint archive.
                self._run_cli(["download", "-s", active_session, f"{remote_dir}/output.log", str(job_dir / "output.log")], timeout=120)
                meta_local = tmp_path / "meta.json"
                meta_dl = self._run_cli(["download", "-s", active_session, f"{remote_dir}/meta.json", str(meta_local)], timeout=60)
                meta = {}
                if meta_dl.returncode == 0 and meta_local.is_file():
                    try:
                        meta = json.loads(meta_local.read_text(encoding="utf-8"))
                    except ValueError:
                        meta = {}
                returncode = int(meta.get("returncode", exec_proc.returncode))
                timed_out = bool(meta.get("timed_out", False))
                remote_hw = meta.get("hardware")

                if meta.get("has_result", True):
                    self._run_cli(
                        ["download", "-s", active_session, f"{remote_dir}/job/result.json", str(job_dir / "result.json")],
                        timeout=120,
                    )
                if meta.get("has_checkpoint"):
                    ckpt_tar = tmp_path / "checkpoint.tar.gz"
                    dl_ckpt = self._run_cli(
                        ["download", "-s", active_session, f"{remote_dir}/checkpoint.tar.gz", str(ckpt_tar)],
                        timeout=300,
                    )
                    if dl_ckpt.returncode == 0 and ckpt_tar.is_file():
                        _safe_extract_tar(ckpt_tar, ckpt_dir)

            if timed_out:
                status = "timed_out"
                message = f"Colab {allocated_accelerator} job exceeded timeout ({spec['timeout_seconds']}s)"
            elif returncode != 0:
                status = "failed"
                message = f"Colab {allocated_accelerator} process exited with code {returncode}"
            else:
                parsed, err = _read_metrics(job_dir / "result.json")
                if err is not None:
                    status = "failed"
                    message = err
                elif parsed is None:
                    status = "failed"
                    message = "Colab job finished without writing a valid finite JSON object to RESEARCH_RESULT"
                else:
                    status = "succeeded"
                    metrics = parsed
                    message = f"Completed on Colab {allocated_accelerator}"

            # Optionally sync durable checkpoints to private HF Dataset storage.
            if (
                self.storage is not None
                and self.storage.enabled
                and self.storage.settings.get("sync_checkpoints", True)
                and any(p.is_file() and p.name != ".hf_offloaded.json" for p in ckpt_dir.rglob("*"))
            ):
                try:
                    self.storage.offload_job_checkpoint(ckpt_dir.parent, job_id, delete_local=False)
                except Exception as exc:
                    with (job_dir / "worker.log").open("a", encoding="utf-8") as fh:
                        fh.write(f"\n[hf-storage] checkpoint sync warning: {exc}\n")

        except ExecutionError as exc:
            status = "failed"
            message = str(exc)
        except subprocess.TimeoutExpired:
            status = "timed_out"
            message = f"Colab CLI invocation timed out after {spec['timeout_seconds']}s"
        finally:
            try:
                if owned_session and session_created and self.auto_stop_after_job:
                    self._stop_session(active_session)
            finally:
                with self._lock:
                    self._active_sessions.pop(job_id, None)
                    self._in_flight_jobs.discard(job_id)
                if semaphore_acquired:
                    self._gpu_semaphore.release()

        finished_clock = self._clock()
        if exec_started is not None:
            elapsed = round(max(0.0, finished_clock - exec_started), 3)
            alloc_wait = round(max(0.0, exec_started - wall_started), 3)
        else:
            elapsed = 0.0
            alloc_wait = round(max(0.0, finished_clock - wall_started), 3)
        billed_hours = elapsed / 3600.0
        usage_after = self.query_usage()
        balance_after = usage_after.get("balance")
        units_used = 0.0
        if balance_before is not None and balance_after is not None:
            units_used = round(max(0.0, balance_before - balance_after), 4)

        result = {
            "id": job_id,
            "status": status,
            "backend": "colab",
            "accelerator": allocated_accelerator,
            "job_dir": str(job_dir),
            "elapsed_seconds": elapsed,
            "allocation_wait_seconds": alloc_wait,
            "billed_gpu_hours": round(billed_hours, 6),
            "compute_units_used": units_used,
            "compute_units_balance": balance_after,
            "metrics": metrics,
            "message": message,
        }
        if remote_hw is not None:
            result["remote_hardware"] = remote_hw

        with _transaction(self.database) as db:
            db.execute(
                "UPDATE jobs SET status=?, billed=?, compute_units=?, result=? WHERE id=?",
                (status, billed_hours, units_used, _json(result), job_id),
            )
        return result

    def status(self) -> dict:
        self.recover()
        cpu_status = self._local_cpu_runner.status()
        with contextlib.closing(_connect(self.database)) as db:
            db.execute("BEGIN")
            stopped = bool(db.execute("SELECT value FROM controls WHERE name='stopped'").fetchone()[0])
            usage = self._usage(db)
            colab_jobs = [
                {
                    "id": row["id"],
                    "status": row["status"],
                    "accelerator": row["accelerator"],
                    "job_dir": row["job_dir"],
                    "reserved_gpu_hours": row["reserved"] if row["status"] in ("starting", "running") else 0.0,
                    "billed_gpu_hours": row["billed"],
                    "compute_units_used": row["compute_units"],
                }
                for row in db.execute("SELECT * FROM jobs ORDER BY rowid")
            ]
        live_usage = self.query_usage()
        return {
            "backend": "colab",
            "stopped": stopped or cpu_status["stopped"],
            "caps_gpu_hours": dict(self.caps),
            "spent_gpu_hours": usage["total"]["spent"],
            "reserved_gpu_hours": usage["total"]["reserved"],
            "remaining_gpu_hours": max(0.0, self.caps["total"] - usage["total"]["spent"] - usage["total"]["reserved"]),
            "pilot_spent_gpu_hours": usage["pilot"]["spent"],
            "pilot_reserved_gpu_hours": usage["pilot"]["reserved"],
            "gpu_ids": self.gpus,
            "accelerators": list(self.colab_cfg.get("accelerators", ["tpu_v6e1", "gpu_l4"])),
            "colab_compute_units_used": round(usage["compute_units"], 4),
            "colab_compute_units_balance": live_usage.get("balance"),
            "colab_usage_rate_per_hour": live_usage.get("rate_per_hour"),
            "max_total_compute_units": self.max_compute_units,
            "jobs": colab_jobs + cpu_status["jobs"],
        }

    def cancel(self, job_id: str) -> bool:
        if self._local_cpu_runner.cancel(job_id):
            return True
        session_name = None
        with _transaction(self.database) as db:
            row = db.execute(
                "SELECT session_name FROM jobs WHERE id=? AND status IN ('starting', 'running')",
                (job_id,),
            ).fetchone()
            if row:
                session_name = row["session_name"]
                db.execute("UPDATE jobs SET cancel=1 WHERE id=?", (job_id,))
        if session_name:
            self._stop_session(session_name)
        return session_name is not None

    def stop(self) -> None:
        self._local_cpu_runner.stop()
        sessions = []
        with _transaction(self.database) as db:
            db.execute("UPDATE controls SET value=1 WHERE name='stopped'")
            for row in db.execute("SELECT session_name FROM jobs WHERE status IN ('starting', 'running')"):
                if row["session_name"]:
                    sessions.append(row["session_name"])
            db.execute("UPDATE jobs SET cancel=1 WHERE status IN ('starting', 'running')")
        for sess in sessions:
            self._stop_session(sess)

    def resume(self) -> None:
        self._local_cpu_runner.resume()
        with _transaction(self.database) as db:
            db.execute("UPDATE controls SET value=0 WHERE name='stopped'")

    def recover(self) -> None:
        self._local_cpu_runner.recover()
        with _transaction(self.database) as db:
            rows = db.execute("SELECT id, job_dir, accelerator, session_name FROM jobs WHERE status IN ('starting', 'running')").fetchall()
            for row in rows:
                with self._lock:
                    alive = (row["id"] in self._active_sessions) or (row["id"] in self._in_flight_jobs)
                if not alive:
                    result = {
                        "id": row["id"],
                        "status": "failed",
                        "backend": "colab",
                        "accelerator": row["accelerator"],
                        "job_dir": row["job_dir"],
                        "elapsed_seconds": 0.0,
                        "billed_gpu_hours": 0.0,
                        "compute_units_used": 0.0,
                        "metrics": None,
                        "message": "Colab runner interrupted before completion; session stopped during recovery",
                    }
                    if row["session_name"]:
                        self._stop_session(row["session_name"])
                    db.execute("UPDATE jobs SET status='failed', result=? WHERE id=?", (_json(result), row["id"]))
