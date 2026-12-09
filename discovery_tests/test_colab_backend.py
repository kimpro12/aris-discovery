"""Unit tests for Colab TPU v6e-1 / L4 backend, routing, contracts, and private HF offload."""

from __future__ import annotations

import copy
import json
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from discovery.campaign import Campaign
from discovery.colab_backend import (
    ColabRunner,
    acceptable_accelerators_for,
    classify_allocation_error,
    detect_colab_hardware,
    parse_colab_sessions,
    parse_colab_usage,
    route_accelerator,
)
from discovery.config import load
from discovery.engineering import execution_contract_for
from discovery.execution import BudgetExceeded, ExecutionError
from discovery.hf_storage import HFStorage
from discovery.monitor import cleanup_disk, diagnose_job_failure

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/cpu/research_config.yaml"


class _FakePrivateHFApi:
    def __init__(self):
        self.uploads = {}

    def whoami(self):
        return {"name": "tester"}

    def create_repo(self, *, repo_id, repo_type, private, exist_ok):
        assert private is True
        self.repo_id = repo_id

    def repo_info(self, *, repo_id, repo_type):
        return SimpleNamespace(id=repo_id, private=True)

    def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message):
        self.uploads[path_in_repo] = Path(path_or_fileobj).read_bytes()

    def file_exists(self, *, repo_id, filename, repo_type):
        return filename in self.uploads


class ColabBackendTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_smart_accelerator_routing(self):
        cfg = {
            "accelerators": ["tpu_v6e1", "gpu_l4"],
            "default_accelerator": "auto",
            "l4_max_estimated_gpu_hours": 0.25,
        }
        # CPU-only job -> local VPS cpu (0 units)
        self.assertEqual(
            route_accelerator({"gpu_ids": [], "spec": {"estimated_gpu_hours": 2.0}}, cfg),
            "cpu",
        )
        self.assertEqual(
            route_accelerator({"gpu_ids": [0], "spec": {"minimum_viable_configuration": {"use_gpu": False}}}, cfg),
            "cpu",
        )
        # Heavy 7B LLM -> TPU v6e-1
        self.assertEqual(
            route_accelerator(
                {
                    "gpu_ids": [0],
                    "phase": "research",
                    "spec": {
                        "models": ["Qwen/Qwen2.5-7B-Instruct"],
                        "estimated_gpu_hours": 0.6,
                        "num_seeds": 12,
                    },
                },
                cfg,
            ),
            "tpu_v6e1",
        )
        # CUDA-only 4-bit bitsandbytes -> L4 even for 7B
        self.assertEqual(
            route_accelerator(
                {
                    "gpu_ids": [0],
                    "phase": "research",
                    "spec": {
                        "models": ["Qwen/Qwen2.5-7B-Instruct (4-bit bitsandbytes NF4)"],
                        "estimated_gpu_hours": 1.0,
                    },
                },
                cfg,
            ),
            "gpu_l4",
        )
        # Lightweight embedding pilot -> L4
        self.assertEqual(
            route_accelerator(
                {
                    "gpu_ids": [0],
                    "phase": "pilot",
                    "spec": {
                        "models": ["sentence-transformers/all-MiniLM-L6-v2"],
                        "estimated_gpu_hours": 0.1,
                        "num_seeds": 1,
                    },
                },
                cfg,
            ),
            "gpu_l4",
        )
        # Explicit target_accelerator override
        self.assertEqual(
            route_accelerator(
                {
                    "gpu_ids": [0],
                    "spec": {
                        "models": ["all-MiniLM-L6-v2"],
                        "estimated_gpu_hours": 0.05,
                        "minimum_viable_configuration": {"target_accelerator": "tpu_v6e1"},
                    },
                },
                cfg,
            ),
            "tpu_v6e1",
        )

    def test_hardware_profiles_and_execution_contracts(self):
        tpu_hw = detect_colab_hardware("tpu_v6e1")
        self.assertEqual(tpu_hw["accelerator_type"], "tpu")
        self.assertEqual(tpu_hw["tpus"][0]["hbm_mb"], 32768)
        self.assertEqual(tpu_hw["tpus"][0]["bf16_tflops"], 918)
        tpu_contract = execution_contract_for(tpu_hw)
        self.assertIn("tpu_v6e1", tpu_contract)
        self.assertIn("torch.device('tpu')", tpu_contract["tpu_v6e1"])
        self.assertIn("dynamic=False", tpu_contract["tpu_v6e1"])

        l4_hw = detect_colab_hardware("gpu_l4")
        self.assertEqual(l4_hw["accelerator_type"], "gpu")
        self.assertEqual(l4_hw["gpus"][0]["name"], "NVIDIA L4")
        l4_contract = execution_contract_for(l4_hw)
        self.assertIn("gpu_l4", l4_contract)
        self.assertIn("bfloat16", l4_contract["gpu_l4"])

        t4_hw = detect_colab_hardware("gpu_t4")
        self.assertEqual(t4_hw["accelerator_type"], "gpu")
        self.assertEqual(t4_hw["gpus"][0]["name"], "NVIDIA T4")
        self.assertEqual(t4_hw["total_ram_mb"], 13000)
        t4_contract = execution_contract_for(t4_hw)
        self.assertIn("gpu_t4", t4_contract)

        g4_hw = detect_colab_hardware("gpu_g4")
        self.assertEqual(g4_hw["accelerator_type"], "gpu")
        self.assertEqual(g4_hw["gpus"][0]["name"], "NVIDIA RTX PRO 6000 Blackwell Server Edition")
        self.assertEqual(g4_hw["gpus"][0]["compute_capability"], "12.0")
        self.assertEqual(g4_hw["gpus"][0]["total_vram_mb"], 97887)
        self.assertEqual(g4_hw["total_ram_mb"], 180224)
        self.assertEqual(g4_hw["disk_free_gb"], 236)
        g4_contract = execution_contract_for(g4_hw)
        self.assertIn("gpu_g4", g4_contract)
        self.assertIn("Blackwell", g4_contract["gpu_g4"])
        self.assertIn("torch.bfloat16", g4_contract["gpu_g4"])
        self.assertEqual(acceptable_accelerators_for("gpu_g4", {"accelerators": ["gpu_g4"]}), ["gpu_g4"])
        parsed_g4 = parse_colab_sessions(
            "[ready-g4] gpu-g4-s-use5a3-2e4qmwhlgv437 | Hardware: G4 | Shape: Standard | Variant: GPU\n"
        )
        self.assertEqual(len(parsed_g4), 1)
        self.assertEqual(parsed_g4[0]["name"], "ready-g4")
        self.assertEqual(parsed_g4[0]["hardware"], "G4")
        self.assertIn("torch.float16", t4_contract["gpu_t4"])
        self.assertIn("4-bit NF4", t4_contract["gpu_t4"])

        # Remote driver must compile cleanly with boolean JSON values intact.
        from discovery.colab_backend import _build_remote_driver
        driver_src = _build_remote_driver(
            remote_dir="/content/aris_jobs/j1",
            bundle_path="/content/aris_bundle_j1.tar.gz",
            script_rel="run.py",
            args=[],
            timeout_seconds=60,
            accelerator="gpu_t4",
            packages=["bitsandbytes"],
            install_torch_tpu=False,
        )
        compile(driver_src, "<remote_driver>", "exec")
        self.assertIn("json.loads(", driver_src)

    def test_parsers(self):
        u = parse_colab_usage("Current balance: 998.45 compute units\nUsage rate: 3.32/hr\nActive assignments: 1\n")
        self.assertEqual(u, {"balance": 998.45, "rate_per_hour": 3.32, "active_assignments": 1})
        s = parse_colab_sessions(
            "[probe-v6e1] m-s-abc123 | Hardware: V6E1 | Shape: Standard | Variant: TPU\n"
            "[probe-l4] m-s-def456 | Hardware: L4 | Shape: Standard | Variant: GPU\n"
        )
        self.assertEqual(len(s), 2)
        self.assertEqual(s[0]["hardware"], "V6E1")
        self.assertEqual(s[1]["variant"], "GPU")

    def test_colab_runner_cpu_delegation_and_tpu_lifecycle_with_autostop(self):
        src = self.root / "src"
        src.mkdir()
        (src / "run_cpu.py").write_text(
            "import json, os\nopen(os.environ['RESEARCH_RESULT'], 'w').write(json.dumps({'passed': True, 'x': 1}))\n",
            encoding="utf-8",
        )
        (src / "run_tpu.py").write_text("print('tpu work')\n", encoding="utf-8")

        calls = []
        balances = [1000.0, 998.5, 998.5]
        fake_api = _FakePrivateHFApi()
        storage = HFStorage({"enabled": True, "hf_repo_id": "tester/private-store", "sync_checkpoints": True}, api=fake_api)

        def fake_cli(cmd, timeout=None, env=None):
            # cmd looks like: ['colab', '--auth=adc', '--config', ..., <subcmd>, ...]
            sub_idx = 4
            sub = cmd[sub_idx]
            calls.append((sub, cmd[sub_idx:]))
            if sub == "usage":
                bal = balances.pop(0) if balances else 998.5
                return subprocess.CompletedProcess(cmd, 0, f"Current balance: {bal:.2f} compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n", "")
            if sub == "sessions":
                return subprocess.CompletedProcess(cmd, 0, "[colab] No active sessions found on server.\n", "")
            if sub == "new":
                return subprocess.CompletedProcess(cmd, 0, "[colab] Session READY.\n", "")
            if sub == "upload":
                return subprocess.CompletedProcess(cmd, 0, "[colab] Uploaded.\n", "")
            if sub == "exec":
                return subprocess.CompletedProcess(cmd, 0, "[colab-driver] Done\n", "")
            if sub == "download":
                remote_path, local_path = cmd[-2], Path(cmd[-1])
                local_path.parent.mkdir(parents=True, exist_ok=True)
                if remote_path.endswith("meta.json"):
                    local_path.write_text(json.dumps({"returncode": 0, "elapsed_seconds": 12.5, "timed_out": False, "has_result": True, "has_checkpoint": True}), encoding="utf-8")
                elif remote_path.endswith("output.log"):
                    local_path.write_text("TPU accuracy: 0.931\n", encoding="utf-8")
                elif remote_path.endswith("result.json"):
                    local_path.write_text(json.dumps({"accuracy": 0.931, "passed": True}), encoding="utf-8")
                elif remote_path.endswith("checkpoint.tar.gz"):
                    with tempfile.TemporaryDirectory() as td:
                        ckpt_f = Path(td) / "weights.bin"
                        ckpt_f.write_bytes(b"ckpt-bytes")
                        with tarfile.open(local_path, "w:gz") as tar:
                            tar.add(ckpt_f, arcname="weights.bin")
                return subprocess.CompletedProcess(cmd, 0, "[colab] Downloaded.\n", "")
            if sub == "stop":
                return subprocess.CompletedProcess(cmd, 0, "[colab] Session terminated.\n", "")
            raise AssertionError(f"Unexpected subcmd: {cmd}")

        runner = ColabRunner(
            self.root / "exec",
            {"backend": "colab", "gpu_ids": [0], "max_total_gpu_hours": 10},
            colab_cfg={
                "accelerators": ["tpu_v6e1", "gpu_l4"],
                "max_total_compute_units": 500,
                "auto_stop_after_job": True,
                "kernel_warmup_seconds": 0,
            },
            storage=storage,
            cli_runner=fake_cli,
        )

        # 1. CPU job runs locally -> 0 Colab CLI calls!
        cpu_res = runner.run(
            {"id": "cpu-check-1", "hypothesis_id": "h01", "phase": "pilot", "round": 0,
             "timeout_seconds": 10, "gpu_ids": [], "script": "run_cpu.py"},
            src,
        )
        self.assertEqual(cpu_res["status"], "succeeded")
        self.assertEqual(cpu_res["accelerator"], "cpu")
        self.assertEqual(calls, [])

        # 2. Heavy 7B job runs on TPU v6e-1, syncs checkpoint to private HF, and auto-stops!
        tpu_res = runner.run(
            {"id": "tpu-exp-1", "hypothesis_id": "h01", "phase": "research", "round": 6,
             "timeout_seconds": 600, "gpu_ids": [0], "script": "run_tpu.py",
             "spec": {"models": ["Qwen/Qwen2.5-7B-Instruct"], "estimated_gpu_hours": 0.5}},
            src,
        )
        self.assertEqual(tpu_res["status"], "succeeded")
        self.assertEqual(tpu_res["accelerator"], "tpu_v6e1")
        self.assertEqual(tpu_res["metrics"]["accuracy"], 0.931)
        self.assertAlmostEqual(tpu_res["compute_units_used"], 1.5, places=3)
        subcmds = [c[0] for c in calls]
        self.assertIn("new", subcmds)
        self.assertIn("stop", subcmds)
        new_call = [c[1] for c in calls if c[0] == "new"][0]
        self.assertIn("--tpu", new_call)
        self.assertIn("V6E1", new_call)
        # Private HF checkpoint sync verified!
        self.assertIn("campaign/checkpoints/tpu-exp-1.tar.gz", fake_api.uploads)

        # 3. Compute-unit cap enforced cleanly!
        runner.max_compute_units = 1.0
        with self.assertRaises(BudgetExceeded):
            runner.run(
                {"id": "tpu-exp-2", "hypothesis_id": "h01", "phase": "research", "round": 6,
                 "timeout_seconds": 600, "gpu_ids": [0], "script": "run_tpu.py",
                 "spec": {"models": ["Qwen/Qwen2.5-7B-Instruct"], "estimated_gpu_hours": 0.5}},
                src,
            )

    def test_config_rejects_public_storage_and_allows_local_to_colab_migration(self):
        cfg_file = self.root / "bad.yaml"
        cfg_file.write_text(
            "execution:\n  backend: colab\n  gpu_ids: [0]\n"
            "storage:\n  enabled: true\n  private: false\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "private must be true"):
            load(cfg_file)

        # Switching an existing local campaign to colab + private HF storage keeps pinned digest identical!
        local_cfg = load(EXAMPLE)
        c1 = Campaign(copy.deepcopy(local_cfg), EXAMPLE, self.root / "camp")
        state = c1.state()
        c1._pinned(state)
        fp_local = state["config_fingerprint"]

        colab_cfg = copy.deepcopy(local_cfg)
        colab_cfg["execution"]["backend"] = "colab"
        colab_cfg["colab"]["default_accelerator"] = "tpu_v6e1"
        colab_cfg["storage"]["enabled"] = True
        colab_cfg["storage"]["hf_repo_id"] = "kimpro/aris-discovery-storage"
        c2 = Campaign(colab_cfg, EXAMPLE, self.root / "camp")
        c2._pinned(state)
        self.assertEqual(state["config_fingerprint"], fp_local)

    def test_monitor_cleanup_offloads_to_private_hf_and_diagnoses_tpu_oom(self):
        job_dir = self.root / "jobs" / "job-ok"
        ckpt = job_dir / "checkpoint"
        ckpt.mkdir(parents=True)
        (ckpt / "model.bin").write_bytes(b"X" * 2048)

        fake_api = _FakePrivateHFApi()
        storage = HFStorage(
            {"enabled": True, "hf_repo_id": "tester/private-store", "offload_on_disk_cleanup": True},
            api=fake_api,
        )
        runner_status = {"jobs": [{"id": "job-ok", "status": "succeeded", "job_dir": str(job_dir)}]}
        actions = cleanup_disk(self.root, runner_status=runner_status, target_free_gb=1.0, storage=storage)
        self.assertTrue(any(a["action"] == "offload_and_clear_succeeded_job_checkpoint" for a in actions))
        self.assertFalse((ckpt / "model.bin").exists())
        self.assertTrue((ckpt / ".hf_offloaded.json").is_file())
        self.assertIn("campaign/checkpoints/job-ok.tar.gz", fake_api.uploads)

        # TPU HBM OOM diagnosis
        tpu_job = self.root / "jobs" / "job-tpu-oom"
        tpu_job.mkdir(parents=True)
        (tpu_job / "output.log").write_text("RuntimeError: RESOURCE_EXHAUSTED: Out of memory allocating HBM\n", encoding="utf-8")
        diag = diagnose_job_failure(tpu_job)
        self.assertIsNotNone(diag)
        self.assertEqual(diag["kind"], "cuda_oom")

    def test_allocation_error_classification_and_acceptable_tiers(self):
        self.assertTrue(classify_allocation_error("HTTP 401 Unauthorized")["permanent"])
        self.assertTrue(classify_allocation_error("HTTP 403 Forbidden")["permanent"])
        self.assertTrue(classify_allocation_error("anything", balance=0.0)["permanent"])
        self.assertEqual(classify_allocation_error("HTTP 429 Too Many Requests Retry-After: 90")["retry_after"], 90.0)
        self.assertTrue(classify_allocation_error("ReadTimeout: timed out")["is_timeout"])
        self.assertFalse(classify_allocation_error("HTTP 503 Service Unavailable")["permanent"])
        self.assertFalse(classify_allocation_error("HTTP 400 Bad Request: capacity unavailable")["permanent"])
        self.assertTrue(classify_allocation_error("HTTP 400 Bad Request: malformed parameter")["permanent"])

        cfg = {"accelerators": ["tpu_v6e1", "gpu_l4", "gpu_a100", "gpu_h100"]}
        self.assertEqual(acceptable_accelerators_for("tpu_v6e1", cfg), ["tpu_v6e1"])
        self.assertEqual(acceptable_accelerators_for("gpu_l4", cfg), ["gpu_l4", "gpu_a100", "gpu_h100"])
        self.assertEqual(acceptable_accelerators_for("gpu_a100", cfg), ["gpu_a100", "gpu_h100"])

    def test_adaptive_backoff_reconciliation_wrong_hw_and_permanent_stop(self):
        slept = []
        now = [0.0]

        def fake_sleep(sec):
            slept.append(round(sec, 2))
            now[0] += sec

        # Scenario 1: 503 (#1=180s) -> 503 (#2=180+120=300s) -> 429 (1800s) -> wrong HW (T4 released, 180s) -> timeout reconciled!
        events = [
            ("new", 1, "", "Backend returned HTTP 503 Service Unavailable"),
            ("new", 1, "", "Backend returned HTTP 502 Bad Gateway"),
            ("new", 1, "", "HTTP 429 Too Many Requests"),
            ("new", 0, "[colab] Session READY.\n", ""),  # wrong HW (T4)
            ("new", 1, "", "Allocation request for V6E1 timed out"),  # reconciled via sessions!
        ]
        stop_calls = []
        sess_state = {"after_wrong": False, "after_timeout": False}

        def fake_cli(cmd, timeout=None, env=None):
            sub = cmd[4]
            if sub == "usage":
                return subprocess.CompletedProcess(cmd, 0, "Current balance: 999.00 compute units\n", "")
            if sub == "sessions":
                if sess_state["after_timeout"]:
                    return subprocess.CompletedProcess(
                        cmd, 0, "[v6e-sess] m-s-1 | Hardware: V6E1 | Shape: Standard | Variant: TPU\n", ""
                    )
                if sess_state["after_wrong"]:
                    sess_state["after_wrong"] = False
                    return subprocess.CompletedProcess(
                        cmd, 0, "[v6e-sess] m-s-bad | Hardware: T4 | Shape: Standard | Variant: GPU\n", ""
                    )
                return subprocess.CompletedProcess(cmd, 0, "[colab] No active sessions found on server.\n", "")
            if sub == "stop":
                stop_calls.append(cmd)
                return subprocess.CompletedProcess(cmd, 0, "[colab] Session terminated.\n", "")
            if sub == "new":
                _, rc, out, err = events.pop(0)
                if rc == 0:
                    sess_state["after_wrong"] = True
                elif "timed out" in err:
                    sess_state["after_timeout"] = True
                return subprocess.CompletedProcess(cmd, rc, out, err)
            raise AssertionError(cmd)

        runner = ColabRunner(
            self.root / "exec_retry",
            {"backend": "colab", "gpu_ids": [0]},
            colab_cfg={
                "accelerators": ["tpu_v6e1"],
                "retry_initial_delay_seconds": 180,
                "retry_backoff_multiplier": 1.5,
                "retry_max_delay_seconds": 1200,
                "retry_jitter_fraction": 0.2,
                "retry_max_total_seconds": 86400,
                "rate_limit_default_wait_seconds": 1800,
            },
            cli_runner=fake_cli,
            sleep_fn=fake_sleep,
            rand_fn=lambda lo, hi: (lo + hi) / 2.0,  # midpoint: 1.0 for [0.8,1.2], 120.0 for [60,180]
            clock_fn=lambda: now[0],
        )
        sname, acc, owned, attempts = runner.allocate_session("v6e-sess", "tpu_v6e1")
        self.assertEqual((sname, acc, owned), ("v6e-sess", "tpu_v6e1", True))
        self.assertEqual(slept, [180.0, 300.0, 1800.0, 180.0])  # 3m (5xx#1), 3m+2m (5xx#2), 30m (429), 3m (wrong HW)
        self.assertEqual(len(stop_calls), 1)  # wrong T4 was released immediately!
        self.assertEqual([a["kind"] for a in attempts], ["server_5xx", "server_5xx", "rate_limited", "wrong_hardware", "timeout"])

        # Scenario 2: Permanent 403 stops immediately with 0 sleeps!
        slept2 = []

        def auth_fail_cli(cmd, timeout=None, env=None):
            sub = cmd[4]
            if sub == "usage":
                return subprocess.CompletedProcess(cmd, 0, "Current balance: 999.00 compute units\n", "")
            if sub == "sessions":
                return subprocess.CompletedProcess(cmd, 0, "[colab] No active sessions found on server.\n", "")
            if sub == "new":
                return subprocess.CompletedProcess(cmd, 1, "", "HTTP 403 Forbidden")
            raise AssertionError(cmd)

        runner2 = ColabRunner(
            self.root / "exec_auth",
            {"backend": "colab", "gpu_ids": [0]},
            colab_cfg={"accelerators": ["tpu_v6e1"]},
            cli_runner=auth_fail_cli,
            sleep_fn=slept2.append,
        )
        with self.assertRaisesRegex(ExecutionError, "Permanent Colab allocation error"):
            runner2.allocate_session("v6e-auth", "tpu_v6e1")
        self.assertEqual(slept2, [])

    def test_colab_runner_migrates_local_runner_sqlite_seamlessly(self):
        from discovery.execution import Runner

        exec_dir = self.root / "migrated_exec"
        local_runner = Runner(exec_dir, {"backend": "local", "gpu_ids": []})
        src = self.root / "m_src"
        src.mkdir()
        (src / "ok.py").write_text(
            "import json, os\nopen(os.environ['RESEARCH_RESULT'], 'w').write(json.dumps({'ok': 1}))\n",
            encoding="utf-8",
        )
        res = local_runner.run(
            {"id": "local-prior-1", "hypothesis_id": "H01", "phase": "research", "round": 7,
             "timeout_seconds": 10, "gpu_ids": [], "script": "ok.py"},
            src,
        )
        self.assertEqual(res["status"], "succeeded")

        # Now open the exact same execution dir with ColabRunner AND run a new remote job (migrates schema cleanly!).
        def fake_cli(cmd, **kw):
            sub = cmd[4]
            if sub == "usage":
                return subprocess.CompletedProcess(cmd, 0, "Current balance: 998.00 compute units\n", "")
            if sub == "sessions":
                return subprocess.CompletedProcess(cmd, 0, "[colab] No active sessions found on server.\n", "")
            if sub in {"new", "upload", "exec", "stop"}:
                return subprocess.CompletedProcess(cmd, 0, "OK\n", "")
            if sub == "download":
                remote_path, local_path = cmd[-2], Path(cmd[-1])
                local_path.parent.mkdir(parents=True, exist_ok=True)
                if remote_path.endswith("meta.json"):
                    local_path.write_text(json.dumps({"returncode": 0, "elapsed_seconds": 1.0, "has_result": True}), encoding="utf-8")
                elif remote_path.endswith("result.json"):
                    local_path.write_text(json.dumps({"ok": 2}), encoding="utf-8")
                else:
                    local_path.write_text("log\n", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, "OK\n", "")
            raise AssertionError(cmd)

        colab_runner = ColabRunner(
            exec_dir,
            {"backend": "colab", "gpu_ids": [0]},
            colab_cfg={"accelerators": ["gpu_t4"], "default_accelerator": "gpu_t4", "kernel_warmup_seconds": 0},
            cli_runner=fake_cli,
        )
        st = colab_runner.status()
        self.assertEqual(st["backend"], "colab")
        self.assertTrue(any(j["id"] == "local-prior-1" and j["status"] == "succeeded" for j in st["jobs"]))
        r2 = colab_runner.run(
            {"id": "colab-after-migrate-1", "hypothesis_id": "H01", "phase": "research", "round": 8,
             "timeout_seconds": 60, "gpu_ids": [0], "script": "ok.py"},
            src,
        )
        self.assertEqual(r2["status"], "succeeded")
        self.assertEqual(r2["metrics"]["ok"], 2)

    def test_parallel_dedicated_t4_sessions_isolated_and_semaphore_capped(self):
        import threading
        import time
        from concurrent.futures import ThreadPoolExecutor

        src = self.root / "par_src"
        src.mkdir()
        (src / "ok.py").write_text("print('ok')\n", encoding="utf-8")

        state_lock = threading.Lock()
        live_sessions: dict[str, str] = {}
        exec_active = 0
        max_exec_active = 0
        used_sessions_per_job: dict[str, str] = {}
        stopped_sessions: list[str] = []

        def fake_cli(cmd, **kw):
            nonlocal exec_active, max_exec_active
            sub = cmd[4]
            if sub == "usage":
                return subprocess.CompletedProcess(cmd, 0, "Current balance: 997.00 compute units\n", "")
            if sub == "sessions":
                with state_lock:
                    if not live_sessions:
                        return subprocess.CompletedProcess(cmd, 0, "[colab] No active sessions found on server.\n", "")
                    lines = [f"[{s}] m-t4-{i} | Hardware: T4 | Shape: Standard | Variant: GPU" for i, s in enumerate(live_sessions)]
                    return subprocess.CompletedProcess(cmd, 0, "\n".join(lines) + "\n", "")
            if sub == "new":
                sname = cmd[cmd.index("-s") + 1]
                with state_lock:
                    live_sessions[sname] = "T4"
                return subprocess.CompletedProcess(cmd, 0, f"[colab] Session '{sname}' READY.\n", "")
            if sub == "upload":
                return subprocess.CompletedProcess(cmd, 0, "OK\n", "")
            if sub == "exec":
                sname = cmd[cmd.index("-s") + 1]
                jid_env = next(a for a in cmd if a.startswith("RESEARCH_JOB_ID="))
                jid = jid_env.split("=", 1)[1]
                with state_lock:
                    used_sessions_per_job[jid] = sname
                    exec_active += 1
                    max_exec_active = max(max_exec_active, exec_active)
                time.sleep(0.15)
                with state_lock:
                    exec_active -= 1
                return subprocess.CompletedProcess(cmd, 0, "OK\n", "")
            if sub == "download":
                remote_path, local_path = cmd[-2], Path(cmd[-1])
                local_path.parent.mkdir(parents=True, exist_ok=True)
                if remote_path.endswith("meta.json"):
                    local_path.write_text(json.dumps({"returncode": 0, "elapsed_seconds": 0.2, "has_result": True}), encoding="utf-8")
                elif remote_path.endswith("result.json"):
                    local_path.write_text(json.dumps({"ok": 1}), encoding="utf-8")
                else:
                    local_path.write_text("log\n", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, "OK\n", "")
            if sub == "stop":
                sname = cmd[cmd.index("-s") + 1]
                with state_lock:
                    live_sessions.pop(sname, None)
                    stopped_sessions.append(sname)
                return subprocess.CompletedProcess(cmd, 0, "[colab] Stopped.\n", "")
            raise AssertionError(cmd)

        # Even with attach_existing_session=True, parallel jobs must NEVER steal an active job's session!
        runner = ColabRunner(
            self.root / "parallel_exec",
            {"backend": "colab", "gpu_ids": [0], "max_parallel_jobs": 2},
            colab_cfg={
                "accelerators": ["gpu_t4"],
                "default_accelerator": "gpu_t4",
                "attach_existing_session": True,
                "auto_stop_after_job": True,
                "kernel_warmup_seconds": 0,
            },
            cli_runner=fake_cli,
        )

        jobs = [
            {"id": f"par-job-{i}", "hypothesis_id": "H01", "phase": "research", "round": 9,
             "timeout_seconds": 60, "gpu_ids": [0], "script": "ok.py"}
            for i in range(1, 4)
        ]
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(lambda j: runner.run(j, src), jobs))

        self.assertTrue(all(r["status"] == "succeeded" for r in results))
        self.assertEqual(len(set(used_sessions_per_job.values())), 3)  # Every job got its own dedicated T4 session!
        self.assertEqual(max_exec_active, 2)  # Ran 2 T4 sessions concurrently, capped by max_parallel_jobs=2!
        self.assertEqual(len(live_sessions), 0)  # All 3 dedicated T4 sessions cleanly stopped!
        self.assertEqual(len(stopped_sessions), 3)

    def test_allocation_wait_not_billed_as_gpu_hours(self):
        src = self.root / "wait_src"
        src.mkdir()
        (src / "ok.py").write_text("print('ok')\n", encoding="utf-8")

        now = [0.0]
        new_calls = [0]

        def fake_clock():
            return now[0]

        def fake_sleep(sec):
            now[0] += float(sec)

        def fake_cli(cmd, **kw):
            sub = cmd[4]
            if sub == "usage":
                return subprocess.CompletedProcess(cmd, 0, "Current balance: 900.00 compute units\n", "")
            if sub == "sessions":
                if new_calls[0] >= 2:
                    return subprocess.CompletedProcess(cmd, 0, "[s1] m-l4 | Hardware: L4 | Shape: Standard | Variant: GPU\n", "")
                return subprocess.CompletedProcess(cmd, 0, "[colab] No active sessions found on server.\n", "")
            if sub == "new":
                new_calls[0] += 1
                if new_calls[0] == 1:
                    return subprocess.CompletedProcess(cmd, 1, "", "HTTP 503 Service Unavailable")
                return subprocess.CompletedProcess(cmd, 0, "[colab] READY.\n", "")
            if sub == "upload":
                return subprocess.CompletedProcess(cmd, 0, "OK\n", "")
            if sub == "exec":
                now[0] += 90.0  # 90 seconds of actual GPU execution
                return subprocess.CompletedProcess(cmd, 0, "OK\n", "")
            if sub == "download":
                remote_path, local_path = cmd[-2], Path(cmd[-1])
                local_path.parent.mkdir(parents=True, exist_ok=True)
                if remote_path.endswith("meta.json"):
                    local_path.write_text(json.dumps({"returncode": 0, "elapsed_seconds": 90.0, "has_result": True}), encoding="utf-8")
                elif remote_path.endswith("result.json"):
                    local_path.write_text(json.dumps({"ok": 1}), encoding="utf-8")
                else:
                    local_path.write_text("log\n", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, "OK\n", "")
            if sub == "stop":
                return subprocess.CompletedProcess(cmd, 0, "[colab] Stopped.\n", "")
            raise AssertionError(cmd)

        runner = ColabRunner(
            self.root / "wait_billing",
            {"backend": "colab", "gpu_ids": [0], "max_round_gpu_hours": 1.0},
            colab_cfg={
                "accelerators": ["gpu_l4"],
                "default_accelerator": "gpu_l4",
                "attach_existing_session": False,
                "auto_stop_after_job": False,
                "kernel_warmup_seconds": 0,
                "retry_initial_delay_seconds": 7200,  # 2 hours waiting in allocation!
            },
            cli_runner=fake_cli,
            sleep_fn=fake_sleep,
            clock_fn=fake_clock,
            rand_fn=lambda a, b: a,
        )
        res = runner.run(
            {"id": "wait-job-1", "hypothesis_id": "H01", "phase": "research", "round": 12,
             "timeout_seconds": 300, "gpu_ids": [0], "script": "ok.py"},
            src,
        )
        self.assertEqual(res["status"], "succeeded")
        self.assertAlmostEqual(res["allocation_wait_seconds"], 7200.0, places=1)
        self.assertAlmostEqual(res["elapsed_seconds"], 90.0, places=1)
        self.assertAlmostEqual(res["billed_gpu_hours"], 90.0 / 3600.0, places=4)


if __name__ == "__main__":
    unittest.main()
