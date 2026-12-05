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
    detect_colab_hardware,
    parse_colab_sessions,
    parse_colab_usage,
    route_accelerator,
)
from discovery.config import load
from discovery.engineering import execution_contract_for
from discovery.execution import BudgetExceeded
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
            colab_cfg={"accelerators": ["tpu_v6e1", "gpu_l4"], "max_total_compute_units": 500, "auto_stop_after_job": True},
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


if __name__ == "__main__":
    unittest.main()
