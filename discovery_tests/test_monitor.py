"""Tests for periodic 20-minute host/GPU/disk/OOM monitoring and auto-remediation."""

import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from discovery.cli import main as cli_main
from discovery.config import load
from discovery.monitor import (
    CampaignMonitor,
    cleanup_disk,
    collect_health,
    diagnose_job_failure,
    format_health_summary,
)


class MonitorTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_defaults_enable_20_minute_monitoring_and_auto_cleanup(self):
        cfg_path = self.root / "research_config.yaml"
        cfg_path.write_text("project:\n  name: monitor-defaults\n", encoding="utf-8")
        cfg = load(cfg_path)
        mon = cfg["monitoring"]
        self.assertTrue(mon["enabled"])
        self.assertEqual(mon["interval_seconds"], 1200)
        self.assertTrue(mon["auto_cleanup_disk"])
        self.assertTrue(mon["auto_pause_on_critical_disk"])
        self.assertEqual(mon["target_free_disk_gb"], 12)

    def test_detects_oom_disk_full_vram_ram_and_stalled_job(self):
        job_dir = self.root / "execution" / "jobs" / "pilot-000-001"
        job_dir.mkdir(parents=True)
        out_log = job_dir / "output.log"
        out_log.write_text("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB.\n", encoding="utf-8")
        old_time = time.time() - 30 * 60
        os.utime(out_log, (old_time, old_time))

        job_dir2 = self.root / "execution" / "jobs" / "pilot-000-002"
        job_dir2.mkdir(parents=True)
        (job_dir2 / "worker.log").write_text("OSError: [Errno 28] No space left on device\n", encoding="utf-8")

        runner_status = {
            "jobs": [
                {"id": "pilot-000-001", "status": "running", "job_dir": str(job_dir)},
                {"id": "pilot-000-002", "status": "failed", "job_dir": str(job_dir2)},
            ]
        }
        fake_disks = [{"path": "/", "total_gb": 100.0, "used_gb": 95.0, "free_gb": 4.0, "used_pct": 95.0}]
        fake_ram = {"total_mb": 64000, "available_mb": 3200, "used_pct": 95.0}
        fake_gpus = [{
            "index": 0, "name": "RTX 3090", "gpu_util_pct": 0.0, "mem_util_pct": 96.0,
            "vram_used_mb": 23600.0, "vram_total_mb": 24576.0, "vram_used_pct": 96.0,
            "temp_c": 55.0, "power_w": 110.0,
        }]

        with (
            patch("discovery.monitor._disk_stats", return_value=(fake_disks, 28.5)),
            patch("discovery.monitor._ram_stats", return_value=fake_ram),
            patch("discovery.monitor._gpu_stats", return_value=fake_gpus),
        ):
            snap = collect_health(self.root, gpu_ids=[0], runner_status=runner_status)

        codes = {a["code"] for a in snap["alerts"]}
        self.assertEqual(snap["status"], "CRITICAL")
        self.assertTrue({"DISK_CRITICAL", "RAM_HIGH", "VRAM_HIGH", "OOM_DETECTED", "DISK_FULL_ERROR", "JOB_STALLED"} <= codes)
        summary = format_health_summary(snap)
        self.assertIn("DISK_CRITICAL", summary)
        self.assertIn("OOM_DETECTED", summary)

        diag1 = diagnose_job_failure(job_dir)
        self.assertEqual(diag1["kind"], "cuda_oom")
        self.assertTrue(diag1["remediation"])
        diag2 = diagnose_job_failure(job_dir2)
        self.assertEqual(diag2["kind"], "disk_full")

        gated_dir = self.root / "execution" / "jobs" / "pilot-000-003"
        gated_dir.mkdir(parents=True)
        (gated_dir / "output.log").write_text(
            "OSError: You are trying to access a gated repo.\n401 Client Error.\n",
            encoding="utf-8",
        )
        diag3 = diagnose_job_failure(gated_dir)
        self.assertEqual(diag3["kind"], "gated_repo")

    def test_cleanup_disk_evicts_old_hf_and_succeeded_ckpt_but_preserves_failed_ckpt_and_active_model(self):
        hf_hub = self.root / "hf_home" / "hub"
        old_model = hf_hub / "models--org--old-model"
        active_model = hf_hub / "models--org--active-model"
        old_model.mkdir(parents=True)
        active_model.mkdir(parents=True)
        (old_model / "weights.bin").write_bytes(b"x" * 2048)
        (active_model / "weights.bin").write_bytes(b"y" * 2048)
        old_ts = time.time() - 3600
        os.utime(old_model, (old_ts, old_ts))
        os.utime(active_model, (old_ts, old_ts))

        ok_job = self.root / "execution" / "jobs" / "job-ok"
        (ok_job / "checkpoint").mkdir(parents=True)
        (ok_job / "checkpoint" / "tmp.pt").write_bytes(b"z" * 2048)
        (ok_job / "result.json").write_text('{"ok": true}', encoding="utf-8")

        fail_job = self.root / "execution" / "jobs" / "job-fail"
        (fail_job / "checkpoint").mkdir(parents=True)
        (fail_job / "checkpoint" / "resume.pt").write_bytes(b"w" * 2048)

        run_job = self.root / "execution" / "jobs" / "job-run"
        run_job.mkdir(parents=True)
        (run_job / "output.log").write_text("Loading org/active-model...\n", encoding="utf-8")

        runner_status = {
            "jobs": [
                {"id": "job-ok", "status": "succeeded", "job_dir": str(ok_job)},
                {"id": "job-fail", "status": "failed", "job_dir": str(fail_job)},
                {"id": "job-run", "status": "running", "job_dir": str(run_job)},
            ]
        }

        low_disk = [{"path": "/", "total_gb": 65.0, "used_gb": 62.0, "free_gb": 3.0, "used_pct": 95.4}]
        with (
            patch.dict(os.environ, {"HF_HOME": str(self.root / "hf_home")}),
            patch("discovery.monitor._disk_stats", return_value=(low_disk, 1.0)),
            patch("discovery.monitor._dir_size_bytes", return_value=2 * 1024 ** 3),
        ):
            actions = cleanup_disk(self.root, runner_status=runner_status, target_free_gb=12.0, min_age_minutes=30.0)

        action_names = [a["action"] for a in actions]
        self.assertIn("clear_succeeded_job_checkpoint", action_names)
        self.assertIn("evict_old_hf_model_cache", action_names)
        self.assertFalse(old_model.exists())
        self.assertTrue(active_model.exists())
        self.assertTrue((ok_job / "result.json").exists())
        self.assertFalse((ok_job / "checkpoint").exists())
        self.assertTrue((fail_job / "checkpoint" / "resume.pt").exists())

    def test_campaign_monitor_recovers_via_auto_cleanup_without_pausing(self):
        paused_snapshots = []
        buf = io.StringIO()
        low_disk = [{"path": "/", "total_gb": 65.0, "used_gb": 62.0, "free_gb": 3.0, "used_pct": 95.4}]
        recovered_disk = [{"path": "/", "total_gb": 65.0, "used_gb": 45.0, "free_gb": 20.0, "used_pct": 69.2}]

        with (
            patch("discovery.monitor._disk_stats", side_effect=[(low_disk, 25.0), (recovered_disk, 8.0)]),
            patch("discovery.monitor._ram_stats", return_value={"total_mb": 32000, "available_mb": 20000, "used_pct": 37.5}),
            patch("discovery.monitor._gpu_stats", return_value=[]),
            patch("discovery.monitor.cleanup_disk", return_value=[{"action": "evict_old_hf_model_cache", "path": "/hf/old", "freed_gb": 17.0}]),
        ):
            mon = CampaignMonitor(
                self.root,
                gpu_ids=[],
                settings={"enabled": True, "interval_seconds": 60, "auto_cleanup_disk": True, "auto_pause_on_critical_disk": True},
                on_critical_disk=paused_snapshots.append,
                stream=buf,
            )
            snap = mon.check_once()

        self.assertEqual(snap["status"], "OK")
        self.assertEqual(len(paused_snapshots), 0)
        self.assertIn("AUTO-REMEDIATE", buf.getvalue())

    def test_campaign_monitor_pauses_only_as_last_resort_when_disk_stays_critical(self):
        paused_snapshots = []
        buf = io.StringIO()
        low_disk = [{"path": "/", "total_gb": 65.0, "used_gb": 62.0, "free_gb": 3.0, "used_pct": 95.4}]

        with (
            patch("discovery.monitor._disk_stats", return_value=(low_disk, 18.0)),
            patch("discovery.monitor._ram_stats", return_value={"total_mb": 32000, "available_mb": 20000, "used_pct": 37.5}),
            patch("discovery.monitor._gpu_stats", return_value=[]),
            patch("discovery.monitor.cleanup_disk", return_value=[]),
        ):
            mon = CampaignMonitor(
                self.root,
                gpu_ids=[],
                settings={"enabled": True, "interval_seconds": 60, "auto_cleanup_disk": True, "auto_pause_on_critical_disk": True},
                on_critical_disk=paused_snapshots.append,
                stream=buf,
            )
            snap = mon.check_once()

        self.assertEqual(snap["status"], "CRITICAL")
        self.assertEqual(len(paused_snapshots), 1)
        self.assertIn("DISK_CRITICAL", buf.getvalue())

    def test_cli_monitor_outputs_json_and_fails_on_critical_when_requested(self):
        cfg_path = self.root / "research_config.yaml"
        cfg_path.write_text(
            "project:\n  name: cli-mon\nmodels:\n"
            "  researcher: {provider: mock, model: mock}\n"
            "  executor: {provider: mock, model: mock}\n"
            "  code_auditor: {provider: mock, model: mock}\n"
            "  scientific_supervisor: {provider: mock, model: mock}\n"
            "execution:\n  gpu_ids: []\n"
            "monitoring:\n  auto_cleanup_disk: false\n",
            encoding="utf-8",
        )
        fake_disks = [{"path": "/", "total_gb": 65.0, "used_gb": 63.0, "free_gb": 2.0, "used_pct": 96.9}]
        out = io.StringIO()
        with (
            patch("discovery.monitor._disk_stats", return_value=(fake_disks, 10.0)),
            patch("discovery.monitor._ram_stats", return_value={"total_mb": 16000, "available_mb": 12000, "used_pct": 25.0}),
            patch("discovery.monitor._gpu_stats", return_value=[]),
            patch("sys.stdout", out),
        ):
            code = cli_main(["--config", str(cfg_path), "monitor", "--fail-on-critical"])
        self.assertEqual(code, 2)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["status"], "CRITICAL")


if __name__ == "__main__":
    unittest.main()
