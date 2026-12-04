"""Tests for periodic 20-minute host/GPU/disk/OOM health monitoring."""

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
from discovery.monitor import CampaignMonitor, collect_health, format_health_summary, record_health


class MonitorTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_defaults_enable_20_minute_monitoring(self):
        cfg_path = self.root / "research_config.yaml"
        cfg_path.write_text("project:\n  name: monitor-defaults\n", encoding="utf-8")
        cfg = load(cfg_path)
        mon = cfg["monitoring"]
        self.assertTrue(mon["enabled"])
        self.assertEqual(mon["interval_seconds"], 1200)
        self.assertTrue(mon["auto_pause_on_critical_disk"])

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

    def test_campaign_monitor_writes_history_and_auto_pauses_on_critical_disk(self):
        paused_snapshots = []
        buf = io.StringIO()
        fake_disks = [{"path": "/", "total_gb": 65.0, "used_gb": 62.0, "free_gb": 3.0, "used_pct": 95.4}]

        with (
            patch("discovery.monitor._disk_stats", return_value=(fake_disks, 18.0)),
            patch("discovery.monitor._ram_stats", return_value={"total_mb": 32000, "available_mb": 20000, "used_pct": 37.5}),
            patch("discovery.monitor._gpu_stats", return_value=[]),
        ):
            with CampaignMonitor(
                self.root,
                gpu_ids=[],
                settings={"enabled": True, "interval_seconds": 60, "auto_pause_on_critical_disk": True},
                on_critical_disk=paused_snapshots.append,
                stream=buf,
            ):
                deadline = time.time() + 3.0
                while not (self.root / "health" / "latest.json").exists() and time.time() < deadline:
                    time.sleep(0.05)

        self.assertTrue((self.root / "health" / "latest.json").is_file())
        self.assertTrue((self.root / "health" / "history.jsonl").is_file())
        self.assertGreaterEqual(len(paused_snapshots), 1)
        self.assertIn("DISK_CRITICAL", buf.getvalue())

    def test_cli_monitor_outputs_json_and_fails_on_critical_when_requested(self):
        cfg_path = self.root / "research_config.yaml"
        cfg_path.write_text(
            "project:\n  name: cli-mon\nmodels:\n"
            "  researcher: {provider: mock, model: mock}\n"
            "  executor: {provider: mock, model: mock}\n"
            "  code_auditor: {provider: mock, model: mock}\n"
            "  scientific_supervisor: {provider: mock, model: mock}\n"
            "execution:\n  gpu_ids: []\n",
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
