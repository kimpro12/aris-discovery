"""Regression tests for CPU-only process supervision and logical GPU accounting."""

import concurrent.futures
import json
import os
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from discovery.execution import ExecutionError, Runner, _process_identity


@unittest.skipUnless(sys.platform == "linux", "Linux process ownership is required")
class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.runner = Runner(self.root / "state", {"gpu_ids": [0], "max_parallel_jobs": 2})

    def script(self, body, name="recipe.py"):
        (self.source / name).write_text(body)
        return name

    def job(self, job_id, script="recipe.py", **changes):
        return {
            "id": job_id, "script": script, "phase": "pilot",
            "hypothesis_id": "hypothesis-a", "round": 0,
            "timeout_seconds": 3, "gpu_ids": [], **changes,
        }

    def wait_until(self, predicate, timeout=4):
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            if predicate():
                return
            time.sleep(0.025)
        self.fail("Condition did not become true before test deadline")

    def test_metrics_fifo_cannot_stall_worker(self):
        self.script("import os\nos.mkfifo(os.environ['RESEARCH_RESULT'])\n")
        result = self.runner.run(self.job("special-result", timeout_seconds=1), self.source)
        self.assertEqual(result["status"], "unstable")
        self.assertIn("regular file", result["message"])

    def test_detached_child_with_clean_environment_is_reaped(self):
        self.script(
            "import os, subprocess, sys, time\nfrom pathlib import Path\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)'], "
            "env={}, start_new_session=True)\n"
            "Path('child').write_text(str(child.pid))\n"
            "time.sleep(20)\n"
        )
        result = self.runner.run(self.job("detached", timeout_seconds=1), self.source)
        pid = int((Path(result["job_dir"]) / "child").read_text())
        self.assertEqual(result["status"], "timeout")
        self.assertIsNone(_process_identity(pid))

    def test_generated_recipe_does_not_inherit_provider_credentials(self):
        self.script(
            "import json, os\nfrom pathlib import Path\n"
            "Path(os.environ['RESEARCH_RESULT']).write_text(json.dumps("
            "{'credential_visible': 'OPENAI_API_KEY' in os.environ}))\n"
        )
        with patch.dict(os.environ, {"OPENAI_API_KEY": "mock-value"}):
            result = self.runner.run(self.job("env"), self.source)
        self.assertEqual(result["metrics"], {"credential_visible": False})

    def test_success_and_idempotent_duplicate_attempt(self):
        self.script(
            "import os\nfrom pathlib import Path\n"
            "with open('launches', 'a') as f: f.write('launch\\n')\n"
            "Path(os.environ['RESEARCH_RESULT']).write_text('{\"accuracy\": 0.5}')\n"
        )
        job = self.job("test")
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            pending = [pool.submit(self.runner.run, job, self.source) for _ in range(2)]
            first, second = [future.result(timeout=5) for future in pending]
        self.assertEqual(first, second)
        self.assertEqual(first["status"], "succeeded")
        self.assertEqual(first["metrics"], {"accuracy": 0.5})
        self.assertEqual(first["billed_gpu_hours"], 0)
        self.assertEqual((Path(first["job_dir"]) / "launches").read_text(), "launch\n")
        with self.assertRaisesRegex(ExecutionError, "different specification"):
            self.runner.run(dict(job, args=["different"]), self.source)

    def test_four_gpu_budgets_are_enforced_before_launch(self):
        self.script("raise RuntimeError('must not launch')\n")
        for scope in ("total", "total_pilot", "hypothesis", "round"):
            with self.subTest(scope=scope):
                runner = Runner(self.root / scope, {
                    "gpu_ids": [0], f"max_{scope}_gpu_hours": 0.0001,
                })
                with self.assertRaisesRegex(ExecutionError, "budget"):
                    runner.run(self.job("refused", gpu_ids=[0]), self.source)
                self.assertEqual(runner.status()["jobs"], [])

    def test_concurrent_jobs_reserve_distinct_devices_and_budget(self):
        self.script(
            "import time\nfrom pathlib import Path\n"
            "Path('started').touch()\ntime.sleep(20)\n"
        )
        runner = Runner(self.root / "shared", {
            "gpu_ids": [0, 1], "max_parallel_jobs": 2, "max_total_gpu_hours": 0.001,
        })
        with concurrent.futures.ThreadPoolExecutor() as pool:
            first = pool.submit(runner.run, self.job("active", gpu_ids=[0]), self.source)
            self.wait_until((runner.root / "jobs" / "active" / "started").exists)
            try:
                self.assertGreater(runner.status()["reserved_gpu_hours"], 0)
                with self.assertRaisesRegex(ExecutionError, "already reserved"):
                    runner.run(self.job("same-gpu", gpu_ids=[0]), self.source)
                with self.assertRaisesRegex(ExecutionError, "total GPU-hour budget"):
                    runner.run(self.job("different-gpu", gpu_ids=[1]), self.source)
            finally:
                runner.cancel("active")
            self.assertEqual(first.result(4)["status"], "cancelled")
        self.assertEqual(runner.status()["reserved_gpu_hours"], 0)

    def test_per_experiment_timeout_is_bounded_before_launch(self):
        self.script("raise RuntimeError('must not launch')\n")
        runner = Runner(self.root / "bounded", {"max_job_timeout_seconds": 1})
        with self.assertRaisesRegex(ExecutionError, "max_job_timeout_seconds"):
            runner.run(self.job("too-long"), self.source)
        self.assertFalse(runner.status()["jobs"])

    def test_timeout_kills_owned_children_and_bills_failed_gpu_time(self):
        self.script(
            "import subprocess, sys, time\n"
            "from pathlib import Path\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)'],"
            " start_new_session=True)\n"
            "Path('child').write_text(str(child.pid))\n"
            "time.sleep(20)\n"
        )
        unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"])
        try:
            result = self.runner.run(self.job("timeout", timeout_seconds=0.35, gpu_ids=[0]), self.source)
            self.assertEqual(result["status"], "timeout")
            self.assertGreater(result["billed_gpu_hours"], 0)
            self.assertEqual(self.runner.status()["reserved_gpu_hours"], 0)
            self.assertEqual(self.runner.status()["spent_gpu_hours"], result["billed_gpu_hours"])
            child_pid = int((Path(result["job_dir"]) / "child").read_text())
            self.wait_until(lambda: _process_identity(child_pid) is None)
            self.assertIsNone(unrelated.poll())
        finally:
            unrelated.kill()
            unrelated.wait()

    def test_cancellation_and_emergency_stop(self):
        self.script(
            "import time\nfrom pathlib import Path\n"
            "Path('started').touch()\ntime.sleep(20)\n"
        )
        with concurrent.futures.ThreadPoolExecutor() as pool:
            first = pool.submit(self.runner.run, self.job("cancel"), self.source)
            self.wait_until((self.runner.root / "jobs" / "cancel" / "started").exists)
            self.assertTrue(self.runner.cancel("cancel"))
            self.assertEqual(first.result(4)["status"], "cancelled")
            second = pool.submit(self.runner.run, self.job("stop"), self.source)
            self.wait_until((self.runner.root / "jobs" / "stop" / "started").exists)
            self.runner.stop()
            self.assertEqual(second.result(4)["status"], "cancelled")
        with self.assertRaisesRegex(ExecutionError, "Emergency stop"):
            self.runner.run(self.job("stopped"), self.source)
        self.runner.resume()
        self.assertFalse(self.runner.status()["stopped"])

    def test_heartbeat_and_nonfinite_metrics_have_distinct_statuses(self):
        slow = self.script("import time\ntime.sleep(4)\n", "slow.py")
        stalled = self.runner.run(self.job("stalled", slow, heartbeat_seconds=0.12), self.source)
        self.assertEqual(stalled["status"], "stalled")
        unstable = self.script(
            "import os, time\nfrom pathlib import Path\n"
            "Path(os.environ['RESEARCH_RESULT']).write_text('{\"loss\": NaN}')\n"
            "time.sleep(4)\n",
            "unstable.py",
        )
        stopped = self.runner.run(self.job("unstable", unstable), self.source)
        self.assertEqual(stopped["status"], "unstable")
        self.assertIsNone(stopped["metrics"])

    def test_worker_loss_reconciles_and_checkpoint_resumes_with_new_id(self):
        original = self.script(
            "import os, time\nfrom pathlib import Path\n"
            "Path(os.environ['RESEARCH_CHECKPOINT'], 'progress').write_text('43')\n"
            "Path('child').write_text(str(os.getpid()))\n"
            "time.sleep(20)\n",
            "original.py",
        )
        restart = self.script(
            "import json, os\nfrom pathlib import Path\n"
            "progress = int(Path(os.environ['RESEARCH_RESUME_FROM'], 'progress').read_text())\n"
            "Path(os.environ['RESEARCH_RESULT']).write_text(json.dumps({'progress': progress}))\n",
            "restart.py",
        )
        with concurrent.futures.ThreadPoolExecutor() as pool:
            lost = pool.submit(self.runner.run, self.job("lost", original, gpu_ids=[0]), self.source)
            self.wait_until((self.runner.root / "jobs" / "lost" / "child").exists)
            with sqlite3.connect(self.runner.database) as db:
                worker_pid = db.execute("SELECT worker_pid FROM jobs WHERE id='lost'").fetchone()[0]
            os.kill(worker_pid, signal.SIGKILL)
            result = lost.result(4)
        self.assertEqual(result["status"], "interrupted")
        self.assertGreaterEqual(result["billed_gpu_hours"], 3 / 3600)
        child_pid = int((Path(result["job_dir"]) / "child").read_text())
        self.wait_until(lambda: _process_identity(child_pid) is None)
        resumed = self.runner.run(self.job("resumed", restart, resume_from="lost"), self.source)
        self.assertEqual(resumed["status"], "succeeded")
        self.assertEqual(resumed["metrics"], {"progress": 43})

    def test_launcher_crash_does_not_orphan_or_duplicate_job(self):
        path = self.script(
            "import os, time\nfrom pathlib import Path\n"
            "Path('launched').touch()\n"
            "time.sleep(0.6)\n"
            "Path(os.environ['RESEARCH_RESULT']).write_text('{\"valid\": true}')\n",
            "detached.py",
        )
        job = self.job("detached", path)
        command = (
            "from discovery.execution import Runner; import json, sys;"
            "Runner(sys.argv[1], {'gpu_ids': [0]}).run(json.loads(sys.argv[2]), sys.argv[3])"
        )
        client = subprocess.Popen(
            [sys.executable, "-c", command, str(self.runner.root), json.dumps(job), str(self.source)]
        )
        try:
            self.wait_until((self.runner.root / "jobs" / "detached" / "launched").exists)
            client.kill()
            client.wait()
            result = Runner(self.runner.root, {"gpu_ids": [0]}).run(job, self.source)
            self.assertEqual(result["status"], "succeeded")
            self.assertEqual(result["metrics"], {"valid": True})
        finally:
            if client.poll() is None:
                client.kill()
                client.wait()


if __name__ == "__main__":
    unittest.main()
