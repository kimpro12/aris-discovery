import json
from pathlib import Path

import pytest

from discovery import engineering


def bundle(label, *, benchmark=False, main_uses_gpu=True):
    return {
        "files": {"experiment.py": f"# {label}\nprint('example')\n",
                  "checks.py": "import experiment\n", "bench.py": "import experiment\n"},
        "script": "experiment.py",
        "args": [],
        "use_gpu": main_uses_gpu,
        "tests": [
            {"script": "checks.py", "args": ["--check"], "kind": "correctness", "use_gpu": False},
            {"script": "checks.py", "args": ["--sanity"], "kind": "sanity", "use_gpu": False},
        ],
        "benchmark": {"script": "bench.py", "args": ["--benchmark"], "use_gpu": False} if benchmark else None,
        "equivalence_metrics": ["score"] if benchmark else [],
    }


def finding():
    return {
        "finding_id": "prediction-offset",
        "severity": "HIGH",
        "file": "experiment.py",
        "line_range": [1, 1],
        "description": "Broken control",
        "evidence": "The first line labels the unrepaired implementation",
        "scientific_impact": "Invalid paired comparison",
        "recommended_fix": "Correct the offset",
    }


class StubProvider:
    def __init__(self, *, broken=False, fixable=True, benchmark=False):
        self.broken = broken
        self.fixable = fixable
        self.benchmark = benchmark
        self.calls = []

    def ask(self, role, task, payload, *, fresh=False):
        self.calls.append((role, task, payload, fresh))
        if task == "audit":
            assert fresh is True
            assert "details" not in payload
            is_broken = "# broken" in payload["bundle"]["files"]["experiment.py"]
            return {"findings": [finding()] if is_broken else []}
        if task == "optimize":
            return bundle("faster", benchmark=True)
        label = "broken" if self.broken and (task == "implement" or not self.fixable) else "verified"
        return bundle(label, benchmark=self.benchmark)


class StubRunner:
    def __init__(self, candidate_speed=160, candidate_score=0.42):
        self.candidate_speed = candidate_speed
        self.candidate_score = candidate_score
        self.calls = []

    def run(self, job, source):
        self.calls.append((job, source))
        if job["args"] != ["--benchmark"]:
            return {"status": "succeeded", "metrics": {"passed": True}, "elapsed_seconds": 0.001}
        optimized = source.parent.name == "optimization"
        return {
            "status": "succeeded",
            "metrics": {
                "peak_vram_mb": 0,
                "throughput": self.candidate_speed if optimized else 100,
                "score": [0.1, self.candidate_score if optimized else 0.42],
            },
            "elapsed_seconds": 0.01,
        }


@pytest.fixture
def experiment(monkeypatch):
    monkeypatch.setattr(engineering, "detect_hardware", lambda: {"gpus": [], "cpu_cores": 2})
    job = {
        "id": "pilot-101",
        "hypothesis_id": "H101",
        "phase": "pilot",
        "round": 0,
        "timeout_seconds": 60,
        "gpu_ids": [],
        "spec": {"scientific_question": "Does a controlled shift affect the paired score?"},
    }
    config = {
        "code_audit": {"auditor_count": 2, "max_audit_cycles": 3},
        "performance": {"enabled": True, "check_timeout_seconds": 15},
    }
    return job, config


def test_repair_resumes_with_independent_full_source_audits(tmp_path, experiment):
    job, config = experiment
    provider = StubProvider(broken=True)
    runner = StubRunner()
    source = engineering.prepare(tmp_path, job, provider, runner, config)
    assert source.parent.name == "reference-02"
    repair = next(call for call in provider.calls if call[1] == "repair")
    assert repair[2]["details"]["blocking_findings"][0]["severity"] == "HIGH"
    audits = [call for call in provider.calls if call[1] == "audit"]
    assert [audit[2]["version"] for audit in audits].count("reference-01") == 2
    assert len(audits) == 6
    assert all(code.parent.name == "reference-02" for _, code in runner.calls)
    assert len(runner.calls) == 2
    assert all(called["timeout_seconds"] == 15 and called["phase"] == "pilot" for called, _ in runner.calls)
    assert job["script"] == "experiment.py"
    assert engineering.prepare(tmp_path, job, provider, runner, config) == source
    assert len(runner.calls) == 2


def test_persistent_high_never_launches_work(tmp_path, experiment):
    job, config = experiment
    provider = StubProvider(broken=True, fixable=False)
    runner = StubRunner()
    with pytest.raises(engineering.EngineeringBlocked, match="Audit cycle limit"):
        engineering.prepare(tmp_path, job, provider, runner, config)
    assert len([call for call in provider.calls if call[1] == "audit"]) == 6
    assert runner.calls == []
    folder = tmp_path / "engineering" / job["id"]
    assert (folder / "blocked.json").exists()
    assert not (folder / "gate.json").exists()


@pytest.mark.parametrize(
    "speed,score,selected,outcome",
    [
        (160, 0.42, "optimization", "ACCEPTED"),
        (160, 0.415, "reference-01", "REJECTED"),
        (102, 0.42, "reference-01", "REJECTED"),
    ],
)
def test_optimization_requires_measured_gain_and_equivalence(tmp_path, experiment, speed, score, selected, outcome):
    job, config = experiment
    provider = StubProvider(benchmark=True)
    runner = StubRunner(candidate_speed=speed, candidate_score=score)
    source = engineering.prepare(tmp_path, job, provider, runner, config)
    assert source.parent.name == selected
    folder = tmp_path / "engineering" / job["id"]
    verdict = json.loads((folder / "benchmarks" / "decision.json").read_text())
    assert verdict["outcome"] == outcome
    assert verdict["speedup"] == pytest.approx(speed / 100)
    assert len([call for call in runner.calls if call[0]["args"] == ["--benchmark"]]) == 2
    if selected == "optimization":
        assert any(call[2].get("stage") == "release" and call[2]["version"] == selected for call in provider.calls)


def test_edit_invalidates_existing_gate(tmp_path, experiment):
    job, config = experiment
    provider = StubProvider()
    runner = StubRunner()
    source = engineering.prepare(tmp_path, job, provider, runner, config)
    (source / "experiment.py").write_text("# manual edit")
    with pytest.raises(engineering.EngineeringBlocked, match="edited after staging"):
        engineering.prepare(tmp_path, job, provider, runner, config)


def test_generated_path_traversal_is_rejected(tmp_path, experiment):
    job, config = experiment

    class UnsafeProvider(StubProvider):
        def ask(self, role, task, payload, *, fresh=False):
            value = super().ask(role, task, payload, fresh=fresh)
            value["files"]["../../outside.py"] = "not executable"
            return value

    runner = StubRunner()
    with pytest.raises(engineering.EngineeringBlocked, match="Invalid bundle path"):
        engineering.prepare(tmp_path, job, UnsafeProvider(), runner, config)
    assert runner.calls == []
    assert list(tmp_path.rglob("outside.py")) == []


def test_failed_sanity_forces_repair(tmp_path, experiment):
    job, config = experiment

    class FailFirstSanity(StubRunner):
        def run(self, job, source):
            result = super().run(job, source)
            if job["args"] == ["--sanity"] and source.parent.name == "reference-01":
                result["metrics"]["passed"] = False
            return result

    provider = StubProvider()
    source = engineering.prepare(tmp_path, job, provider, FailFirstSanity(), config)
    assert source.parent.name == "reference-02"
    repair = next(call for call in provider.calls if call[1] == "repair")
    assert repair[2]["details"]["failed_checks"][0]["recipe"]["kind"] == "sanity"


def test_benchmark_cannot_relabel_units_or_workload(tmp_path, experiment):
    job, config = experiment

    class MismatchedBenchmark(StubRunner):
        def run(self, job, source):
            result = super().run(job, source)
            if job["args"] == ["--benchmark"]:
                result["metrics"]["conditions"] = {"examples": 300 if source.parent.name == "optimization" else 100}
                result["metrics"]["throughput_unit"] = "examples/s"
            return result

    runner = MismatchedBenchmark()
    source = engineering.prepare(tmp_path, job, StubProvider(benchmark=True), runner, config)
    assert source.parent.name == "reference-01"
    verdict = json.loads((source.parent.parent / "benchmarks" / "decision.json").read_text())
    assert verdict["outcome"] == "REJECTED"
    assert "workload or units" in verdict["reason"]


def test_unaffordable_benchmark_leaves_reference_available(tmp_path, experiment):
    job, config = experiment

    class UnaffordableBenchmark(StubRunner):
        def run(self, job, source):
            if job["args"] == ["--benchmark"]:
                raise engineering.BudgetExceeded("benchmark would exceed pilot budget")
            return super().run(job, source)

    source = engineering.prepare(tmp_path, job, StubProvider(benchmark=True), UnaffordableBenchmark(), config)
    assert source.parent.name == "reference-01"
    verdict = json.loads((source.parent.parent / "benchmarks" / "decision.json").read_text())
    assert verdict["outcome"] == "SKIPPED"
    assert "would exceed pilot budget" in verdict["reason"]


def test_missing_gpu_fails_before_provider_calls(tmp_path, experiment):
    job, config = experiment
    job["gpu_ids"] = [0]
    provider = StubProvider()
    runner = StubRunner()
    with pytest.raises(engineering.EngineeringBlocked, match="absent from the local"):
        engineering.prepare(tmp_path, job, provider, runner, config)
    assert provider.calls == runner.calls == []


def test_skip_redundant_release_audit_and_pilot_auditor_count(tmp_path, experiment):
    job, config = experiment
    config["code_audit"].update(auditor_count=4, pilot_auditor_count=2, skip_redundant_release_audit=True)
    provider = StubProvider()
    runner = StubRunner()
    source = engineering.prepare(tmp_path, job, provider, runner, config)
    assert source.parent.name == "reference-01"
    audits = [call for call in provider.calls if call[1] == "audit"]
    assert len(audits) == 2
    assert all(call[2]["stage"] == "preflight" for call in audits)


def test_optimize_pilots_disabled_and_min_gpu_hours_threshold(tmp_path, experiment):
    job, config = experiment
    config["performance"]["optimize_pilots"] = False
    provider = StubProvider(benchmark=True)
    runner = StubRunner()
    source = engineering.prepare(tmp_path, job, provider, runner, config)
    assert source.parent.name == "reference-01"
    assert not any(call[1] == "optimize" for call in provider.calls)
    verdict = json.loads((tmp_path / "engineering" / job["id"] / "benchmarks" / "decision.json").read_text())
    assert verdict["outcome"] == "SKIPPED"
    assert "Pilot optimization disabled" in verdict["reason"]

    # Non-pilot below min_estimated_gpu_hours_for_optimization also skips optimize cleanly.
    job2 = dict(job, id="research-001-001", phase="research", spec={"estimated_gpu_hours": 0.1})
    config2 = {
        "code_audit": {"auditor_count": 2, "max_audit_cycles": 3, "skip_redundant_release_audit": True},
        "performance": {"enabled": True, "min_estimated_gpu_hours_for_optimization": 0.25, "check_timeout_seconds": 15},
    }
    provider2 = StubProvider(benchmark=True)
    source2 = engineering.prepare(tmp_path, job2, provider2, StubRunner(), config2)
    assert source2.parent.name == "reference-01"
    assert not any(call[1] == "optimize" for call in provider2.calls)


def test_hf_gated_precheck_blocks_before_coding(tmp_path, experiment, monkeypatch):
    job, config = experiment
    job["spec"]["models"] = ["meta-llama/Llama-3.1-8B-Instruct"]
    config["performance"]["precheck_hf_access"] = True
    monkeypatch.setattr(
        engineering,
        "check_hf_model_access",
        lambda models: ("meta-llama/Llama-3.1-8B-Instruct", "gated HuggingFace model requires HF_TOKEN"),
    )
    provider = StubProvider()
    runner = StubRunner()
    with pytest.raises(engineering.EngineeringBlocked, match="meta-llama/Llama-3.1-8B-Instruct"):
        engineering.prepare(tmp_path, job, provider, runner, config)
    assert provider.calls == runner.calls == []
    assert (tmp_path / "engineering" / job["id"] / "blocked.json").exists()


def test_extract_hf_repo_ids_filters_non_hf_names():
    ids = engineering._extract_hf_repo_ids([
        "Qwen/Qwen2.5-7B-Instruct (bf16)",
        "sklearn/LogisticRegression",
        "meta-llama/Llama-3.1-8B-Instruct",
        "plain_mlp_baseline",
    ])
    assert ids == ["Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"]


def test_checks_before_audit_skips_auditing_failing_reference(tmp_path, experiment):
    job, config = experiment
    config["code_audit"].update(checks_before_audit=True, skip_redundant_release_audit=True)

    class FailFirstSanity(StubRunner):
        def run(self, job, source):
            result = super().run(job, source)
            if job["args"] == ["--sanity"] and source.parent.name == "reference-01":
                result["metrics"]["passed"] = False
            return result

    provider = StubProvider()
    source = engineering.prepare(tmp_path, job, provider, FailFirstSanity(), config)
    assert source.parent.name == "reference-02"
    audits = [call for call in provider.calls if call[1] == "audit"]
    # Zero audits spent on failing reference-01; 2 fresh audits on passing reference-02.
    assert [call[2]["version"] for call in audits] == ["reference-02", "reference-02"]


def test_checks_before_audit_skips_auditing_slow_optimization_but_audits_fast_one(tmp_path, experiment):
    job, config = experiment
    config["code_audit"].update(checks_before_audit=True, skip_redundant_release_audit=True)

    # Slow optimization (<1.05x) should be rejected before spending any audit call on it.
    provider_slow = StubProvider(benchmark=True)
    source_slow = engineering.prepare(tmp_path / "slow", job, provider_slow, StubRunner(candidate_speed=101), config)
    assert source_slow.parent.name == "reference-01"
    opt_audits_slow = [c for c in provider_slow.calls if c[1] == "audit" and c[2]["version"] == "optimization"]
    assert opt_audits_slow == []

    # Fast equivalent optimization MUST still be audited before acceptance.
    provider_fast = StubProvider(benchmark=True)
    source_fast = engineering.prepare(tmp_path / "fast", job, provider_fast, StubRunner(candidate_speed=160), config)
    assert source_fast.parent.name == "optimization"
    opt_audits_fast = [c for c in provider_fast.calls if c[1] == "audit" and c[2]["version"] == "optimization"]
    assert len(opt_audits_fast) == 2


def test_max_high_blocking_cycles_stops_high_pingpong_but_still_blocks_critical(tmp_path, experiment):
    job, config = experiment
    config["code_audit"].update(
        checks_before_audit=True,
        skip_redundant_release_audit=True,
        max_high_blocking_cycles=2,
        max_audit_cycles=4,
    )
    # Persistent HIGH stops blocking on cycle 3 once checks pass.
    source = engineering.prepare(tmp_path / "high", job, StubProvider(broken=True, fixable=False), StubRunner(), config)
    assert source.parent.name == "reference-03"

    # Persistent CRITICAL must STILL block every cycle and never pass.
    class CriticalProvider(StubProvider):
        def ask(self, role, task, payload, *, fresh=False):
            if task == "audit":
                f = finding()
                f["severity"] = "CRITICAL"
                return {"findings": [f]}
            return super().ask(role, task, payload, fresh=fresh)

    with pytest.raises(engineering.EngineeringBlocked, match="Audit cycle limit"):
        engineering.prepare(tmp_path / "crit", job, CriticalProvider(), StubRunner(), config)


def test_reference_benchmark_crash_triggers_repair_before_launch(tmp_path, experiment):
    job, config = experiment
    config["code_audit"].update(skip_redundant_release_audit=True)
    provider = StubProvider(benchmark=True)

    class CrashingThenFixedRunner(StubRunner):
        def run(self, run_job, source):
            if run_job["args"] == ["--benchmark"] and "benchfix" not in run_job["id"] and "optimization" not in run_job["id"]:
                return {"status": "failed", "elapsed_seconds": 0.1, "metrics": None, "message": "RuntimeError: fixture failed"}
            return super().run(run_job, source)

    source = engineering.prepare(tmp_path, job, provider, CrashingThenFixedRunner(candidate_speed=160), config)
    repair_calls = [c for c in provider.calls if c[1] == "repair"]
    assert len(repair_calls) == 1
    assert repair_calls[0][2]["details"]["failed_checks"][0]["result"]["message"] == "RuntimeError: fixture failed"
    # Repaired reference passed benchmark and allowed optimization to run cleanly.
    assert source.parent.name == "optimization"


def test_execution_contract_wording_change_does_not_break_resume(tmp_path, experiment):
    job, config = experiment
    provider = StubProvider()
    prep1 = engineering._Preparation(tmp_path, job, provider, StubRunner(), config, lambda: None)
    r1 = prep1._call("executor", "stage-1", "implement", {"job": job, "execution_contract": {"v": 1}})
    r2 = prep1._call("executor", "stage-1", "implement", {"job": job, "execution_contract": {"v": 2}})
    assert r1 == r2
    assert len(provider.calls) == 1


def test_evidence_logs_includes_saved_checkpoint_files(tmp_path):
    from discovery.campaign import Campaign

    job_dir = tmp_path / "job-1"
    ckpt = job_dir / "checkpoint"
    ckpt.mkdir(parents=True)
    (ckpt / "block_qwen_sst2.json").write_text("{}", encoding="utf-8")
    (ckpt / ".hidden").write_text("x", encoding="utf-8")
    logs = Campaign._evidence_logs([{"id": "research-006-002", "status": "timeout", "job_dir": str(job_dir)}])
    assert logs["research-006-002"]["checkpoint_files"] == ["block_qwen_sst2.json"]
