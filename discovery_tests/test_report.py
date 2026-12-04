import csv
import json
from pathlib import Path

import tempfile
import unittest

from discovery.report import report
from discovery.state import digest


class ReportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp_path = Path(temporary.name)

    def test_report_preserves_evidence_and_refuses_unsupported_claims(self):
        tmp_path = self.tmp_path
        root = tmp_path / ".research"
        output = tmp_path / "report"
        config = tmp_path / "research_config.yaml"
        config.write_text("project: test\n")
        config_dir = root / "execution/jobs/pilot-a"
        config_dir.mkdir(parents=True)
        result_file = config_dir / "result.json"
        result_file.write_text('{"accuracy": 0.75}\n')
        (config_dir / "output.log").write_text("measured a fixed set of examples\n")
        (config_dir / "spec.json").write_text('{"seed": 123}\n')
        (config_dir / "checkpoint").mkdir()
        (config_dir / "checkpoint/malformed.json").write_text("not report evidence")
        outside = tmp_path / "outside.json"
        outside.write_text("unrelated")
        (config_dir / "outside.json").symlink_to(outside)

        state = {
            "project": "test",
            "phase": "complete",
            "mock": True,
            "stop_reason": "targeted experiment exhausted the informative options",
            "knowledge": {"graph": {"findings": [{"statement": "earlier work"}]}},
            "hypotheses": [{"id": "h1", "question": "Does the intervention matter?"}],
            "pilot_results": [
                {"decision": "PROMOTE", "hypothesis_id": "h1", "result": {
                    "id": "pilot-a", "status": "succeeded", "metrics": {"accuracy": 0.75},
                    "job_dir": str(config_dir),
                }},
            ],
            "rounds": [{
                "decision": {"decision": "COMPLETE", "decision_rationale": "Recorded rationale"},
                "results": [{"id": "follow-up", "status": "failed", "metrics": {"accuracy": 0.99},
                             "job_dir": str(tmp_path)}],
            }],
            "claims": [
                {"statement": "Observed 75%", "status": "EXPLORATORY", "evidence_ids": ["pilot-a"]},
                {"statement": "Unverified generalization", "status": "CONFIRMED_WITHIN_SCOPE",
                 "evidence_ids": ["pilot-a", "follow-up"]},
                {"statement": "Unsupported mechanism", "status": "PROVISIONALLY_SUPPORTED"},
            ],
        }
        assert report(root, output, state, config, {"billed_gpu_hours": 0}) == output
        assert (output / "03_pilot/raw_results/pilot-a/artifacts/result.json").read_bytes() == result_file.read_bytes()
        assert not (output / "03_pilot/raw_results/pilot-a/artifacts/outside.json").exists()
        assert not (output / "03_pilot/raw_results/pilot-a/artifacts/checkpoint").exists()
        assert not (output / "05_final_results/raw_results/follow-up/artifacts").exists()
        assert (output / "logs/pilot-a/output.log").is_file()
        assert (output / "08_reproducibility/experiment_configs/pilot-a/spec.json").is_file()
        assert "earlier work" in (output / "01_knowledge/ESTABLISHED_FINDINGS.md").read_text()
        assert "Recorded rationale" in (output / "RESEARCH_JOURNEY.md").read_text()
        assert "mock demonstration" in (output / "00_project/EXECUTIVE_SUMMARY.md").read_text()
        with (output / "05_final_results/tables/metrics.csv").open() as stream:
            assert list(csv.DictReader(stream))[0] == {
                "job_id": "pilot-a", "job_status": "succeeded", "rigor": "",
                "metric": "accuracy", "value": "0.75",
            }
        evidence = json.loads((output / "06_scientific_findings/claim_evidence_map.json").read_text())
        assert [claim["status"] for claim in evidence] == ["EXPLORATORY", "INCONCLUSIVE", "NOT_TESTED"]
        assert evidence[1]["unresolved_evidence"] == ["follow-up"]
        link = evidence[0]["evidence"]["pilot-a"]
        assert (output / "06_scientific_findings" / link).is_file()


    def test_report_republishes_without_stale_results(self):
        tmp_path = self.tmp_path
        root = tmp_path / "state"
        output = tmp_path / "report"
        config = tmp_path / "research_config.yaml"
        config.write_text("project: test\n")
        first = {"rounds": [{"results": [{"id": "old", "status": "succeeded", "metrics": {}}]}]}
        report(root, output, first, config, {})
        assert (output / "05_final_results/raw_results/old/job.json").is_file()

        report(root, output, {}, config, {})
        assert not (output / "05_final_results/raw_results/old/job.json").exists()
        assert not (output / "04_research/round_001").exists()


    def test_report_leaves_unrelated_output_alone(self):
        tmp_path = self.tmp_path
        root = tmp_path / "state"
        output = tmp_path / "output"
        output.mkdir()
        user_file = output / "notes.md"
        user_file.write_text("look here")
        with self.assertRaisesRegex(ValueError, "unrelated data"):
            report(root, output, {}, tmp_path / "nonexistent.yaml", {})
        assert user_file.read_text() == "look here"


    def test_bad_snapshot_does_not_displace_a_valid_package(self):
        tmp_path = self.tmp_path
        root = tmp_path / "state"
        output = tmp_path / "report"
        config = tmp_path / "research_config.yaml"
        config.write_text("project: test\n")
        report(root, output, {"phase": "paused"}, config, {})
        with self.assertRaises(ValueError):
            report(root, output, {"phase": "complete", "unexpected": float("nan")}, config, {})
        assert json.loads((output / "00_project/RUN_MANIFEST.json").read_text())["phase"] == "paused"
    def test_report_archives_gate_bound_code_and_benchmarks(self):
        root = self.tmp_path / "state"
        output = self.tmp_path / "report"
        config = self.tmp_path / "research_config.yaml"
        config.write_text("project: test\n")
        job = root / "engineering/research-1"
        source = job / "reference-01/source"
        source.mkdir(parents=True)
        code = "print('original')\n"
        manifest = {"files": {"main.py": code}}
        (source / "main.py").write_text("print('edited after run')\n")
        (source.parent / "bundle.json").write_text(json.dumps(manifest))
        (job / "hardware.json").write_text('{"gpus": []}')
        gate = {
            "source_dir": "reference-01/source", "source_hash": digest(manifest),
            "checks": "PASS", "unresolved_high": 0, "unresolved_critical": 0,
        }
        (job / "gate.json").write_text(json.dumps(gate))
        (job / "benchmarks").mkdir()
        (job / "benchmarks/decision.json").write_text(json.dumps({
            "outcome": "ACCEPTED", "speedup": 1.23,
        }))

        report(root, output, {}, config, {})
        archived = output / "code/research-1/main.py"
        assert archived.read_text() == code
        assert (output / "08_reproducibility/environment/research-1.json").is_file()
        assert "1.23×" in (output / "07_engineering/OPTIMIZATION_SUMMARY.md").read_text()

        (source.parent / "bundle.json").write_text('{}')
        report(root, output, {}, config, {})
        assert not archived.exists()
        assert (output / "07_engineering/code_audits/research-1/archive_error.json").is_file()
