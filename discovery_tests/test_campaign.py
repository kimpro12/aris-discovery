"""Regressions crossing campaign decisions, persisted state and execution."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


from discovery.campaign import Campaign, CampaignPaused
from discovery.config import load
from discovery.knowledge import notes_snapshot, source_entries, synthesize
from discovery.providers import Provider
from discovery.science import pilot_decision, shortlist, validate_experiment, validate_supervision
from discovery.state import read


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/cpu/research_config.yaml"


class CampaignTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.config = load(EXAMPLE)
        self.provider = Provider(self.config, self.root)
        self.hypotheses = self.provider.ask("researcher", "hypotheses", {"count": 2})["hypotheses"]

    def test_full_demo_pauses_resumes_and_preserves_results(self):
        self.config["research_loop"]["human_checkpoint"] = "after_each_round"
        campaign = Campaign(self.config, EXAMPLE, self.root)
        with self.assertRaisesRegex(CampaignPaused, "Round 1 awaits"):
            campaign.run()
        state = campaign.state()
        self.assertEqual([row["decision"] for row in state["pilot_results"]], ["PROMOTE", "KILL", "KILL"])
        self.assertEqual(state["rounds"][0]["results"][0]["spec"]["num_seeds"], 1)
        before = campaign.runner.status()["jobs"]
        campaign.controls(approved_round=1)
        completed = Campaign(self.config, EXAMPLE, self.root).run()
        self.assertEqual(completed["phase"], "complete")
        self.assertEqual(completed["claims"][0]["status"], "CONFIRMED_WITHIN_SCOPE")
        self.assertEqual(campaign.runner.status()["jobs"], before)
        self.assertEqual(campaign.runner.status()["spent_gpu_hours"], 0)

    def test_manual_supervisor_context_is_stable_across_resume(self):
        campaign = Campaign(self.config, EXAMPLE, self.root)
        with patch.object(campaign.provider, "ask", return_value={}) as ask:
            campaign._ask("scientific_supervisor", "screen", {"free_vram": 9}, stable_key="test")
            campaign._ask("scientific_supervisor", "screen", {"free_vram": 8}, stable_key="test")
        self.assertEqual([call.args[-1] for call in ask.call_args_list], [{"free_vram": 9}] * 2)
        self.assertEqual(read(self.root / "decisions/test.context.json")["free_vram"], 9)

    def test_notes_keep_citations_and_reject_unknown_sources(self):
        note_dir = self.root / "notes"
        note_dir.mkdir()
        (note_dir / "source.md").write_text("# Paper\nA result with supporting evidence.", encoding="utf-8")
        notes = notes_snapshot(note_dir, self.root)
        knowledge = synthesize(notes, self.config["input"], self.provider, self.root, lambda: None)
        self.assertEqual(knowledge["graph"]["findings"][0]["sources"], [notes[0]["id"]])
        self.assertIn("supporting evidence", (self.root / notes[0]["snapshot"]).read_text())
        with self.assertRaisesRegex(ValueError, "provenance"):
            source_entries({"findings": [{"text": "Invented", "sources": ["unknown"]}]}, [notes[0]["id"]])

    def test_adaptive_seed_and_optional_compute_policy(self):
        spec = copy.deepcopy(self.hypotheses[0]["pilot"])
        self.assertEqual(validate_experiment(spec, {"h01"})["num_seeds"], 1)
        spec["num_seeds"] = 3
        with self.assertRaisesRegex(ValueError, "nondeterminism"):
            validate_experiment(spec, {"h01"})
        spec["minimum_viable_configuration"]["deterministic"] = False
        spec["seed_count_justification"] = "The estimated difference is below observed seed variance."
        spec["estimated_gpu_hours"] = 0.5
        optional = dict(spec, priority="P3", estimated_gpu_hours=3)
        too_expensive = dict(spec, estimated_gpu_hours=2)
        answer = {"recommended_experiments": [optional, spec, too_expensive], "optional_experiments_backlog": []}
        selected, backlog = shortlist(answer, self.config["scientific_policy"], 1)
        self.assertEqual([job["num_seeds"] for job in selected], [3])
        self.assertEqual(len(backlog), 2)
        self.assertEqual(pilot_decision(self.hypotheses[0], {"status": "failed"}), "RETRY")

    def test_claim_requires_measured_confirmation(self):
        raw = [{"id": "pilot", "hypothesis_id": "h01", "status": "succeeded",
                "metrics": {"effect": 0.3}, "rigor": "exploration"}]
        answer = self.provider.ask("scientific_supervisor", "supervise", {"evidence": raw})
        answer["claims"][0]["status"] = "CONFIRMED_WITHIN_SCOPE"
        with self.assertRaisesRegex(ValueError, "confirmation experiment"):
            validate_supervision(answer, self.hypotheses, raw)

    def test_branches_have_a_durable_cap(self):
        campaign = Campaign(self.config, EXAMPLE, self.root)
        state = campaign.state()
        settings = dict(self.config["research_loop"], max_active_branches=1)
        items = [row["pilot"] for row in self.hypotheses]
        first = campaign._branch(state, {"decision": "BRANCH", "decision_rationale": "Test both"}, items, 1, settings)
        self.assertEqual([item["hypothesis_id"] for item in first], ["h01"])
        second = campaign._branch(state, {"decision": "PIVOT", "decision_rationale": "Evidence changes direction"},
                                  items[1:], 2, settings)
        self.assertEqual([item["hypothesis_id"] for item in second], ["h02"])
        self.assertEqual([branch["status"] for branch in state["branches"]], ["pivoted", "active"])

    def test_operational_speed_knobs_do_not_invalidate_pinned_fingerprint(self):
        campaign1 = Campaign(copy.deepcopy(self.config), EXAMPLE, self.root)
        state = campaign1.state()
        campaign1._pinned(state)
        fp1 = state["config_fingerprint"]

        cfg2 = copy.deepcopy(self.config)
        cfg2["code_audit"]["skip_redundant_release_audit"] = False
        cfg2["code_audit"]["checks_before_audit"] = False
        cfg2["code_audit"]["auditor_count"] = 2
        cfg2["code_audit"]["pilot_auditor_count"] = 3
        cfg2["performance"]["optimize_pilots"] = True
        cfg2["performance"]["min_estimated_gpu_hours_for_optimization"] = 0.0
        cfg2["performance"]["precheck_hf_access"] = False
        cfg2["execution"]["parallel_prepare_workers"] = 1
        cfg2["models"]["scientific_supervisor"]["effort"] = "xhigh"
        cfg2["models"]["executor"]["model"] = "gemini-4-neon-medium"
        cfg1_live = copy.deepcopy(self.config)
        cfg1_live["models"]["executor"]["model"] = "gemini-4-neon-high"
        s_live = campaign1.state()
        Campaign(cfg1_live, EXAMPLE, self.root)._pinned(s_live)
        cfg2_live = copy.deepcopy(cfg1_live)
        cfg2_live["models"]["executor"]["model"] = "gemini-4-neon-medium"
        cfg2_live["code_audit"]["auditor_count"] = 2
        Campaign(cfg2_live, EXAMPLE, self.root)._pinned(s_live)
        cfg2["models"]["executor"]["model"] = self.config["models"]["executor"]["model"]
        campaign2 = Campaign(cfg2, EXAMPLE, self.root)
        campaign2._pinned(state)
        self.assertEqual(state["config_fingerprint"], fp1)

    def test_parallel_pilot_preparation_preserves_order_and_serializes_execution(self):
        import threading
        import time

        campaign = Campaign(copy.deepcopy(self.config), EXAMPLE, self.root)
        state = campaign.state()
        state["hypotheses"] = copy.deepcopy(self.hypotheses)
        state["shortlist"] = [h["id"] for h in state["hypotheses"]]
        active_exec = 0
        max_concurrent_exec = 0
        max_concurrent_prep = 0
        active_prep = 0
        mu = threading.Lock()
        seen_required = {}

        def fake_experiment(exp, number, phase, index, *, required_metrics=None):
            nonlocal active_prep, max_concurrent_prep, active_exec, max_concurrent_exec
            with mu:
                active_prep += 1
                max_concurrent_prep = max(max_concurrent_prep, active_prep)
                seen_required[exp["hypothesis_id"]] = required_metrics
            time.sleep(0.06 if index == 1 else 0.01)
            with mu:
                active_prep -= 1
            with campaign._exec_lock:
                with mu:
                    active_exec += 1
                    max_concurrent_exec = max(max_concurrent_exec, active_exec)
                time.sleep(0.03)
                with mu:
                    active_exec -= 1
            return {"id": f"pilot-000-{index:03d}", "hypothesis_id": exp["hypothesis_id"],
                    "status": "succeeded", "metrics": {required_metrics[0]: 1.0}}

        with patch.object(campaign, "_prepare_workers", return_value=2), \
             patch.object(campaign, "_experiment", side_effect=fake_experiment), \
             patch.object(campaign, "_novelty"):
            campaign._pilots(state)

        self.assertEqual([r["hypothesis_id"] for r in state["pilot_results"]], state["shortlist"])
        self.assertEqual(max_concurrent_exec, 1)
        self.assertGreaterEqual(max_concurrent_prep, 2)
        for h in state["hypotheses"]:
            expected = sorted({h["success_criteria"]["metric"], h["kill_criteria"]["metric"]})
            self.assertEqual(seen_required[h["id"]], expected)
