"""Durable stage transitions from paper notes through adaptive experiments."""

import fcntl
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib.resources import files
from pathlib import Path

from .colab_backend import ColabRunner, detect_colab_hardware, route_accelerator
from .engineering import (EngineeringBlocked, UNPINNED_CODE_AUDIT_KEYS,
                          UNPINNED_PERFORMANCE_KEYS, _hf_cache_roots,
                          detect_hardware, normalize_pinned_models, prepare)
from .execution import BudgetExceeded, ExecutionError, Runner
from .hf_storage import HFStorage
from .knowledge import notes_snapshot, retrieve, synthesize
from .monitor import CampaignMonitor, cleanup_disk, diagnose_job_failure, job_log_tail
from .providers import Provider
from .science import (TERMINAL_DECISIONS, pilot_decision, shortlist, validate_experiment,
                      validate_hypotheses, validate_screen, validate_supervision)
from .state import digest, ownership, read, write


class CampaignPaused(RuntimeError):
    """A durable human checkpoint was reached."""


class Campaign:
    def __init__(self, config, config_path, root):
        self.config = config
        self.config_path = Path(config_path).resolve()
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "campaign.json"
        self.control_path = self.root / "control.json"
        self.provider = Provider(config, self.root)
        storage_cfg = config.get("storage", {})
        self.storage = (
            HFStorage(storage_cfg, project_name=config["project"]["name"])
            if storage_cfg.get("enabled")
            else None
        )
        backend = config["execution"].get("backend", "local")
        if backend in {"colab", "hybrid"}:
            self.runner = ColabRunner(
                self.root / "execution",
                config["execution"],
                colab_cfg=config.get("colab", {}),
                storage=self.storage,
            )
        else:
            self.runner = Runner(self.root / "execution", config["execution"])
        self._exec_lock = threading.Lock()
        self._state_lock = threading.Lock()

    def state(self):
        return read(self.state_path, {
            "campaign_version": 1, "project": self.config["project"],
            "phase": "knowledge", "mock": self.config["models"]["researcher"]["provider"] == "mock",
            "knowledge": {}, "hypotheses": [], "screening": [], "pilot_results": [],
            "rounds": [], "branches": [], "claims": [], "backlog": [], "stop_reason": None,
        })

    def save(self, state):
        write(self.state_path, state)

    def controls(self, **updates):
        if not updates:
            return read(self.control_path, {})
        with (self.root / "control.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            current = read(self.control_path, {})
            current.update(updates)
            write(self.control_path, current)
            return current

    def check_control(self):
        control = self.controls()
        if control.get("paused") or control.get("stopped"):
            raise CampaignPaused("Campaign paused" if not control.get("stopped") else "Campaign stopped")

    @staticmethod
    def _pinned_digest(config):
        pinned = {
            key: val
            for key, val in config.items()
            if key not in {"execution", "research_loop", "monitoring", "output", "colab", "storage"}
        }
        if isinstance(pinned.get("code_audit"), dict):
            pinned["code_audit"] = {k: v for k, v in pinned["code_audit"].items() if k not in UNPINNED_CODE_AUDIT_KEYS}
        if isinstance(pinned.get("performance"), dict):
            pinned["performance"] = {k: v for k, v in pinned["performance"].items() if k not in UNPINNED_PERFORMANCE_KEYS}
        if isinstance(pinned.get("models"), dict):
            pinned["models"] = normalize_pinned_models(pinned["models"])
        pinned["gpu_ids"] = config["execution"]["gpu_ids"]
        return digest(pinned)

    def _pinned(self, state):
        # Operational limits, reasoning effort, and checkpoint mode can be adjusted to resume a run.
        config = self.config
        fingerprint = self._pinned_digest(config)
        saved = state.get("config_fingerprint")
        if saved is not None and saved != fingerprint:
            history = state.get("configuration_history") or []
            if not (history and self._pinned_digest(history[-1]) == fingerprint):
                raise ValueError("Campaign inputs or methodology changed. Use a new --state-dir.")
        state["config_fingerprint"] = fingerprint
        state.setdefault("configuration_history", [])
        if not state["configuration_history"] or state["configuration_history"][-1] != config:
            state["configuration_history"].append(config)

    def _ask(self, role, task, payload, *, stable_key=None):
        self.check_control()
        if stable_key is None:
            return self.provider.ask(role, task, payload)
        folder = self.root / "decisions"
        request_path = folder / f"{stable_key}.context.json"
        snapshot = read(request_path)
        if snapshot is None:
            snapshot = payload
            write(request_path, snapshot)
        return self.provider.ask(role, task, snapshot)

    def _knowledge(self, state):
        settings = self.config["input"]
        registry = state.get("input_registry")
        if registry:
            notes = []
            for row in registry:
                snapshot = self.root / row["snapshot"]
                raw = snapshot.read_bytes()
                if digest(raw) != row["sha256"]:
                    raise ValueError("An input snapshot was modified")
                notes.append(dict(row, text=raw.decode("utf-8")))
        else:
            notes = notes_snapshot(self.config_path.parent / settings["paper_notes_dir"], self.root)
            state["input_registry"] = [{key: value for key, value in note.items() if key != "text"} for note in notes]
            self.save(state)
        state["knowledge"] = synthesize(notes, settings, self.provider, self.root, self.check_control)
        state["phase"] = "hypotheses"
        self.save(state)

    def _hypotheses(self, state):
        settings = self.config["hypotheses"]
        graph = state["knowledge"]["graph"]
        if not state["hypotheses"]:
            base_payload = {
                "count": settings["initial_candidates"], "knowledge": graph,
                "policy": "Generate diverse falsifiable questions about scientific phenomena. Supply "
                          "a full pilot experiment spec for each. Start with one representative seed "
                          "where suitable. Set numeric success/kill criteria as {metric,operator,threshold}. "
                          "If num_seeds > 1 (e.g. varying demo/bag sampling seeds), set deterministic to false "
                          "in minimum_viable_configuration; only set deterministic: true when num_seeds == 1.",
            }
            max_attempts = 1 if state.get("mock") else 3
            last_exc = None
            hypotheses = None
            for attempt in range(max_attempts):
                req_payload = dict(base_payload)
                if last_exc is not None:
                    req_payload["previous_validation_error"] = (
                        f"Your previous response failed schema validation: {last_exc}. "
                        "Fix this across every hypothesis/pilot and return valid JSON."
                    )
                try:
                    answer = self._ask("researcher", "hypotheses", req_payload)
                    parsed = validate_hypotheses(answer, settings["initial_candidates"])
                    for hypothesis in parsed:
                        pilot = dict(hypothesis["pilot"])
                        pilot.setdefault("hypothesis_id", hypothesis["id"])
                        hypothesis["pilot"] = validate_experiment(pilot, {hypothesis["id"]})
                    hypotheses = parsed
                    break
                except ValueError as exc:
                    last_exc = exc
                    if attempt + 1 >= max_attempts:
                        raise
            state["hypotheses"] = hypotheses
            self.save(state)
        hypotheses = state["hypotheses"]
        if "shortlist" not in state:
            answer = self._ask("scientific_supervisor", "screen", {
                "hypotheses": hypotheses, "pilot_count": settings["pilot_candidates"],
                "knowledge": graph, "policy": self._protocol(),
                "retrieval": {h["id"]: retrieve(state["knowledge"], h["question"], 3) for h in hypotheses},
                "resources": self.runner.status(),
            }, stable_key="screen")
            screen = validate_screen(answer, hypotheses, settings["pilot_candidates"])
            state["shortlist"] = screen["selected"]
            state["screening"] = [dict(item, status="REJECTED") for item in screen["rejected"]]
            state["screening"].extend({"id": key, "status": "SELECTED"} for key in screen["selected"])
            state["initial_novelty"] = screen["novelty"]
            self.save(state)
        if settings["progressive_novelty_verification"] and state["shortlist"]:
            self._novelty(state, state["shortlist"], "shortlist")
        state["phase"] = "pilot"
        self.save(state)

    def _novelty(self, state, ids, stage):
        if stage in state.get("novelty", {}):
            return
        items = [h for h in state["hypotheses"] if h["id"] in ids]
        settings = self.config["hypotheses"]
        searches = []
        if settings["external_arxiv_search"] and not state["mock"]:
            cache = self.root / f"arxiv-{stage}.json"
            searches = read(cache)
            if searches is None:
                searches = [self._arxiv(item) for item in items[:settings["max_arxiv_queries"]]]
                write(cache, searches)
        answer = self._ask("researcher", "novelty", {
            "stage": stage, "hypotheses": items, "queries": searches,
            "prior_novelty": state.get("novelty", {}),
            "paper_registry": state["knowledge"]["registry"],
            "retrieval": {h["id"]: retrieve(state["knowledge"], h["question"]) for h in items},
            "policy": "Use provisional judgments. Query receipts are abstract-level evidence. "
                      "State source coverage and unknowns. Assessments must be returned as "
                      "{hypothesis_id, verdict, reason, queries, sources}.",
        })
        assessments = answer.get("assessments")
        if not isinstance(assessments, list) or len(assessments) != len(ids) or {
            a["hypothesis_id"] for a in assessments
        } != set(ids):
            raise ValueError("Novelty assessment must cover every selected hypothesis once")
        state.setdefault("novelty", {})[stage] = {"assessments": assessments, "queries": searches}
        for row in state["screening"]:
            for item in assessments:
                if row["id"] == item["hypothesis_id"]:
                    row.setdefault("novelty", {})[stage] = item
        self.save(state)

    def _arxiv(self, item):
        self.check_control()
        helper = Path(__file__).resolve().parent.parent / "tools/arxiv_fetch.py"
        words = item["question"].split()
        included = [word.strip(".,:()?\"'") for word in words if len(word) > 4]
        terms = [word for word in included if word.replace("-", "").isalnum()][:8]
        query = " AND ".join(f"all:{word}" for word in terms) or "cs.LG"
        receipt = {"id": item["id"], "query": query, "source": "arXiv",
                   "date": datetime.now(timezone.utc).date().isoformat(), "access": "abstract"}
        try:
            result = subprocess.run([sys.executable, str(helper), "search", query, "--max", "5"],
                                    capture_output=True, text=True, timeout=35, check=True)
            receipt.update(status="retrieved", records=json.loads(result.stdout))
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            receipt.update(status="unavailable", error=str(error))
        return receipt

    @staticmethod
    def _protocol():
        return files("discovery").joinpath("SCIENTIFIC_SUPERVISOR_PROTOCOL.md").read_text()

    def _prepare_workers(self, state):
        if state.get("mock") or any(
            spec.get("provider") in {"mock", "manual"} for spec in self.config["models"].values()
        ):
            return 1
        return max(1, int(self.config["execution"].get("parallel_prepare_workers", 1)))

    def _experiment(self, experiment, number, phase, index, *, required_metrics=None):
        self.check_control()
        limits = self.config["execution"]
        spec = experiment["minimum_viable_configuration"]
        timeout = spec.get("timeout_seconds", limits["default_timeout_seconds"])
        gpus = limits["gpu_ids"] if spec.get("use_gpu", bool(limits["gpu_ids"])) else []
        job = {
            "id": f"{phase}-{number:03d}-{index:03d}",
            "hypothesis_id": experiment["hypothesis_id"], "round": number, "phase": phase,
            "timeout_seconds": timeout, "gpu_ids": gpus, "spec": experiment,
        }
        if limits.get("backend") in {"colab", "hybrid"}:
            job["target_accelerator"] = route_accelerator(job, self.config.get("colab", {}))
        if required_metrics:
            job["required_metrics"] = list(required_metrics)
        if spec.get("heartbeat_seconds") is not None:
            hb = spec["heartbeat_seconds"]
            if gpus and isinstance(hb, (int, float)) and hb < 900:
                hb = 900
            job["heartbeat_seconds"] = hb
        if spec.get("resume_from") is not None:
            job["resume_from"] = spec["resume_from"]
        rigor = "exploration" if phase == "pilot" else spec.get("rigor", experiment.get("rigor", "investigation"))
        result = {**job, "rigor": rigor}

        if type(timeout) not in (int, float) or not 0 < timeout <= limits["max_job_timeout_seconds"]:
            return dict(result, status="deferred", message="Timeout falls outside the configured job limits")
        if rigor not in {"exploration", "investigation", "confirmation"}:
            return dict(result, status="blocked", message="Invalid experimental rigor level")
        reservation = len(gpus) * timeout / 3600
        usage = self.runner.status()
        existing = any(row["id"] == job["id"] for row in usage["jobs"])
        available = usage["remaining_gpu_hours"]
        if not existing and max(reservation, experiment["estimated_gpu_hours"]) > available:
            return dict(result, status="budget_blocked", message="Insufficient total GPU-hour budget")
        try:
            source = prepare(self.root, job, self.provider, self.runner, self.config,
                             before_step=self.check_control, exec_lock=self._exec_lock)
            self.check_control()
            with self._exec_lock:
                self.check_control()
                outcome = self.runner.run(job, source)
            if outcome.get("status") != "succeeded":
                diagnosis = diagnose_job_failure(outcome.get("job_dir"))
                if diagnosis is not None:
                    outcome = dict(outcome, failure_diagnosis=diagnosis)
                    mon_cfg = self.config.get("monitoring", {})
                    if diagnosis["kind"] == "disk_full" and mon_cfg.get("auto_cleanup_disk", True):
                        outcome["disk_cleanup_actions"] = cleanup_disk(
                            self.root,
                            runner_status=self.runner.status(),
                            target_free_gb=float(mon_cfg.get("target_free_disk_gb", 12)),
                            storage=self.storage,
                        )
            gate = read(self.root / "engineering" / job["id"] / "gate.json", {})
            return result | outcome | {"engineering_gate": gate}
        except EngineeringBlocked as error:
            return dict(result, status="blocked", message=str(error))
        except BudgetExceeded as error:
            return dict(result, status="budget_blocked", message=str(error))
        except ExecutionError as error:
            return dict(result, status="blocked", message=str(error))

    def _pilots(self, state):
        by_id = {h["id"]: h for h in state["hypotheses"]}
        completed = {row["hypothesis_id"]: row for row in state["pilot_results"]}
        pending = [(index, key) for index, key in enumerate(state["shortlist"], 1) if key not in completed]

        def run_pilot(item):
            index, key = item
            hypothesis = by_id[key]
            req_metrics = sorted({
                hypothesis["success_criteria"]["metric"],
                hypothesis["kill_criteria"]["metric"],
            })
            result = self._experiment(hypothesis["pilot"], 0, "pilot", index, required_metrics=req_metrics)
            result["decision"] = pilot_decision(hypothesis, result)
            with self._state_lock:
                completed[key] = result
                state["pilot_results"] = [completed[k] for k in state["shortlist"] if k in completed]
                self.save(state)
            return result

        workers = min(self._prepare_workers(state), len(pending)) if pending else 1
        if workers <= 1:
            for item in pending:
                run_pilot(item)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(run_pilot, item) for item in pending]
                for future in futures:
                    future.result()

        promoted = [job["hypothesis_id"] for job in state["pilot_results"] if job["decision"] == "PROMOTE"]
        max_primary = min(self.config["hypotheses"]["primary_research_directions"],
                          self.config["research_loop"]["max_active_branches"])
        state["branches"] = [
            {"hypothesis_id": key, "status": "active", "round": 0, "reason": "Pilot met promotion criteria"}
            for key in promoted[:max_primary]
        ]
        if promoted and self.config["hypotheses"]["progressive_novelty_verification"]:
            self._novelty(state, promoted[:max_primary], "selected")
        state["phase"] = "research"
        self.save(state)

    def _finish(self, state, phase, reason):
        state.update(phase=phase, stop_reason=reason)
        self.save(state)

    def _execute_round(self, state, current, settings):
        recorded = {job["id"] for job in current["results"]}
        pending = [
            (idx, experiment)
            for idx, experiment in enumerate(current["experiments"], 1)
            if f"research-{current['number']:03d}-{idx:03d}" not in recorded
        ]

        def run_exp(item):
            idx, experiment = item
            result = self._experiment(experiment, current["number"], "research", idx)
            with self._state_lock:
                current["results"].append(result)
                current["results"].sort(key=lambda job: job["id"])
                self.save(state)
            return result

        workers = min(self._prepare_workers(state), len(pending)) if pending else 1
        if workers <= 1:
            for item in pending:
                run_exp(item)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(run_exp, item) for item in pending]
                for future in futures:
                    future.result()

        current["results"].sort(key=lambda job: job["id"])
        current["executed"] = True
        self.save(state)
        if settings["human_checkpoint"] == "after_each_round":
            if self.controls().get("approved_round", 0) < current["number"]:
                raise CampaignPaused(f"Round {current['number']} awaits research approve")

    @staticmethod
    def _cached_hf_models():
        found = []
        for root in _hf_cache_roots():
            if not root.is_dir():
                continue
            for entry in sorted(root.iterdir()):
                if entry.is_dir() and entry.name.startswith("models--"):
                    snaps = entry / "snapshots"
                    if snaps.is_dir() and any(p.is_file() for p in snaps.rglob("*")):
                        repo_id = entry.name[len("models--"):].replace("--", "/", 1)
                        if repo_id not in found:
                            found.append(repo_id)
        return found

    @staticmethod
    def _evidence_logs(evidence, max_jobs=8, max_chars=2000):
        logs = {}
        for job in evidence[-max_jobs:]:
            job_dir = job.get("job_dir")
            tail = job_log_tail(job_dir, max_chars=max_chars) if job_dir else ""
            entry = {
                "status": job.get("status"),
                "elapsed_seconds": job.get("elapsed_seconds"),
                "message": job.get("message"),
                "engineering_gate": job.get("engineering_gate"),
            }
            if tail:
                entry["output_log_tail"] = tail
            if job.get("failure_diagnosis"):
                entry["failure_diagnosis"] = job["failure_diagnosis"]
            if job_dir:
                ckpt_dir = Path(job_dir) / "checkpoint"
                if ckpt_dir.is_dir():
                    ckpt_files = sorted(
                        p.name for p in ckpt_dir.iterdir()
                        if p.is_file() and not p.name.startswith(".")
                    )[:20]
                    if ckpt_files:
                        entry["checkpoint_files"] = ckpt_files
            logs[job["id"]] = entry
        return logs

    @staticmethod
    def _compact_tree(value, *, max_list=20, max_str=1500, depth=0):
        if isinstance(value, str):
            return value if len(value) <= max_str else value[:max_str] + f"...[truncated {len(value)} chars]"
        if isinstance(value, list):
            if len(value) > max_list:
                head = [Campaign._compact_tree(x, max_list=max_list, max_str=max_str, depth=depth + 1) for x in value[:3]]
                return {"_truncated_list_len": len(value), "sample": head}
            return [Campaign._compact_tree(x, max_list=max_list, max_str=max_str, depth=depth + 1) for x in value]
        if isinstance(value, dict):
            if depth >= 4 and len(value) > 20:
                return {"_truncated_dict_keys": len(value), "sample_keys": sorted(value.keys())[:10]}
            out = {}
            for k, v in value.items():
                if any(tok in str(k).lower() for tok in ("predictions", "raw_records", "per_query", "item_traces")):
                    if isinstance(v, list) and len(v) > 5:
                        out[k] = {"_truncated_list_len": len(v)}
                        continue
                    if isinstance(v, dict) and len(v) > 10:
                        out[k] = {"_truncated_dict_keys": len(v)}
                        continue
                out[k] = Campaign._compact_tree(v, max_list=max_list, max_str=max_str, depth=depth + 1)
            return out
        return value

    @staticmethod
    def _compact_evidence_job(job, *, is_recent=False):
        keep = {
            k: job[k]
            for k in (
                "id", "hypothesis_id", "round", "phase", "rigor", "status", "decision",
                "elapsed_seconds", "billed_gpu_hours", "accelerator", "message",
                "engineering_gate", "failure_diagnosis",
            )
            if k in job
        }
        if isinstance(job.get("metrics"), dict):
            keep["metrics"] = Campaign._compact_tree(
                job["metrics"],
                max_list=25 if is_recent else 10,
                max_str=1500 if is_recent else 500,
            )
        return keep

    @staticmethod
    def _compact_round(record):
        dec = record.get("decision") or {}
        compact_dec = {
            k: dec[k]
            for k in ("decision", "current_claim_strength", "decision_rationale",
                      "most_important_unresolved_question", "what_we_learned")
            if k in dec
        }
        return {
            "number": record.get("number"),
            "executed": record.get("executed"),
            "decision": compact_dec,
            "experiments": [
                {k: e[k] for k in ("experiment_id", "hypothesis_id", "priority", "models", "datasets", "num_seeds", "estimated_gpu_hours") if k in e}
                for e in (record.get("experiments") or [])
            ],
            "results": [
                {k: r[k] for k in ("id", "hypothesis_id", "status", "rigor", "elapsed_seconds", "message") if k in r}
                for r in (record.get("results") or [])
            ],
        }

    def _supervise(self, state, number):
        evidence = state["pilot_results"] + [job for r in state["rounds"] for job in r["results"]]
        resources = self.runner.status()
        compact_resources = dict(resources)
        if isinstance(compact_resources.get("jobs"), list) and len(compact_resources["jobs"]) > 25:
            compact_resources["jobs_total_count"] = len(compact_resources["jobs"])
            compact_resources["jobs"] = compact_resources["jobs"][-25:]
        recent_round = state["rounds"][-1]["number"] if state["rounds"] else 0
        compact_evidence = [
            self._compact_evidence_job(job, is_recent=(job.get("round") == recent_round))
            for job in evidence
        ]
        compact_rounds = [self._compact_round(r) for r in state["rounds"]]
        compact_neg = [
            {k: job[k] for k in ("id", "hypothesis_id", "status", "decision", "message") if k in job}
            for job in evidence if job.get("decision") == "KILL"
        ]
        settings = self.config["research_loop"]
        graph = (state.get("knowledge") or {}).get("graph") or {}
        base_payload = {
            "round": number,
            "round_budget": {
                "current_round": number,
                "max_rounds": settings["max_rounds"],
                "rounds_remaining_including_this": max(0, settings["max_rounds"] - number + 1),
                "max_job_timeout_seconds": self.config["execution"]["max_job_timeout_seconds"],
                "max_round_gpu_hours": self.config["execution"]["max_round_gpu_hours"],
            },
            "target_venues": self.config["project"].get("target_venues", []),
            "knowledge_summary": {
                "landscape": graph.get("landscape", ""),
                "gaps": (graph.get("gaps") or [])[:10],
            },
            "rounds": compact_rounds, "hypotheses": state["hypotheses"],
            "evidence": compact_evidence,
            "evidence_logs": self._evidence_logs(evidence),
            "branches": state["branches"], "claims": state["claims"],
            "negative_results": compact_neg,
            "resources": compact_resources,
            "hardware": (
                {
                    "backend": self.config["execution"]["backend"],
                    "local_host": detect_hardware(),
                    "colab_accelerators": {
                        acc: detect_colab_hardware(acc)
                        for acc in self.config.get("colab", {}).get("accelerators", ["tpu_v6e1", "gpu_l4"])
                    },
                }
                if self.config["execution"].get("backend") in {"colab", "hybrid"}
                else detect_hardware()
            ),
            "cached_hf_models": self._cached_hf_models(),
            "hf_token_present": bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")),
            "health": read(self.root / "health" / "latest.json"),
            "cached_computations": [job["id"] for job in evidence if job["status"] == "succeeded"],
            "novelty": state.get("novelty", {}), "optional_backlog": state["backlog"],
            "protocol": self._protocol(), "research_policy": settings,
            "final_assessment_due": number > settings["max_rounds"],
        }
        sup_provider = self.config["models"]["scientific_supervisor"]["provider"]
        max_attempts = 1 if (state.get("mock") or sup_provider == "manual") else 3
        last_exc = None
        output = None
        for attempt in range(max_attempts):
            if attempt == 0:
                output = self._ask("scientific_supervisor", "supervise", base_payload,
                                   stable_key=f"supervisor-{number:03d}")
            else:
                retry_payload = dict(
                    base_payload,
                    previous_validation_error=(
                        f"Your previous supervision response failed schema validation: {last_exc}. "
                        "Use only exact allowed enum strings for current_claim_strength, claims[].status, "
                        "and decision, and satisfy all experiment schema requirements."
                    ),
                )
                output = self._ask("scientific_supervisor", "supervise", retry_payload)
            try:
                validate_supervision(output, state["hypotheses"], evidence)
                break
            except ValueError as exc:
                last_exc = exc
                if attempt + 1 >= max_attempts:
                    raise
        if (output["decision"] == "KILL" and evidence and
                not any(job["status"] == "succeeded" for job in evidence)):
            output = dict(output, decision="BLOCKED", proposed_decision="KILL",
                          decision_rationale="The campaign produced no interpretable experimental evidence.")
        return output, resources

    def _branch(self, state, decision, experiments, number, settings):
        action = decision["decision"]
        if action == "BRANCH" and not settings["allow_branching"]:
            return []
        if action == "PIVOT" and not settings["allow_pivot"]:
            return []
        active = {b["hypothesis_id"] for b in state["branches"] if b["status"] == "active"}
        candidates = list(dict.fromkeys(e["hypothesis_id"] for e in experiments))
        cap = settings["max_active_branches"]
        if action == "PIVOT" and candidates:
            for branch in state["branches"]:
                if branch["status"] == "active" and branch["hypothesis_id"] not in candidates[:cap]:
                    branch["status"] = "pivoted"
            active.intersection_update(candidates[:cap])
        for key in candidates:
            if key not in active and len(active) < cap:
                state["branches"].append({"hypothesis_id": key, "status": "active", "round": number,
                                          "reason": decision["decision_rationale"]})
                active.add(key)
        return [e for e in experiments if e["hypothesis_id"] in active]

    def _rounds(self, state):
        settings = self.config["research_loop"]
        while state["phase"] == "research":
            self.check_control()
            if state["rounds"]:
                current = state["rounds"][-1]
                self._execute_round(state, current, settings)
                if current["results"] and all(job["status"] == "budget_blocked" for job in current["results"]):
                    self._finish(state, "budget_exhausted", "The round could not reserve compute")
                    return
            number = len(state["rounds"]) + 1
            decision, resources = self._supervise(state, number)
            state["claims"] = decision.get("claims", state["claims"])
            state["final_supervision"] = decision
            if decision["decision"] in TERMINAL_DECISIONS:
                state["backlog"].extend(decision["optional_experiments_backlog"])
                phase = {"COMPLETE": "complete", "KILL": "killed", "BLOCKED": "blocked"}[decision["decision"]]
                self._finish(state, phase, decision["decision_rationale"])
                return
            if number > settings["max_rounds"]:
                self._finish(state, "round_limit", "Configured round limit reached")
                return
            if self.config["execution"]["gpu_ids"] and resources["remaining_gpu_hours"] <= 0:
                self._finish(state, "budget_exhausted", "No GPU-hours remain")
                return
            stagnant = state.get("stagnation", 0) + 1 if decision.get("stagnating") is True else 0
            state["stagnation"] = stagnant
            if stagnant >= settings["stagnation_patience"]:
                self._finish(state, "stagnated", "Repeated supervisor assessments report no progress")
                return
            experiments, backlog = shortlist(decision, self.config["scientific_policy"], resources["remaining_gpu_hours"])
            selected = self._branch(state, decision, experiments, number, settings)
            backlog.extend(dict(e, deferred_reason="Branch capacity or policy") for e in experiments if e not in selected)
            state["backlog"].extend(backlog)
            if not selected:
                self._finish(state, "blocked", "No eligible experiment remains under the current branch, priority and compute limits")
                return
            state["rounds"].append({
                "number": number, "decision": decision, "experiments": selected, "results": [], "executed": False,
            })
            self.save(state)

    def run(self):
        with ownership(self.root):
            state = self.state()
            self._pinned(state)
            self.check_control()
            self.runner.recover()
            if state["phase"] in {"round_limit", "budget_exhausted"}:
                if state["phase"] == "round_limit" and len(state["rounds"]) < self.config["research_loop"]["max_rounds"]:
                    state.update(phase="research", stop_reason=None)
                elif state["phase"] == "budget_exhausted" and self.runner.status()["remaining_gpu_hours"] > 0:
                    state.update(phase="research", stop_reason=None)
                    for record in state["rounds"][-1:]:
                        record["results"] = [j for j in record["results"] if j["status"] != "budget_blocked"]
            self.save(state)
            monitor_cfg = dict(self.config.get("monitoring", {}))
            if state.get("mock"):
                monitor_cfg["enabled"] = False

            def _pause_on_disk(snapshot):
                reasons = [a["message"] for a in snapshot.get("alerts", [])
                           if a["code"] in {"DISK_CRITICAL", "DISK_FULL_ERROR"}]
                self.controls(paused=True, pause_reason="; ".join(reasons) or "Critical disk usage detected")

            with CampaignMonitor(
                self.root,
                gpu_ids=self.config["execution"]["gpu_ids"],
                settings=monitor_cfg,
                runner=self.runner,
                storage=self.storage,
                on_critical_disk=_pause_on_disk,
            ):
                for phase, stage in (("knowledge", self._knowledge), ("hypotheses", self._hypotheses),
                                     ("pilot", self._pilots), ("research", self._rounds)):
                    if state["phase"] == phase:
                        stage(state)
            return state
