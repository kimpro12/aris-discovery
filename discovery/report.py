"""Export the campaign's recorded evidence without inventing scientific results."""

import csv
import fcntl
import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import quote

from .science import CLAIM_STRENGTHS
from .state import digest

REPORT_MARKER = ".research-report"
SUPPORTED = {"PROVISIONALLY_SUPPORTED", "CONFIRMED_WITHIN_SCOPE", "PARTIALLY_SUPPORTED"}
TERMINAL_JOB_STATES = {
    "succeeded", "failed", "timeout", "stalled", "unstable", "cancelled", "interrupted",
    "blocked", "deferred", "budget_blocked",
}
SECTIONS = (
    "00_project", "01_knowledge", "02_hypotheses", "03_pilot/raw_results",
    "04_research", "05_final_results/raw_results", "05_final_results/tables",
    "05_final_results/figures", "06_scientific_findings", "07_engineering/code_audits",
    "07_engineering/performance_benchmarks", "08_reproducibility/environment",
    "08_reproducibility/experiment_configs", "code", "memory", "logs",
)


def _json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(data) -> list:
    if data is None:
        return []
    return data if isinstance(data, list) else [data]


def _markdown(path: Path, title: str, body: str):
    path.write_text(f"# {title}\n\n{body.rstrip()}\n", encoding="utf-8")


def _text(value) -> str:
    if isinstance(value, str):
        return " ".join(value.split())
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _label(value, fields: tuple[str, ...]) -> str:
    if isinstance(value, dict):
        for field in fields:
            if value.get(field):
                return _text(value[field])
    return _text(value)


def _lists(values, fields: tuple[str, ...], empty: str) -> str:
    lines = []
    for row in _rows(values):
        label = _label(row, fields)
        if isinstance(row, dict):
            identifier = row.get("id", row.get("hypothesis_id"))
            if identifier:
                label = f"`{identifier}` · {label}"
            sources = row.get("sources")
            if sources:
                label += " · Sources " + ", ".join(_text(source) for source in _rows(sources))
        lines.append(f"- {label}")
    return "\n".join(lines) if lines else empty


def _slug(value) -> str:
    name = str(value)
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", name):
        return name
    readable = re.sub(r"[^A-Za-z0-9_-]", "-", name)[:70]
    return f"{readable}-{hashlib.sha256(name.encode()).hexdigest()[:16]}"


def _safe_path(base: Path, path) -> Path | None:
    if not path:
        return None
    candidate = Path(path)
    candidate = (base / candidate).resolve()
    return candidate if candidate.is_relative_to(base.resolve()) else None


def _copy_files(source: Path, destination: Path, suffixes: set[str], *, skip_dirs=()):
    if not source.is_dir() or source.is_symlink():
        return
    for path in sorted(source.rglob("*")):
        if path.is_file() and not path.is_symlink() and path.suffix.lower() in suffixes:
            if not path.resolve().is_relative_to(source.resolve()):
                continue
            relative = path.relative_to(source)
            if any(part in skip_dirs for part in relative.parts[:-1]):
                continue
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)


def _jobs(entries: Iterable[dict]):
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        result = entry.get("result", entry)
        if not isinstance(result, dict):
            continue
        identifier = result.get("id") or result.get("job_id") or entry.get("id")
        if identifier and result.get("status") in TERMINAL_JOB_STATES | {"running", "reserved", "starting"}:
            job = dict(result, id=str(identifier))
            for field in ("decision", "hypothesis_id", "phase", "branch_id", "round", "spec"):
                if field not in job and field in entry:
                    job[field] = entry[field]
            yield job


def _experiment_rows(round_record: dict) -> list:
    return _rows(round_record.get("results", round_record.get("experiments")))


def _csv(path: Path, headers: tuple[str, ...], rows: Iterable[tuple]):
    def cell(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value

    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        for row in rows:
            writer.writerow(cell(value) for value in row)


def _raw_jobs(root: Path, target: Path, raw: Path, jobs: Iterable[dict]):
    for job in jobs:
        name = _slug(job["id"])
        directory = raw / name
        directory.mkdir(parents=True, exist_ok=True)
        _json(directory / "job.json", job)
        if "metrics" in job:
            _json(directory / "metrics.json", job["metrics"])
        config_folder = target / "08_reproducibility/experiment_configs" / name
        if "spec" in job:
            _json(config_folder / "campaign_experiment.json", job["spec"])
        job_root = (root / "execution" / "jobs").resolve()
        source_path = job.get("job_dir")
        source = _safe_path(job_root, source_path or name)
        if (source is None or source == job_root or not source.is_dir()
                or not job_root.is_relative_to(root)):
            continue
        # Engine files are exported from the job's owned directory only.
        _copy_files(source, directory / "artifacts",
                    {".json", ".jsonl", ".csv", ".tsv", ".npy", ".npz", ".parquet"},
                    skip_dirs=("checkpoint",))
        _copy_files(source, target / "logs" / name, {".log", ".out", ".err", ".txt"},
                    skip_dirs=("checkpoint",))
        _copy_files(source, target / "05_final_results/figures" / name,
                    {".png", ".jpg", ".jpeg", ".svg", ".pdf", ".webp"},
                    skip_dirs=("checkpoint",))
        for filename in ("spec.json", "job.json", "config.json", "experiment_config.json"):
            file = source / filename
            if file.is_file() and not file.is_symlink():
                config_folder.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, config_folder / filename)


def _claim_map(claims: list, evidence: dict, target: Path) -> list[dict]:
    rewritten = []
    for claim in claims:
        recorded = claim if isinstance(claim, dict) else {"statement": claim}
        statement = _label(recorded, ("statement", "claim", "text", "finding"))
        status = str(recorded.get("status", "NOT_TESTED")).upper()
        sources = _rows(recorded.get("evidence_ids", recorded.get("evidence")))
        refs = [str(source.get("job_id", source.get("id", "")))
                if isinstance(source, dict) else str(source) for source in sources]
        links = {ref: f"../{evidence[ref]['path'].relative_to(target).as_posix()}"
                 for ref in refs if ref in evidence}
        presented = status if status in CLAIM_STRENGTHS else "NOT_TESTED"
        if presented in SUPPORTED | {"CONTRADICTED", "EXPLORATORY"} and (
            not refs or len(links) < len(set(refs))
        ):
            presented = "INCONCLUSIVE" if refs else "NOT_TESTED"
        if presented == "CONFIRMED_WITHIN_SCOPE" and not any(
            evidence[ref]["rigor"] == "confirmation" for ref in links
        ):
            presented = "PROVISIONALLY_SUPPORTED"
        rewritten.append({
            "statement": statement, "status": presented, "recorded_status": status,
            "scope": recorded.get("scope", ""), "evidence": links,
            "unresolved_evidence": [ref for ref in refs if ref not in evidence],
        })
    return rewritten


def _engineering(root: Path, target: Path) -> list[dict]:
    engineering = root / "engineering"
    optimizations = []
    if not engineering.is_dir() or engineering.is_symlink():
        return optimizations
    for job in sorted(engineering.iterdir()):
        if not job.is_dir() or job.is_symlink():
            continue
        name = _slug(job.name)
        files = target / "07_engineering/code_audits" / name
        _copy_files(job / "audits", files, {".json", ".jsonl"})
        _copy_files(job / "checks", files / "checks", {".json", ".jsonl"})
        _copy_files(job / "benchmarks", target / "07_engineering/performance_benchmarks" / name,
                    {".json", ".jsonl", ".csv"})
        profile = job / "hardware.json"
        if profile.is_file() and not profile.is_symlink():
            shutil.copyfile(profile, target / "08_reproducibility/environment" / f"{name}.json")
        decision = job / "benchmarks/decision.json"
        if decision.is_file() and not decision.is_symlink():
            choice = _read_json(decision)
            optimizations.append({"id": job.name, **choice})
        blocked = job / "blocked.json"
        if blocked.is_file() and not blocked.is_symlink():
            _json(files / "blocked.json", _read_json(blocked))
        gate_path = job / "gate.json"
        if not gate_path.is_file() or gate_path.is_symlink():
            continue
        gate = _read_json(gate_path)
        _json(files / "gate.json", gate)
        source = _safe_path(job, gate.get("source_dir") or gate.get("source"))
        if (source is None or not source.is_dir() or gate.get("checks") != "PASS"
                or gate.get("unresolved_critical") != 0 or gate.get("unresolved_high") != 0):
            continue
        manifest = source.parent / "bundle.json"
        if not manifest.is_file() or manifest.is_symlink():
            continue
        bundle = _read_json(manifest)
        if digest(bundle) != gate.get("source_hash"):
            _json(files / "archive_error.json", {"reason": "Bundle digest differs from the saved gate"})
            continue
        for relative, text in bundle.get("files", {}).items():
            path = _safe_path(target / "code" / name, relative)
            if path is None or path == target / "code" / name:
                raise ValueError(f"Unsafe archived code path for {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode("utf-8"))
        shutil.copyfile(manifest, target / "08_reproducibility/experiment_configs" / f"{name}.json")
    return optimizations


def _knowledge(target: Path, knowledge: dict):
    graph = knowledge.get("graph", {})
    _json(target / "paper_registry.json", knowledge.get("registry", []))
    _json(target / "knowledge_graph.json", graph)
    for key, filename, title in (
        ("landscape", "RESEARCH_LANDSCAPE.md", "Research landscape"),
        ("findings", "ESTABLISHED_FINDINGS.md", "Literature findings"),
        ("contradictions", "CONTRADICTIONS.md", "Contradictions"),
        ("open_problems", "OPEN_PROBLEMS.md", "Open problems"),
        ("gaps", "RESEARCH_GAPS.md", "Research gaps"),
    ):
        values = knowledge.get(key, graph.get(key))
        body = _lists(values, ("title", "statement", "text", "summary", "description"),
                      "No entries were recorded.")
        _markdown(target / filename, title, body)


def _hypotheses(target: Path, state: dict, pilots: list):
    hypotheses = _rows(state.get("hypotheses"))
    screening = state.get("screening")
    assessments = state.get("novelty") or {}
    _json(target / "ALL_HYPOTHESES.json", hypotheses)
    _json(target / "SCREENING.json", screening)
    if isinstance(screening, dict):
        novelty = screening.get("novelty", [])
        rejected = screening.get("rejected", [])
    else:
        novelty = _rows(state.get("initial_novelty"))
        rejected = [row for row in _rows(screening) if isinstance(row, dict) and str(
            row.get("decision", row.get("status", ""))).upper() in {"REJECT", "REJECTED", "KILL", "DEFER"}]
    _json(target / "NOVELTY_ASSESSMENTS.json", assessments)
    sections = ["## Initial screening\n\n" + _lists(
        novelty, ("reason", "assessment", "novelty", "rationale", "verdict"),
        "Novelty screening was not recorded.")]
    if isinstance(assessments, dict):
        for stage, record in assessments.items():
            if not isinstance(record, dict):
                continue
            assessments_body = _lists(record.get("assessments"), ("reason", "assessment", "verdict"),
                                      "No assessments were recorded.")
            sections.append(f"## {stage.capitalize()}\n\n{assessments_body}\n\n"
                            f"Recorded external query receipts · {len(_rows(record.get('queries')))}")
    _markdown(target / "NOVELTY_AUDIT.md", "Novelty audit", "\n\n".join(sections))
    negative_pilots = [item for item in pilots if isinstance(item, dict)
                       and item.get("decision") in {"KILL", "DEFER"}]
    _markdown(target / "REJECTED_HYPOTHESES.md", "Rejected and deferred hypotheses", _lists(
        _rows(rejected) + negative_pilots, ("rationale", "reason", "why", "decision"),
        "No rejected or deferred hypotheses were recorded."))


def _tree(target: Path, state: dict, pilots: list, rounds: list, jobs: list):
    hypotheses = _rows(state.get("hypotheses"))
    branches = _rows(state.get("branches"))
    tree = {
        "project": state.get("project"), "hypotheses": hypotheses, "pilots": pilots,
        "branches": branches, "rounds": rounds, "stop_reason": state.get("stop_reason"),
    }
    _json(target / "RESEARCH_TREE.json", tree)
    lines = []
    linked = set()
    for hypothesis in hypotheses:
        if not isinstance(hypothesis, dict):
            continue
        identifier = hypothesis.get("id", hypothesis.get("hypothesis_id"))
        lines.append(f"- {_label(hypothesis, ('question', 'research_question', 'title', 'id'))}")
        for job in jobs:
            if identifier and job.get("hypothesis_id") == identifier:
                linked.add(job["id"])
                lines.append(f"  - `{job['id']}` · {job['status']}")
    for job in jobs:
        if job["id"] not in linked:
            lines.append(f"- `{job['id']}` · {job['status']}")
    _markdown(target / "RESEARCH_TREE.md", "Research tree",
              "\n".join(lines) if lines else "No experiments or hypotheses were recorded.")
    progression = []
    for index, item in enumerate(rounds, 1):
        decision = item.get("decision", item.get("supervision"))
        progression.append(f"## Round {index}\n\n{_label(decision, ('decision_rationale', 'rationale', 'decision'))}")
    final = state.get("final_supervision")
    if final:
        progression.append(f"## Latest assessment\n\n{_label(final, ('decision_rationale', 'rationale', 'decision'))}")
    if state.get("stop_reason"):
        progression.append(f"## Stopping point\n\n{_text(state['stop_reason'])}")
    _markdown(target / "RESEARCH_JOURNEY.md", "Research journey",
              "\n\n".join(progression) or "No research rounds were recorded.")


def _claim_lines(claims: Iterable[dict], empty: str) -> str:
    lines = []
    for claim in claims:
        links = ", ".join(f"[`{ref}`]({path})" for ref, path in claim["evidence"].items())
        details = f" · {links}" if links else ""
        if claim["scope"]:
            details += f" · Scope {_text(claim['scope'])}"
        if claim["unresolved_evidence"]:
            details += " · Missing successful evidence " + ", ".join(claim["unresolved_evidence"])
        lines.append(f"- **{claim['status']}** · {claim['statement']}{details}")
    return "\n".join(lines) if lines else empty


def _findings(target: Path, state: dict, rounds: list, claims: list):
    decisions = [
        item.get("decision", item.get("supervision")) for item in rounds
    ]
    final = state.get("final_supervision")
    if final not in decisions:
        decisions.append(final)
    decisions = [item for item in decisions if isinstance(item, dict)]

    def entries(field: str) -> list:
        return [row for decision in decisions for row in _rows(decision.get(field))]

    _json(target / "claim_evidence_map.json", claims)
    _markdown(target / "MAIN_DISCOVERIES.md", "Main discoveries", _claim_lines(
        [claim for claim in claims if claim["status"] in SUPPORTED | {"EXPLORATORY"}],
        "No discoveries were recorded with supporting or exploratory evidence."))
    _markdown(target / "CLAIM_EVIDENCE_MAP.md", "Claim evidence map",
              _claim_lines(claims, "No claims were recorded."))
    negative = [claim for claim in claims if claim["status"] == "CONTRADICTED"]
    _markdown(target / "NEGATIVE_RESULTS.md", "Negative results", "\n\n".join([
        _claim_lines(negative, "No contradicted claims were recorded."),
        _lists(entries("weakened_hypotheses"), ("statement", "rationale", "reason"),
               "The supervisor recorded no additional weakened hypotheses."),
    ]))
    for filename, title, values in (
        ("MECHANISM_ANALYSIS.md", "Mechanism analysis", _rows(state.get("mechanism_analysis"))
         + entries("unexpected_findings") + entries("important_alternative_explanations")),
        ("LIMITATIONS.md", "Limitations", _rows(state.get("limitations"))
         + entries("consequential_methodological_issues")),
        ("OPEN_QUESTIONS.md", "Open questions", _rows(state.get("open_questions"))
         + entries("most_important_unresolved_question")),
        ("OPTIONAL_EXPERIMENTS.md", "Optional experiments",
         _rows(state.get("backlog")) or entries("optional_experiments_backlog")),
    ):
        _markdown(target / filename, title, _lists(
            values, ("statement", "scientific_question", "title", "reason", "description"),
            "No entries were recorded."))
    reviewed = sum(claim["status"] != claim["recorded_status"] for claim in claims)
    audit = _lists(state.get("final_scientific_audit") or final,
                   ("decision_rationale", "statement", "finding", "description"),
                   "A final scientific review was not recorded.")
    _markdown(target / "FINAL_SCIENTIFIC_AUDIT.md", "Final scientific audit",
              f"{audit}\n\nThe package checked recorded claim statuses and completed evidence links. "
              f"It changed the displayed status of {reviewed} claim(s) with invalid labels or "
              "unresolved evidence. A completed job alone does not establish a scientific claim.")


def _build(root: Path, target: Path, state: dict, config_path: Path, execution: dict):
    for section in SECTIONS:
        (target / section).mkdir(parents=True, exist_ok=True)
    (target / REPORT_MARKER).write_text("1\n", encoding="utf-8")
    project = target / "00_project"
    shutil.copyfile(config_path, project / "research_config.yaml")
    pilots = _rows(state.get("pilot_results"))
    rounds = [record for record in _rows(state.get("rounds")) if isinstance(record, dict)]
    pilot_jobs = list(_jobs(pilots))
    round_jobs = [job for record in rounds for job in _jobs(_experiment_rows(record))]
    jobs = pilot_jobs + round_jobs
    _raw_jobs(root, target, target / "03_pilot/raw_results", pilot_jobs)
    _raw_jobs(root, target, target / "05_final_results/raw_results", round_jobs)
    for index, record in enumerate(rounds, 1):
        directory = target / "04_research" / f"round_{index:03d}"
        _json(directory / "ROUND.json", record)
        _markdown(directory / "DECISION.md", "Supervisor decision", _label(
            record.get("decision", record.get("supervision")) or "No decision was recorded.",
            ("decision_rationale", "rationale", "decision")))
    evidence = {}
    for section, entries in (("03_pilot", pilot_jobs), ("05_final_results", round_jobs)):
        evidence.update({
            job["id"]: {
                "path": target / section / "raw_results" / _slug(job["id"]) / "job.json",
                "rigor": job.get("rigor"),
            }
            for job in entries if job["status"] == "succeeded" and job.get("metrics") is not None
        })
    claims = _claim_map(_rows(state.get("claims")), evidence, target)
    _knowledge(target / "01_knowledge", state.get("knowledge") or {})
    _hypotheses(target / "02_hypotheses", state, pilots)
    _json(target / "03_pilot/decisions.json", pilots)
    _markdown(target / "03_pilot/PILOT_DECISIONS.md", "Pilot decisions",
              _lists(pilots, ("decision", "status"), "No pilot decisions were recorded."))
    tables = target / "05_final_results/tables"
    _csv(tables / "jobs.csv", ("job_id", "hypothesis_id", "phase", "status", "elapsed_seconds",
                              "billed_gpu_hours"), (
        (job["id"], job.get("hypothesis_id"), job.get("phase"), job["status"],
         job.get("elapsed_seconds"), job.get("billed_gpu_hours")) for job in jobs
    ))
    _csv(tables / "metrics.csv", ("job_id", "job_status", "rigor", "metric", "value"), (
        (job["id"], job["status"], job.get("rigor"), metric,
         value if type(value) in (int, float) else _text(value))
        for job in jobs if isinstance(job.get("metrics"), dict)
        for metric, value in sorted(job["metrics"].items())
    ))
    _findings(target / "06_scientific_findings", state, rounds, claims)
    optimizations = _engineering(root, target)
    ledger = target / "07_engineering"
    _json(ledger / "execution_status.json", execution)
    campaign_ids = {job["id"] for job in jobs}
    ledger_jobs = list(_jobs(_rows(execution.get("jobs"))))
    _raw_jobs(root, target, ledger / "raw_job_artifacts",
              (job for job in ledger_jobs if job["id"] not in campaign_ids))
    figures = target / "05_final_results/figures"
    files = sorted(path.relative_to(figures).as_posix() for path in figures.rglob("*") if path.is_file())
    _markdown(figures / "INDEX.md", "Recorded figures",
              "\n".join(f"- `{path}` · [Open]({quote(path)})" for path in files)
              or "No figures were recorded.")
    accounting = []
    for key, label in (
        ("spent_gpu_hours", "Consumed"), ("reserved_gpu_hours", "Reserved"),
        ("remaining_gpu_hours", "Remaining"), ("pilot_spent_gpu_hours", "Consumed by pilots"),
    ):
        if key in execution:
            accounting.append(f"- {label} · {execution[key]:.6g} GPU-hours")
    job_lines = [
        f"- `{job['id']}` · {job['status']} · {job.get('billed_gpu_hours', 'unrecorded')} GPU-hours"
        for job in ledger_jobs or jobs
    ]
    gpu_report = "\n".join(accounting) + "\n\n" + "\n".join(job_lines)
    _markdown(ledger / "GPU_USAGE_REPORT.md", "GPU usage", gpu_report
              + "\n\n[Execution ledger](execution_status.json) includes preflight and other recorded jobs.")
    optimization_lines = []
    for decision in optimizations:
        caption = f"- `{decision['id']}` · {decision.get('outcome', 'unrecorded')}"
        if "speedup" in decision:
            caption += f" · Measured throughput ratio {decision['speedup']:.3g}×"
        if "reason" in decision:
            caption += " · " + _text(decision["reason"])
        optimization_lines.append(caption)
    _markdown(ledger / "OPTIMIZATION_SUMMARY.md", "Optimization summary",
              "\n".join(optimization_lines) or "No optimization decisions were recorded.")
    _markdown(target / "08_reproducibility/REPRODUCE.md", "Reproduce this run", (
        "Use the copied campaign configuration, paper sources listed in the registry, recorded "
        "environment profiles, and experiment configurations. For each gated job, the code directory "
        "contains the archived source when available. Match the original dataset and model revisions "
        "from the experiment specification.\n\nFrom the harness checkout, run `research validate` "
        "before starting a fresh campaign with `research run`. Run evidence, including incomplete "
        "or cancelled jobs, is recorded in the execution ledger."
    ))
    _json(target / "memory/research_state.json", state)
    _copy_files(root / "inputs", target / "memory/inputs", {".md", ".json", ".yaml", ".yml"})
    _tree(target, state, pilots, rounds, jobs)
    manifest = {
        "schema_version": 1, "project": state.get("project"), "phase": state.get("phase"),
        "mock": state.get("mock"), "stop_reason": state.get("stop_reason"),
        "campaign_version": state.get("campaign_version"), "pilot_jobs": len(pilot_jobs),
        "research_jobs": len(round_jobs), "rounds": len(rounds), "claim_count": len(claims),
        "successful_evidence_jobs": sorted(evidence),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "engineering_gates": len(list((ledger / "code_audits").glob("*/gate.json"))),
    }
    _json(project / "RUN_MANIFEST.json", manifest)
    mock = "\n\nThis is a mock demonstration. Its scientific output is illustrative." if state.get("mock") else ""
    _markdown(project / "EXECUTIVE_SUMMARY.md", "Executive summary", (
        f"Campaign stage **{state.get('phase', 'unrecorded')}**. "
        f"Recorded {len(pilot_jobs)} pilot jobs, {len(round_jobs)} research jobs and "
        f"{len(claims)} claims.{mock}\n\n"
        f"Stopping point · {_text(state.get('stop_reason') or 'The campaign is still open.')}\n\n"
        + _claim_lines(claims, "No scientific conclusions were recorded.")
    ))


def report(root: Path, output: Path, state: dict, config_path: Path, execution: dict) -> Path:
    """Publish a coherent snapshot and replace only a previous generated package."""
    root = root.resolve()
    if output.is_symlink():
        raise ValueError("Report output cannot be a symbolic link")
    output = output.resolve()
    if root.is_relative_to(output):
        raise ValueError("Report output cannot contain the campaign state")
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.with_name(f".{output.name}.report-lock")
    backup = output.with_name(f".{output.name}.previous-report")
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if backup.exists():
            if not (backup / REPORT_MARKER).is_file():
                raise ValueError(f"Previous report path contains unrelated data: {backup}")
            if output.exists():
                shutil.rmtree(backup)
            else:
                backup.rename(output)
        if output.exists() and (not output.is_dir() or (
            any(output.iterdir()) and not (output / REPORT_MARKER).is_file()
        )):
            raise ValueError(f"Report output contains unrelated data: {output}")
        with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
            staging = Path(temporary) / "package"
            _build(root, staging, state, config_path, execution)
            if output.exists():
                if (output / REPORT_MARKER).is_file():
                    output.rename(backup)
                else:
                    output.rmdir()
            try:
                os.replace(staging, output)
            except OSError:
                if backup.exists():
                    backup.rename(output)
                raise
            if backup.exists():
                shutil.rmtree(backup)
    return output
