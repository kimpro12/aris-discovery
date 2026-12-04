"""Validate research decisions and prioritize the executable experiments."""

import math


CLAIM_STRENGTHS = {
    "EXPLORATORY", "PROVISIONALLY_SUPPORTED", "CONFIRMED_WITHIN_SCOPE",
    "PARTIALLY_SUPPORTED", "CONTRADICTED", "INCONCLUSIVE", "NOT_TESTED",
}
TERMINAL_DECISIONS = {"COMPLETE", "KILL", "BLOCKED"}
DECISIONS = TERMINAL_DECISIONS | {"CONTINUE", "REPAIR", "REPLICATE", "BRANCH", "PIVOT"}
HYPOTHESIS_FIELDS = {
    "id", "question", "motivation", "closest_prior_work", "gap", "contribution",
    "predictions", "alternatives", "pilot", "estimated_gpu_hours",
    "success_criteria", "kill_criteria",
}
EXPERIMENT_FIELDS = {
    "experiment_id", "hypothesis_id", "scientific_question", "hypotheses_distinguished",
    "priority", "minimum_viable_configuration", "required_controls", "num_seeds",
    "seed_count_justification", "models", "model_selection_justification", "datasets",
    "expected_outcomes", "decision_rules", "estimated_gpu_hours",
    "why_this_experiment_is_worth_running", "conditions_for_expanding_the_experiment",
}
SUPERVISOR_FIELDS = {
    "what_we_learned", "supported_hypotheses", "weakened_hypotheses", "unexpected_findings",
    "important_alternative_explanations", "consequential_methodological_issues",
    "current_claim_strength", "most_important_unresolved_question", "recommended_experiments",
    "optional_experiments_backlog", "experiments_not_worth_running", "estimated_gpu_hours",
    "decision", "decision_rationale",
}


def required(data, fields, label):
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be a mapping")
    missing = fields - data.keys()
    if missing:
        raise ValueError(f"{label} missing fields {', '.join(sorted(missing))}")


def finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def validate_hypotheses(payload, count):
    hypotheses = payload.get("hypotheses")
    if not isinstance(hypotheses, list) or not 1 <= len(hypotheses) <= count:
        raise ValueError(f"Expected 1 to {count} hypotheses")
    ids = set()
    for item in hypotheses:
        required(item, HYPOTHESIS_FIELDS, "Hypothesis")
        key = item["id"]
        if not isinstance(key, str) or not key.strip() or key in ids:
            raise ValueError("Hypotheses require unique nonempty IDs")
        ids.add(key)
        if not finite(item["estimated_gpu_hours"]) or item["estimated_gpu_hours"] < 0:
            raise ValueError("Invalid hypothesis compute estimate")
        for field in ("success_criteria", "kill_criteria"):
            criterion = item[field]
            required(criterion, {"metric", "operator", "threshold"}, field)
            if criterion["operator"] not in {">=", "<=", ">", "<"} or not finite(criterion["threshold"]):
                raise ValueError(f"Invalid numeric pilot criterion {field}")
            if not isinstance(criterion["metric"], str) or not criterion["metric"].strip():
                raise ValueError(f"Missing pilot metric in {field}")
    return hypotheses


def validate_screen(screen, hypotheses, max_selected):
    required(screen, {"selected", "rejected", "novelty"}, "Screening")
    known = {h["id"] for h in hypotheses}
    selected = screen["selected"]
    if not isinstance(selected, list) or len(selected) > max_selected:
        raise ValueError("Invalid pilot shortlist")
    rejected = []
    for item in screen["rejected"]:
        required(item, {"id", "reason"}, "Hypothesis rejection")
        if not item["reason"]:
            raise ValueError("Hypothesis rejection requires rationale")
        rejected.append(item["id"])
    covered = selected + rejected
    if set(covered) != known or len(covered) != len(known):
        raise ValueError("Screening must account for each hypothesis once")
    return screen


def validate_experiment(item, known_ids):
    required(item, EXPERIMENT_FIELDS, "Experiment")
    if item["hypothesis_id"] not in known_ids:
        raise ValueError("Experiment references an unknown hypothesis")
    if not isinstance(item["experiment_id"], str) or not item["experiment_id"].strip():
        raise ValueError("Experiment requires an ID")
    if item["priority"] not in {"P0", "P1", "P2", "P3"}:
        raise ValueError("Experiment priority must be P0 through P3")
    if not finite(item["estimated_gpu_hours"]) or item["estimated_gpu_hours"] < 0:
        raise ValueError("Experiment requires a nonnegative compute estimate")
    if not isinstance(item["minimum_viable_configuration"], dict):
        raise ValueError("Experiment configuration must be a mapping")
    if type(item["num_seeds"]) is not int or item["num_seeds"] < 1:
        raise ValueError("Experiment requires a positive seed count")
    if item["minimum_viable_configuration"].get("deterministic") is True and item["num_seeds"] > 1:
        if not item["minimum_viable_configuration"].get("investigate_nondeterminism"):
            raise ValueError("Deterministic repetitions require a nondeterminism investigation")
    for field in ("seed_count_justification", "model_selection_justification",
                  "why_this_experiment_is_worth_running"):
        if not isinstance(item[field], str) or not item[field].strip():
            raise ValueError(f"Experiment requires {field}")
    for field in ("models", "datasets"):
        if not isinstance(item[field], list) or not item[field]:
            raise ValueError(f"Experiment requires a nonempty {field} list")
    if len(item["datasets"]) > 1 and not item.get("dataset_selection_justification"):
        raise ValueError("Dataset expansion requires a justification")
    return item


def pilot_decision(hypothesis, result):
    if result["status"] != "succeeded":
        if result["status"] in {"deferred", "budget_blocked"}:
            return "DEFER"
        if result["status"] in {"blocked", "cancelled", "interrupted"}:
            return "INCONCLUSIVE"
        return "RETRY"
    metrics = result["metrics"]
    comparators = {">=": lambda x, y: x >= y, "<=": lambda x, y: x <= y,
                   ">": lambda x, y: x > y, "<": lambda x, y: x < y}

    def meets(criteria):
        value = metrics.get(criteria["metric"])
        return finite(value) and comparators[criteria["operator"]](value, criteria["threshold"])

    promote, kill = (meets(hypothesis[key]) for key in ("success_criteria", "kill_criteria"))
    if promote == kill:
        return "INCONCLUSIVE"
    return "PROMOTE" if promote else "KILL"


def validate_supervision(data, hypotheses, evidence):
    required(data, SUPERVISOR_FIELDS, "Supervisor response")
    if data["decision"] not in DECISIONS or not data["decision_rationale"]:
        raise ValueError("Invalid supervisor decision or rationale")
    if data["current_claim_strength"] not in CLAIM_STRENGTHS:
        raise ValueError("Unknown supervisor claim strength")
    if not finite(data["estimated_gpu_hours"]) or data["estimated_gpu_hours"] < 0:
        raise ValueError("Invalid supervisor compute estimate")
    known = {h["id"] for h in hypotheses}
    experiment_ids = set()
    for item in data["recommended_experiments"]:
        validate_experiment(item, known)
        if item["experiment_id"] in experiment_ids:
            raise ValueError("Duplicate experiment in supervisor round")
        experiment_ids.add(item["experiment_id"])
    evidence_by_id = {job["id"]: job for job in evidence}
    for claim in data.get("claims", []):
        required(claim, {"statement", "scope", "status", "evidence_ids"}, "Claim")
        if claim["status"] not in CLAIM_STRENGTHS or not claim["scope"] or not claim["statement"]:
            raise ValueError("Invalid claim strength, statement or scope")
        refs = claim["evidence_ids"]
        if not isinstance(refs, list) or any(ref not in evidence_by_id for ref in refs):
            raise ValueError("Claim references unavailable evidence")
        measured = [evidence_by_id[ref] for ref in refs if evidence_by_id[ref]["status"] == "succeeded"]
        if claim["status"] not in {"NOT_TESTED", "INCONCLUSIVE"} and not measured:
            raise ValueError("Claim requires successful experimental evidence")
        if claim["status"] == "CONFIRMED_WITHIN_SCOPE" and not any(
            job.get("rigor") == "confirmation" for job in measured
        ):
            raise ValueError("A confirmed claim requires evidence from a confirmation experiment")
    return data


def shortlist(data, policy, remaining_gpu_hours):
    ranked = sorted(data["recommended_experiments"], key=lambda row: row["priority"])
    selected = []
    backlog = list(data["optional_experiments_backlog"])
    left = remaining_gpu_hours
    for item in ranked:
        optional = (item["priority"] == "P3" or
                    (item["priority"] == "P2" and not policy["allow_confirmation_backlog"]))
        if optional or item["estimated_gpu_hours"] > left or len(selected) >= policy["preferred_experiment_groups_per_round"]:
            reason = "optional" if optional else "compute or round capacity"
            backlog.append(dict(item, deferred_reason=reason))
            continue
        selected.append(item)
        left -= item["estimated_gpu_hours"]
    return selected, backlog
