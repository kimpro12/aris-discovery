"""Load configuration with explicit bounds for executable controls."""

import json
import math
from importlib.resources import files
from pathlib import Path

import yaml


ROLES = ("researcher", "executor", "code_auditor", "scientific_supervisor")


def defaults():
    return yaml.safe_load(files("discovery").joinpath("defaults.yaml").read_text())


def merge(base, override, prefix=""):
    if not isinstance(override, dict):
        raise ValueError(f"{prefix or 'config'} must be a mapping")
    for key, value in override.items():
        field = f"{prefix}.{key}" if prefix else key
        if key not in base:
            if prefix in {f"models.{role}" for role in ROLES}:
                base[key] = value
                continue
            raise ValueError(f"Unknown configuration key {field}")
        default = base[key]
        if isinstance(default, dict):
            merge(default, value, field)
        else:
            base[key] = value
    return base


def number(value, field, *, lower=0, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    if not math.isfinite(value) or value < lower or (integer and type(value) is not int):
        raise ValueError(f"{field} must be finite and at least {lower}")
    return value


def load(path):
    config = merge(defaults(), yaml.safe_load(Path(path).read_text()) or {})
    for section, fields in defaults().items():
        for key, example in fields.items():
            value = config[section][key]
            field = f"{section}.{key}"
            if field in {"code_audit.auditor_count", "code_audit.pilot_auditor_count"}:
                if value != "adaptive" and (type(value) is not int or not 1 <= value <= 5):
                    raise ValueError(f"{field} must be adaptive or 1 through 5")
            elif type(example) in (int, float):
                zero_allowed = key.startswith(("max_total", "max_hypothesis", "max_round_gpu", "equivalence_", "min_free_disk", "target_free_disk", "min_estimated_gpu_hours", "max_high_blocking_cycles"))
                number(value, field, lower=0 if zero_allowed else 1, integer=type(example) is int)
            elif type(value) is not type(example):
                raise ValueError(f"{field} must be {type(example).__name__}")
            elif isinstance(value, str) and not value.strip():
                raise ValueError(f"{field} is empty")
    if config["execution"]["backend"] != "local":
        raise ValueError("Only the local Linux execution backend is implemented")
    gpu_ids = config["execution"]["gpu_ids"]
    if any(type(gpu) is not int or gpu < 0 for gpu in gpu_ids) or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("execution.gpu_ids must contain distinct nonnegative integers")
    if config["execution"]["default_timeout_seconds"] > config["execution"]["max_job_timeout_seconds"]:
        raise ValueError("default_timeout_seconds exceeds max_job_timeout_seconds")
    if config["research_loop"]["human_checkpoint"] not in {"after_each_round", "never"}:
        raise ValueError("human_checkpoint must be after_each_round or never")
    if config["input"]["synthesis_fan_in"] < 2 or config["input"]["chunk_chars"] < 256:
        raise ValueError("synthesis_fan_in must be >= 2 and chunk_chars >= 256")
    mon = config["monitoring"]
    if not (1 <= mon["disk_warn_pct"] <= mon["disk_critical_pct"] <= 100):
        raise ValueError("Require 1 <= monitoring.disk_warn_pct <= monitoring.disk_critical_pct <= 100")
    if not (1 <= mon["ram_warn_pct"] <= 100 and 1 <= mon["vram_warn_pct"] <= 100):
        raise ValueError("monitoring.ram_warn_pct and monitoring.vram_warn_pct must be between 1 and 100")
    h = config["hypotheses"]
    if not 1 <= h["primary_research_directions"] <= h["pilot_candidates"] <= h["initial_candidates"]:
        raise ValueError("Require 1 <= primary_research_directions <= pilot_candidates <= initial_candidates")
    for role, spec in config["models"].items():
        allowed = {"mock", "manual", "antigravity", "openai", "openai_responses"}
        if spec["provider"] not in allowed or not isinstance(spec["model"], str) or not spec["model"].strip():
            raise ValueError(f"Invalid model route {role}")
    modes = {spec["provider"] for spec in config["models"].values()}
    if "mock" in modes and modes != {"mock"}:
        raise ValueError("Mock routes require a fully mock campaign")
    audit = config["models"]["code_auditor"]
    if modes != {"mock"} and (audit["provider"] != "antigravity" or not audit["model"].startswith("gemini-4-neon-")):
        raise ValueError("Live code audits require Antigravity with an explicit Gemini 4 Neon model")
    if modes == {"mock"} and gpu_ids:
        raise ValueError("Mock campaigns require execution.gpu_ids: []")
    json.dumps(config, allow_nan=False)
    return config
