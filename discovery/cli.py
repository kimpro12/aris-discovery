"""Command-line entry point for a discovery campaign."""

import argparse
import json
import os
import shutil
import sys
import time
from importlib.resources import files
from pathlib import Path

from .campaign import Campaign, CampaignPaused
from .config import load
from .engineering import detect_hardware
from .monitor import cleanup_disk, collect_health, format_health_summary, record_health
from .providers import ProviderPending
from .report import report
from .state import atomic_write, ownership, read


def _parser():
    parser = argparse.ArgumentParser(prog="research")
    parser.add_argument("--config", default="input/research_config.yaml", type=Path)
    parser.add_argument("--state-dir", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="Create configuration and an empty notes directory")
    init.add_argument("--mock", action="store_true", help="Use CPU-only deterministic fixtures")
    for name in ("doctor", "validate", "run", "status", "approve", "pause", "resume", "report"):
        commands.add_parser(name)
    monitor = commands.add_parser("monitor", help="Check disk, RAM, GPU VRAM, OOM logs, and stalled jobs")
    monitor.add_argument("--watch", action="store_true", help="Continuously check on the configured interval (default 20 min)")
    monitor.add_argument("--interval", type=int, help="Override watch interval in seconds")
    monitor.add_argument("--cleanup", action="store_true", help="Run safe disk cache cleanup if disk is high/low")
    monitor.add_argument("--fail-on-critical", action="store_true", help="Exit nonzero when status is CRITICAL")
    stop = commands.add_parser("stop", help="Stop the campaign and cancel its active jobs")
    stop.add_argument("--job", help="Cancel only this owned job")
    return parser


def _init(path, mock):
    if path.exists():
        raise ValueError(f"Configuration already exists at {path}")
    text = files("discovery").joinpath("defaults.yaml").read_text()
    if mock:
        text = (text.replace("provider: antigravity", "provider: mock")
                .replace("provider: manual", "provider: mock")
                .replace("gpu_ids: [0]", "gpu_ids: []")
                .replace("human_checkpoint: after_each_round", "human_checkpoint: never"))
    atomic_write(path, text)
    (path.parent / "paper_notes").mkdir(exist_ok=True)
    print(path)


def _json(value):
    print(json.dumps(value, indent=2, ensure_ascii=False))


def _doctor(config):
    hardware = detect_hardware()
    backend = config["execution"].get("backend", "local")
    available = {gpu["index"] for gpu in hardware["gpus"]}
    active = config["execution"]["gpu_ids"]
    routes = {}
    for role, spec in config["models"].items():
        provider = spec["provider"]
        routes[role] = {"provider": provider, "model": spec["model"]}
        if provider in {"openai", "openai_responses"}:
            routes[role]["api_key_present"] = bool(os.environ.get(spec.get("key_env", "OPENAI_API_KEY")))
        if provider == "antigravity":
            routes[role]["cli_present"] = bool(shutil.which(spec.get("binary", "agy")))
    out = {
        "backend": backend,
        "hardware": hardware,
        "unavailable_gpu_ids": [] if backend in {"colab", "hybrid"} else sorted(set(active) - available),
        "models": routes,
        "live_authentication_checked": False,
    }
    if backend in {"colab", "hybrid"}:
        colab_cfg = config.get("colab", {})
        out["colab"] = {
            "cli_present": bool(shutil.which(colab_cfg.get("binary", "colab"))),
            "auth": colab_cfg.get("auth", "adc"),
            "accelerators": colab_cfg.get("accelerators", []),
            "default_accelerator": colab_cfg.get("default_accelerator", "auto"),
        }
    storage_cfg = config.get("storage", {})
    if storage_cfg.get("enabled"):
        out["storage"] = {
            "provider": storage_cfg.get("provider"),
            "private": storage_cfg.get("private", True),
            "hf_repo_id": storage_cfg.get("hf_repo_id") or "(auto)",
            "token_present": bool(os.environ.get(storage_cfg.get("token_env", "HF_TOKEN"))),
        }
    _json(out)


def _handle(args):
    path = args.config.resolve()
    command = args.command
    if command == "init":
        _init(path, args.mock)
        return 0
    config = load(path)
    if command == "doctor":
        _doctor(config)
        return 0
    if command == "validate":
        note_dir = path.parent / config["input"]["paper_notes_dir"]
        if not any(file.is_file() for file in note_dir.rglob("*.md")):
            raise ValueError(f"No Markdown notes found under {note_dir}")
        print("Configuration and notes path are valid.")
        return 0

    campaign = Campaign(config, path, args.state_dir or path.parent / ".research")
    output = path.parent / config["output"]["directory"]
    if command == "status":
        state = campaign.state()
        _json({"phase": state["phase"], "stop_reason": state["stop_reason"],
               "hypotheses": len(state["hypotheses"]), "pilot_results": len(state["pilot_results"]),
               "rounds": len(state["rounds"]), "controls": campaign.controls(),
               "health": read(campaign.root / "health" / "latest.json"),
               "execution": campaign.runner.status()})
    elif command == "monitor":
        settings = dict(config.get("monitoring", {}))
        interval = args.interval or settings.get("interval_seconds", 1200)

        def _check():
            runner_status = campaign.runner.status()
            snap = collect_health(
                campaign.root,
                gpu_ids=config["execution"]["gpu_ids"],
                settings=settings,
                runner_status=runner_status,
            )
            needs_cleanup = args.cleanup or (
                settings.get("auto_cleanup_disk", True)
                and any(a["code"] in {"DISK_WARNING", "DISK_CRITICAL", "DISK_FULL_ERROR"} for a in snap["alerts"])
            )
            if needs_cleanup:
                actions = cleanup_disk(
                    campaign.root,
                    runner_status=runner_status,
                    target_free_gb=float(settings.get("target_free_disk_gb", 12)),
                    storage=campaign.storage,
                )
                if actions:
                    snap = collect_health(
                        campaign.root,
                        gpu_ids=config["execution"]["gpu_ids"],
                        settings=settings,
                        runner_status=runner_status,
                        remediation_actions=actions,
                    )
            record_health(campaign.root, snap)
            return snap

        if args.watch:
            while True:
                print(format_health_summary(_check()), flush=True)
                time.sleep(max(1, int(interval)))
        snapshot = _check()
        _json(snapshot)
        if args.fail_on_critical and snapshot["status"] == "CRITICAL":
            return 2
    elif command == "approve":
        with ownership(campaign.root):
            state = campaign.state()
            if not state["rounds"] or not state["rounds"][-1].get("executed"):
                raise ValueError("There is no completed research round to approve")
            number = state["rounds"][-1]["number"]
            campaign.controls(approved_round=number)
            print(f"Approved round {number}.")
    elif command == "pause":
        campaign.controls(paused=True)
        print("Pause requested. The current owned job can finish.")
    elif command == "stop":
        if args.job:
            campaign.runner.cancel(args.job)
            print(f"Cancellation requested for {args.job}.")
        else:
            campaign.controls(stopped=True, paused=True)
            campaign.runner.stop()
            print("Emergency stop requested for all jobs owned by this campaign.")
    elif command == "report":
        with ownership(campaign.root):
            print(report(campaign.root, output, campaign.state(), path, campaign.runner.status()))
    elif command in {"run", "resume"}:
        if command == "resume":
            with ownership(campaign.root):
                if campaign.controls().get("stopped"):
                    raise ValueError("This campaign is emergency-stopped. Use a new state directory.")
                campaign.controls(paused=False)
        try:
            state = campaign.run()
        except (CampaignPaused, ProviderPending) as signal:
            print(str(signal))
            print(report(campaign.root, output, campaign.state(), path, campaign.runner.status()))
            return 0
        print(f"Campaign stage {state['phase']}.")
        if state["stop_reason"]:
            print(state["stop_reason"])
        print(report(campaign.root, output, state, path, campaign.runner.status()))
    return 0


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        return _handle(args)
    except (KeyError, TypeError, ValueError, RuntimeError, OSError) as error:
        print(f"research: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
