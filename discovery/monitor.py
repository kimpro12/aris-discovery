"""Periodic host, GPU, disk, and OOM health monitoring for long-running campaigns."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from .state import atomic_write, write

OOM_PATTERNS = (
    re.compile(r"CUDA out of memory", re.IGNORECASE),
    re.compile(r"torch\.(?:cuda\.)?OutOfMemoryError", re.IGNORECASE),
    re.compile(r"\bOutOfMemoryError\b"),
    re.compile(r"CUBLAS_STATUS_ALLOC_FAILED", re.IGNORECASE),
    re.compile(r"HIP out of memory", re.IGNORECASE),
    re.compile(r"Cannot allocate memory", re.IGNORECASE),
    re.compile(r"\b(?:Killed|SIGKILL)\b"),
    re.compile(r"exit(?:ed with)? code (?:-9|137)\b", re.IGNORECASE),
)
DISK_FULL_PATTERNS = (
    re.compile(r"No space left on device", re.IGNORECASE),
    re.compile(r"\bENOSPC\b"),
    re.compile(r"Errno 28\b"),
)
_LOG_TAIL_BYTES = 65536


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _dir_size_gb(path: Path, max_entries: int = 50000) -> float | None:
    if not path.exists():
        return None
    total = 0
    seen = 0
    try:
        for root_dir, _, files in os.walk(path):
            for name in files:
                seen += 1
                if seen > max_entries:
                    return round(total / (1024 ** 3), 2)
                try:
                    total += (Path(root_dir) / name).lstat().st_size
                except OSError:
                    continue
    except OSError:
        return None
    return round(total / (1024 ** 3), 2)


def _disk_stats(root: Path) -> tuple[list[dict], float | None]:
    hf_env = os.environ.get("HF_HOME") or os.environ.get("HF_HUB_CACHE")
    hf_path = Path(hf_env).expanduser() if hf_env else Path.home() / ".cache" / "huggingface"
    candidates = [root, Path("/"), hf_path]
    seen_devs = set()
    disks = []
    for raw_path in candidates:
        target = raw_path
        while not target.exists() and target != target.parent:
            target = target.parent
        try:
            dev = os.stat(target).st_dev
            if dev in seen_devs:
                continue
            seen_devs.add(dev)
            usage = shutil.disk_usage(target)
        except OSError:
            continue
        used_pct = round(100.0 * usage.used / usage.total, 1) if usage.total else 0.0
        disks.append({
            "path": str(target),
            "total_gb": round(usage.total / (1024 ** 3), 2),
            "used_gb": round(usage.used / (1024 ** 3), 2),
            "free_gb": round(usage.free / (1024 ** 3), 2),
            "used_pct": used_pct,
        })
    return disks, _dir_size_gb(hf_path)


def _ram_stats() -> dict:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return {}
    values = {}
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                num = parts[1].strip().split()[0]
                if num.isdigit():
                    values[parts[0].strip()] = int(num)
    except OSError:
        return {}
    total_kb = values.get("MemTotal", 0)
    avail_kb = values.get("MemAvailable", values.get("MemFree", 0))
    if not total_kb:
        return {}
    used_kb = max(0, total_kb - avail_kb)
    return {
        "total_mb": total_kb // 1024,
        "available_mb": avail_kb // 1024,
        "used_pct": round(100.0 * used_kb / total_kb, 1),
    }


def _gpu_stats(gpu_ids: list[int] | None = None) -> list[dict]:
    if not shutil.which("nvidia-smi"):
        return []
    query = "index,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw"
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    wanted = set(gpu_ids) if gpu_ids else None
    gpus = []
    for line in proc.stdout.splitlines():
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 8 or not cols[0].isdigit():
            continue
        idx = int(cols[0])
        if wanted is not None and idx not in wanted:
            continue
        def _num(val: str) -> float | None:
            try:
                return float(val)
            except ValueError:
                return None
        mem_used = _num(cols[4]) or 0.0
        mem_total = _num(cols[5]) or 0.0
        gpus.append({
            "index": idx,
            "name": cols[1],
            "gpu_util_pct": _num(cols[2]),
            "mem_util_pct": _num(cols[3]),
            "vram_used_mb": round(mem_used, 1),
            "vram_total_mb": round(mem_total, 1),
            "vram_used_pct": round(100.0 * mem_used / mem_total, 1) if mem_total > 0 else 0.0,
            "temp_c": _num(cols[6]),
            "power_w": _num(cols[7]),
        })
    return gpus


def _read_tail(path: Path, max_bytes: int = _LOG_TAIL_BYTES) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
            return fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def _scan_job_logs(root: Path, runner_status: dict | None, gpus: list[dict], stall_minutes: float) -> tuple[list[dict], list[dict], list[dict]]:
    oom_hits = []
    disk_hits = []
    stalled = []
    jobs_dir = root / "execution" / "jobs"
    jobs = (runner_status or {}).get("jobs", [])
    recent_jobs = jobs[-12:] if jobs else []
    gpu_by_idx = {g["index"]: g for g in gpus}
    now = time.time()

    for job in recent_jobs:
        job_id = job.get("id", "unknown")
        job_dir = Path(job.get("job_dir") or (jobs_dir / job_id))
        if not job_dir.is_dir():
            continue
        latest_mtime = None
        for log_name in ("output.log", "worker.log"):
            log_path = job_dir / log_name
            if not log_path.is_file():
                continue
            try:
                mtime = log_path.stat().st_mtime
                latest_mtime = mtime if latest_mtime is None else max(latest_mtime, mtime)
            except OSError:
                pass
            tail = _read_tail(log_path)
            if not tail:
                continue
            for pat in OOM_PATTERNS:
                m = pat.search(tail)
                if m:
                    oom_hits.append({"job_id": job_id, "log": log_name, "pattern": m.group(0), "status": job.get("status")})
                    break
            for pat in DISK_FULL_PATTERNS:
                m = pat.search(tail)
                if m:
                    disk_hits.append({"job_id": job_id, "log": log_name, "pattern": m.group(0), "status": job.get("status")})
                    break
        if job.get("status") in {"starting", "running"} and latest_mtime is not None:
            idle_min = (now - latest_mtime) / 60.0
            all_zero_gpu = bool(gpu_by_idx) and all((g.get("gpu_util_pct") or 0.0) == 0.0 for g in gpu_by_idx.values())
            if idle_min >= stall_minutes and (all_zero_gpu or not gpu_by_idx):
                stalled.append({"job_id": job_id, "idle_minutes": round(idle_min, 1)})
    return oom_hits, disk_hits, stalled


def collect_health(
    root: Path,
    *,
    gpu_ids: list[int] | None = None,
    settings: dict | None = None,
    runner_status: dict | None = None,
) -> dict:
    """Inspect disk, RAM, GPU VRAM/util, job OOM/ENOSPC signatures, and stalled jobs."""
    cfg = settings or {}
    disk_warn_pct = cfg.get("disk_warn_pct", 85)
    disk_critical_pct = cfg.get("disk_critical_pct", 92)
    min_free_disk_gb = cfg.get("min_free_disk_gb", 5)
    ram_warn_pct = cfg.get("ram_warn_pct", 90)
    vram_warn_pct = cfg.get("vram_warn_pct", 95)
    stall_minutes = cfg.get("stall_minutes", 20)

    root = Path(root)
    disks, hf_cache_gb = _disk_stats(root)
    ram = _ram_stats()
    gpus = _gpu_stats(gpu_ids)
    oom_hits, disk_hits, stalled = _scan_job_logs(root, runner_status, gpus, stall_minutes)

    alerts = []
    for d in disks:
        if d["free_gb"] < min_free_disk_gb or d["used_pct"] >= disk_critical_pct:
            alerts.append({
                "severity": "CRITICAL",
                "code": "DISK_CRITICAL",
                "message": f"Disk {d['path']} critically full: {d['used_pct']}% used ({d['free_gb']} GB free).",
                "remediation": "Free disk immediately (prune unused HuggingFace cache models or old job artifacts) before resuming.",
            })
        elif d["used_pct"] >= disk_warn_pct:
            alerts.append({
                "severity": "WARNING",
                "code": "DISK_WARNING",
                "message": f"Disk {d['path']} high usage: {d['used_pct']}% used ({d['free_gb']} GB free, HF cache={hf_cache_gb} GB).",
                "remediation": "Monitor HuggingFace model cache and prune unused checkpoints if free space keeps dropping.",
            })

    if ram and ram.get("used_pct", 0) >= ram_warn_pct:
        alerts.append({
            "severity": "WARNING",
            "code": "RAM_HIGH",
            "message": f"Host RAM usage high: {ram['used_pct']}% ({ram['available_mb']} MB available).",
            "remediation": "Check for memory leaks or oversized dataset caches; reduce DataLoader workers or batch size.",
        })

    for g in gpus:
        if g["vram_used_pct"] >= vram_warn_pct:
            alerts.append({
                "severity": "WARNING",
                "code": "VRAM_HIGH",
                "message": f"GPU {g['index']} ({g['name']}) VRAM near capacity: {g['vram_used_mb']}/{g['vram_total_mb']} MB ({g['vram_used_pct']}%).",
                "remediation": "Reduce batch size, shorten prompt/context batching, or clear cached activations to avoid CUDA OOM.",
            })

    for hit in oom_hits:
        alerts.append({
            "severity": "CRITICAL",
            "code": "OOM_DETECTED",
            "message": f"OOM signature ({hit['pattern']}) in job {hit['job_id']} ({hit['log']}, status={hit['status']}).",
            "remediation": "Lower batch size / model precision (bf16/int8) or free GPU/host memory before retrying.",
        })

    for hit in disk_hits:
        alerts.append({
            "severity": "CRITICAL",
            "code": "DISK_FULL_ERROR",
            "message": f"Disk-full error ({hit['pattern']}) in job {hit['job_id']} ({hit['log']}).",
            "remediation": "Clean unused HuggingFace cache / temporary artifacts immediately.",
        })

    for item in stalled:
        alerts.append({
            "severity": "WARNING",
            "code": "JOB_STALLED",
            "message": f"Active job {item['job_id']} had no log updates for {item['idle_minutes']} min with 0% GPU util.",
            "remediation": "Inspect job logs/process tree; cancel hung job with `research stop --job ID` if stuck.",
        })

    if any(a["severity"] == "CRITICAL" for a in alerts):
        status = "CRITICAL"
    elif alerts:
        status = "WARNING"
    else:
        status = "OK"

    return {
        "timestamp": _now_iso(),
        "status": status,
        "disks": disks,
        "hf_cache_gb": hf_cache_gb,
        "ram": ram,
        "gpus": gpus,
        "oom_hits": oom_hits,
        "disk_full_hits": disk_hits,
        "stalled_jobs": stalled,
        "alerts": alerts,
    }


def record_health(root: Path, snapshot: dict) -> Path:
    health_dir = Path(root) / "health"
    health_dir.mkdir(parents=True, exist_ok=True)
    latest = health_dir / "latest.json"
    write(latest, snapshot)
    history = health_dir / "history.jsonl"
    with history.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(snapshot, ensure_ascii=False, sort_keys=True) + "\n")
    return latest


def format_health_summary(snapshot: dict) -> str:
    disks = ", ".join(f"{d['path']}={d['used_pct']}%({d['free_gb']}GB free)" for d in snapshot.get("disks", []))
    ram = snapshot.get("ram") or {}
    ram_str = f"ram={ram['used_pct']}%" if "used_pct" in ram else "ram=n/a"
    gpus = ", ".join(
        f"gpu{g['index']}={g['gpu_util_pct']}% vram={g['vram_used_mb']:.0f}/{g['vram_total_mb']:.0f}MB"
        for g in snapshot.get("gpus", [])
    ) or "gpu=none"
    lines = [
        f"[monitor {snapshot['timestamp']} status={snapshot['status']}] "
        f"disk=[{disks}] hf_cache={snapshot.get('hf_cache_gb')}GB {ram_str} {gpus} alerts={len(snapshot.get('alerts', []))}"
    ]
    for alert in snapshot.get("alerts", []):
        lines.append(f"  [{alert['severity']} {alert['code']}] {alert['message']} -> {alert['remediation']}")
    return "\n".join(lines)


class CampaignMonitor:
    """Background periodic monitor (default every 20 minutes) for OOM, VRAM, RAM, and disk health."""

    def __init__(
        self,
        root: Path,
        *,
        gpu_ids: list[int] | None = None,
        settings: dict | None = None,
        runner=None,
        on_critical_disk=None,
        stream=None,
    ):
        self.root = Path(root)
        self.gpu_ids = gpu_ids
        self.settings = dict(settings or {})
        self.runner = runner
        self.on_critical_disk = on_critical_disk
        self.stream = stream if stream is not None else sys.stderr
        self.enabled = bool(self.settings.get("enabled", True))
        self.interval_seconds = max(1, int(self.settings.get("interval_seconds", 1200)))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def check_once(self) -> dict:
        runner_status = None
        if self.runner is not None:
            try:
                runner_status = self.runner.status()
            except Exception:
                runner_status = None
        snapshot = collect_health(
            self.root,
            gpu_ids=self.gpu_ids,
            settings=self.settings,
            runner_status=runner_status,
        )
        record_health(self.root, snapshot)
        try:
            print(format_health_summary(snapshot), file=self.stream, flush=True)
        except Exception:
            pass
        if (
            self.settings.get("auto_pause_on_critical_disk", True)
            and self.on_critical_disk is not None
            and any(a["code"] in {"DISK_CRITICAL", "DISK_FULL_ERROR"} for a in snapshot["alerts"])
        ):
            try:
                self.on_critical_disk(snapshot)
            except Exception:
                pass
        return snapshot

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.check_once()
            self._stop.wait(self.interval_seconds)

    def __enter__(self) -> "CampaignMonitor":
        if self.enabled:
            self._thread = threading.Thread(target=self._loop, name="discovery-health-monitor", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=5)
            self._thread = None
