"""Budgeted Linux execution with independently supervised, campaign-owned jobs."""

import contextlib
import ctypes
import errno
import hashlib
import json
import math
import os
import re
import signal
import sqlite3
import stat
import subprocess
import sys
import time
import uuid
from pathlib import Path


class ExecutionError(RuntimeError):
    """An invalid or unaffordable job was refused before launch."""


class BudgetExceeded(ExecutionError):
    """The job's worst-case reservation exceeds an active GPU-hour cap."""


_ACTIVE = ("starting", "running")
_POLL_SECONDS = 0.10
_PR_SET_CHILD_SUBREAPER = 36
_RESERVATION_MARGIN = 2 * _POLL_SECONDS
_INTERIM_RESULT_MAX_BYTES = 1024 * 1024
_FINAL_RESULT_MAX_BYTES = 32 * 1024 * 1024
_RECIPE_ENV = ("PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "VIRTUAL_ENV",
               "LD_LIBRARY_PATH", "CUDA_HOME", "XDG_CACHE_HOME", "HF_HOME", "HF_HUB_CACHE",
               "HF_DATASETS_CACHE", "TRANSFORMERS_CACHE", "TORCH_HOME", "OMP_NUM_THREADS",
               "MKL_NUM_THREADS", "PYTHONUTF8", "PYTORCH_CUDA_ALLOC_CONF",
               "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "TOKENIZERS_PARALLELISM")
_OWNER_ENV = "RESEARCH_JOB_OWNER"
_JOB_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}\Z")


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _positive(value, name):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or value <= 0):
        raise ExecutionError(f"{name} must be a positive finite number")
    return value


def _gpu_ids(value):
    if (not isinstance(value, (list, tuple))
            or any(type(gpu) is not int or gpu < 0 for gpu in value)
            or len(set(value)) != len(value)):
        raise ExecutionError("gpu_ids must contain distinct, nonnegative integer IDs")
    return list(value)


def _boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def _process_identity(pid):
    if not pid:
        return None
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None


def _has_owner(pid, token):
    try:
        entries = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        return f"{_OWNER_ENV}={token}".encode() in entries
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return False


def _kill_owned_descendants(token):
    """Catch inherited-token children that started a new process group."""
    signalled = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        pid = int(entry.name)
        try:
            if _has_owner(pid, token):
                fd = os.pidfd_open(pid)
                try:
                    if _has_owner(pid, token):
                        signal.pidfd_send_signal(fd, signal.SIGKILL)
                        signalled.append(pid)
                finally:
                    os.close(fd)
        except (ProcessLookupError, PermissionError):
            continue
    return signalled


def _adopt_orphans():
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


def _clean_adopted_children():
    worker_pid = os.getpid()
    children = Path(f"/proc/{worker_pid}/task/{worker_pid}/children")
    while True:
        try:
            pids = [int(item) for item in children.read_text().split()]
        except FileNotFoundError:
            pids = []
            for entry in Path("/proc").iterdir():
                if entry.name.isdecimal():
                    with contextlib.suppress(FileNotFoundError, ProcessLookupError, PermissionError):
                        info = (entry / "stat").read_text().rsplit(")", 1)[1].split()
                        if int(info[1]) == worker_pid:
                            pids.append(int(entry.name))
        if not pids:
            return
        for pid in pids:
            with contextlib.suppress(ProcessLookupError):
                fd = os.pidfd_open(pid)
                try:
                    signal.pidfd_send_signal(fd, signal.SIGKILL)
                finally:
                    os.close(fd)
            with contextlib.suppress(ChildProcessError):
                os.waitpid(pid, 0)


def _finite_tree(value):
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(map(_finite_tree, value))
    if isinstance(value, dict):
        return all(map(_finite_tree, value.values()))
    return True


def _read_metrics(path, limit=_FINAL_RESULT_MAX_BYTES):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                return None, "Result path must be a regular file"
            if info.st_size > limit:
                return None, "Metrics JSON exceeds its byte limit"
            raw = stream.read(limit + 1)
            if len(raw) > limit:
                return None, "Metrics JSON exceeds its byte limit"
        value = json.loads(raw)
    except OSError as error:
        if error.errno == errno.ELOOP:
            return None, "Result path cannot be a symlink"
        return None, None
    except (ValueError, RecursionError):
        return None, None
    if not isinstance(value, dict):
        return None, None
    try:
        if value.get("unstable") is True or not _finite_tree(value):
            return None, "Result reported instability or contained a non-finite value"
    except RecursionError:
        return None, "Metrics are nested too deeply"
    return value, None


class Runner:
    """Run audited Python recipes. Each job ID represents one immutable attempt."""

    def __init__(self, root, limits):
        if (sys.platform != "linux" or not hasattr(os, "pidfd_open")
                or not hasattr(signal, "pidfd_send_signal")):
            raise ExecutionError("Execution requires Linux with pidfd support")
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.database = self.root / "execution.sqlite3"
        self.boot_id = _boot_id()
        self.gpus = _gpu_ids(limits.get("gpu_ids", []))
        self.parallel = limits.get("max_parallel_jobs", 1)
        if type(self.parallel) is not int or self.parallel < 1:
            raise ExecutionError("max_parallel_jobs must be a positive integer")
        self.max_timeout = _positive(limits.get("max_job_timeout_seconds", 14400), "max_job_timeout_seconds")
        if limits.get("backend", "local") != "local":
            raise ExecutionError("This runner supports owned local jobs only")
        self.caps = {
            "total": limits.get("max_total_gpu_hours", 48),
            "pilot": limits.get("max_total_pilot_gpu_hours", 8),
            "hypothesis": limits.get("max_hypothesis_gpu_hours", 12),
            "round": limits.get("max_round_gpu_hours", 12),
        }
        for name, cap in self.caps.items():
            if type(cap) not in (int, float) or not math.isfinite(cap) or cap < 0:
                raise ExecutionError(f"{name} GPU-hour cap must be finite and nonnegative")
        with contextlib.closing(_connect(self.database)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS controls (
                    name TEXT PRIMARY KEY, value INTEGER NOT NULL
                );
                INSERT OR IGNORE INTO controls VALUES ('stopped', 0);
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    spec TEXT NOT NULL,
                    job_dir TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reserved REAL NOT NULL,
                    billed REAL NOT NULL DEFAULT 0,
                    token TEXT NOT NULL,
                    boot_id TEXT NOT NULL,
                    worker_pid INTEGER,
                    worker_identity TEXT,
                    cancel INTEGER NOT NULL DEFAULT 0,
                    result TEXT
                );
            """)

    def _spec(self, job, source):
        spec = dict(job)
        job_id = spec.get("id")
        if not isinstance(job_id, str) or not _JOB_ID.fullmatch(job_id):
            raise ExecutionError("Invalid execution job ID")
        for field in ("hypothesis_id", "phase"):
            if not isinstance(spec.get(field), str) or not spec[field]:
                raise ExecutionError(f"{field} is required")
        if type(spec.get("round")) is not int or spec["round"] < 0:
            raise ExecutionError("round must be a nonnegative integer")
        if _positive(spec.get("timeout_seconds"), "timeout_seconds") > self.max_timeout:
            raise ExecutionError("timeout_seconds exceeds max_job_timeout_seconds")
        if spec.get("heartbeat_seconds") is not None:
            _positive(spec["heartbeat_seconds"], "heartbeat_seconds")
        spec["gpu_ids"] = _gpu_ids(spec.get("gpu_ids", self.gpus))
        if set(spec["gpu_ids"]) - set(self.gpus):
            raise ExecutionError("Job requested a GPU outside the campaign's configured IDs")
        spec.setdefault("args", [])
        if not isinstance(spec["args"], list) or not all(
            isinstance(arg, str) and "\0" not in arg for arg in spec["args"]
        ):
            raise ExecutionError("args must be an array of strings without NULs")
        predecessor = spec.get("resume_from")
        if predecessor is not None and (
            not isinstance(predecessor, str) or not _JOB_ID.fullmatch(predecessor)
        ):
            raise ExecutionError("resume_from must be an execution job ID")
        source = Path(source).resolve()
        relative_script = spec.get("script")
        if not isinstance(relative_script, str) or not relative_script or Path(relative_script).is_absolute():
            raise ExecutionError("script must be a nonempty relative Python path")
        script = (source / relative_script).resolve()
        if not script.is_relative_to(source) or script.suffix != ".py" or not script.is_file():
            raise ExecutionError("script must select a Python file within the experiment source")
        spec["source"] = str(source)
        spec["script"] = str(script)
        spec["script_sha256"] = hashlib.sha256(script.read_bytes()).hexdigest()
        return spec

    def run(self, job, source):
        spec = self._spec(job, source)
        spec_text = _json(spec)
        job_id = spec["id"]
        worker = None
        self.recover()
        with _transaction(self.database) as db:
            row = db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row:
                if row["spec"] != spec_text:
                    raise ExecutionError(f"Job {job_id} already exists with a different specification")
                if row["result"] is not None:
                    return json.loads(row["result"])
            else:
                worker = self._launch(db, spec, spec_text)
        try:
            while True:
                self.recover()
                with contextlib.closing(_connect(self.database)) as db:
                    result = db.execute("SELECT result FROM jobs WHERE id = ?", (job_id,)).fetchone()[0]
                if result is not None:
                    if worker is not None:
                        with contextlib.suppress(subprocess.TimeoutExpired):
                            worker.wait(timeout=1)
                    return json.loads(result)
                time.sleep(_POLL_SECONDS)
        finally:
            if worker is not None:
                # The worker remains responsible for its job if the client exits.
                worker.poll()

    def _launch(self, db, spec, spec_text):
        if db.execute("SELECT value FROM controls WHERE name='stopped'").fetchone()[0]:
            raise ExecutionError("Emergency stop is set")
        occupied = db.execute("SELECT * FROM jobs WHERE status IN ('starting', 'running')").fetchall()
        if len(occupied) >= self.parallel:
            raise ExecutionError("Parallel job limit reached")
        using = set(spec["gpu_ids"])
        if any(using.intersection(json.loads(row["spec"])["gpu_ids"]) for row in occupied):
            raise ExecutionError("A requested GPU is already reserved by this campaign")

        reserved = len(using) * (spec["timeout_seconds"] + _RESERVATION_MARGIN) / 3600
        totals = _usage(db, spec)
        for scope, cap in self.caps.items():
            if (scope in totals and reserved > 0
                    and totals[scope]["spent"] + totals[scope]["reserved"] + reserved > cap):
                raise BudgetExceeded(f"Job {spec['id']} exceeds the remaining {scope} GPU-hour budget")

        predecessor = spec.get("resume_from")
        if predecessor is not None:
            row = db.execute("SELECT * FROM jobs WHERE id = ?", (predecessor,)).fetchone()
            if (row is None or row["status"] in (*_ACTIVE, "succeeded")
                    or json.loads(row["spec"])["hypothesis_id"] != spec["hypothesis_id"]
                    or not (Path(row["job_dir"]) / "checkpoint").is_dir()):
                raise ExecutionError("resume_from must name a terminal failed attempt with a checkpoint")

        job_dir = self.root / "jobs" / spec["id"]
        job_dir.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex
        db.execute(
            "INSERT INTO jobs (id, spec, job_dir, status, reserved, token, boot_id)"
            " VALUES (?, ?, ?, 'starting', ?, ?, ?)",
            (spec["id"], spec_text, str(job_dir), reserved, token, self.boot_id),
        )
        with (job_dir / "worker.log").open("ab") as log:
            worker = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "_worker",
                 str(self.database), spec["id"], token],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        db.execute("UPDATE jobs SET worker_pid = ?, worker_identity = ? WHERE id = ?",
                   (worker.pid, _process_identity(worker.pid), spec["id"]))
        return worker

    def status(self):
        self.recover()
        with contextlib.closing(_connect(self.database)) as db:
            db.execute("BEGIN")
            stopped = bool(db.execute("SELECT value FROM controls WHERE name='stopped'").fetchone()[0])
            usage = _usage(db)
            return {
                "stopped": stopped,
                "caps_gpu_hours": dict(self.caps),
                "spent_gpu_hours": usage["total"]["spent"],
                "reserved_gpu_hours": usage["total"]["reserved"],
                "remaining_gpu_hours": max(0.0, self.caps["total"] - sum(usage["total"].values())),
                "pilot_spent_gpu_hours": usage["pilot"]["spent"],
                "pilot_reserved_gpu_hours": usage["pilot"]["reserved"],
                "gpu_ids": self.gpus,
                "jobs": [
                    {"id": row["id"], "status": row["status"], "job_dir": row["job_dir"],
                     "reserved_gpu_hours": row["reserved"] if row["status"] in _ACTIVE else 0,
                     "billed_gpu_hours": row["billed"]}
                    for row in db.execute("SELECT * FROM jobs ORDER BY rowid")
                ],
            }

    def cancel(self, job_id):
        with _transaction(self.database) as db:
            row = db.execute(
                "SELECT token, boot_id FROM jobs WHERE id=? AND status IN ('starting', 'running')",
                (job_id,),
            ).fetchone()
            if row:
                db.execute("UPDATE jobs SET cancel=1 WHERE id=?", (job_id,))
        if row and row["boot_id"] == self.boot_id:
            _kill_owned_descendants(row["token"])
        return row is not None

    def stop(self):
        with _transaction(self.database) as db:
            db.execute("UPDATE controls SET value=1 WHERE name='stopped'")
            rows = db.execute(
                "SELECT token, boot_id FROM jobs WHERE status IN ('starting', 'running')"
            ).fetchall()
            db.execute("UPDATE jobs SET cancel=1 WHERE status IN ('starting', 'running')")
        for row in rows:
            if row["boot_id"] == self.boot_id:
                _kill_owned_descendants(row["token"])

    def resume(self):
        with _transaction(self.database) as db:
            db.execute("UPDATE controls SET value=0 WHERE name='stopped'")

    def recover(self):
        with contextlib.closing(_connect(self.database)) as db:
            suspects = db.execute("SELECT * FROM jobs WHERE status IN ('starting', 'running')").fetchall()
        dead = [row for row in suspects if self._lost_worker(row)]
        if not dead:
            return
        with _transaction(self.database) as db:
            for row in dead:
                current = db.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone()
                if current["status"] not in _ACTIVE or not self._lost_worker(current):
                    continue
                if current["boot_id"] == self.boot_id and _kill_owned_descendants(current["token"]):
                    # Keep ownership and reservation until the next reconciliation
                    # sees that the signalled processes have exited.
                    continue
                _finish(db, current, "interrupted", None, 0.0, current["reserved"],
                        "Job worker was lost; reservation charged conservatively")

    def _lost_worker(self, row):
        return (row["boot_id"] != self.boot_id or not row["worker_identity"]
                or _process_identity(row["worker_pid"]) != row["worker_identity"])


def _connect(path):
    db = sqlite3.connect(path, timeout=5)
    db.row_factory = sqlite3.Row
    return db


@contextlib.contextmanager
def _transaction(path):
    with contextlib.closing(_connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        yield db


def _usage(db, spec=None):
    scopes = ["total", "pilot"]
    if spec is not None:
        scopes += ["hypothesis", "round"]
        if spec["phase"] != "pilot":
            scopes.remove("pilot")
    totals = {scope: {"spent": 0.0, "reserved": 0.0} for scope in scopes}
    for row in db.execute("SELECT spec, status, reserved, billed FROM jobs"):
        existing = json.loads(row["spec"])
        matches = {"total"}
        if existing["phase"] == "pilot":
            matches.add("pilot")
        if spec is not None:
            for field, scope in (("hypothesis_id", "hypothesis"), ("round", "round")):
                if existing[field] == spec[field]:
                    matches.add(scope)
        for scope in matches.intersection(scopes):
            if row["status"] in _ACTIVE:
                totals[scope]["reserved"] += row["reserved"]
            else:
                totals[scope]["spent"] += row["billed"]
    return totals


def _finish(db, row, status, metrics, elapsed, billed, message=None):
    result = {
        "id": row["id"],
        "status": status,
        "metrics": metrics,
        "elapsed_seconds": elapsed,
        "billed_gpu_hours": billed,
        "job_dir": row["job_dir"],
        "message": message,
    }
    db.execute("UPDATE jobs SET status=?, billed=?, result=? WHERE id=?",
               (status, billed, _json(result), row["id"]))


def _monitor(db, row, spec, child, job_dir, started):
    deadline = started + spec["timeout_seconds"]
    heartbeat = spec.get("heartbeat_seconds")
    last_result = None
    result = job_dir / "result.json"
    while True:
        now = time.monotonic()
        if db.execute("SELECT cancel FROM jobs WHERE id=?", (row["id"],)).fetchone()[0]:
            return "cancelled", None
        if now >= deadline:
            return "timeout", None
        with contextlib.suppress(FileNotFoundError):
            metadata = result.stat()
            result_version = (metadata.st_ino, metadata.st_mtime_ns, metadata.st_size)
            if result_version != last_result and metadata.st_size <= _INTERIM_RESULT_MAX_BYTES:
                last_result = result_version
                _, instability = _read_metrics(result, _INTERIM_RESULT_MAX_BYTES)
                if instability:
                    return "unstable", instability
        if os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
            return "exited", None
        if heartbeat:
            try:
                since_beat = time.time() - (job_dir / "heartbeat").stat().st_mtime
            except FileNotFoundError:
                since_beat = now - started
            if since_beat >= heartbeat:
                return "stalled", "Heartbeat expired"
        time.sleep(min(_POLL_SECONDS, max(0, deadline - time.monotonic())))


def _worker(database, job_id, token):
    # Read with a write transaction so the launcher's insertion is committed first.
    with _transaction(database) as db:
        row = db.execute("SELECT * FROM jobs WHERE id=? AND token=?", (job_id, token)).fetchone()
        if row is None or row["worker_pid"] != os.getpid() or row["status"] != "starting":
            return
        if row["cancel"]:
            _finish(db, row, "cancelled", None, 0.0, 0.0)
            return
        db.execute("UPDATE jobs SET status='running' WHERE id=?", (job_id,))
        spec = json.loads(row["spec"])
        previous = None
        if spec.get("resume_from"):
            prior_dir = db.execute("SELECT job_dir FROM jobs WHERE id=?", (spec["resume_from"],)).fetchone()[0]
            previous = str(Path(prior_dir) / "checkpoint")

    job_dir = Path(row["job_dir"])
    checkpoint = job_dir / "checkpoint"
    checkpoint.mkdir(exist_ok=True)
    result_path = job_dir / "result.json"
    env = {
        **{name: os.environ[name] for name in _RECIPE_ENV if name in os.environ},
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, spec["gpu_ids"])),
        "PYTHONDONTWRITEBYTECODE": "1",
        "RESEARCH_RESULT": str(result_path),
        "RESEARCH_HEARTBEAT": str(job_dir / "heartbeat"),
        "RESEARCH_CHECKPOINT": str(checkpoint),
        "RESEARCH_JOB_DIR": str(job_dir),
        "RESEARCH_SOURCE": spec["source"],
        "RESEARCH_RESUME_FROM": previous or "",
        _OWNER_ENV: token,
    }
    started = None
    stopped = None
    metrics = None
    message = None
    try:
        _adopt_orphans()
        if hashlib.sha256(Path(spec["script"]).read_bytes()).hexdigest() != spec["script_sha256"]:
            raise ExecutionError("Execution script changed after reservation")
        with (job_dir / "output.log").open("xb") as log:
            started = time.monotonic()
            child = subprocess.Popen(
                [sys.executable, "-B", "-u", spec["script"], *spec["args"]], cwd=job_dir,
                env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                with contextlib.closing(_connect(database)) as db:
                    status, message = _monitor(db, row, spec, child, job_dir, started)
            finally:
                # Keep the unreaped session leader's PID reserved until the group is killed.
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                _clean_adopted_children()
                _kill_owned_descendants(token)
                stopped = time.monotonic()

        metrics, instability = _read_metrics(result_path)
        if status == "exited":
            if instability:
                status, message = "unstable", instability
            elif child.returncode != 0:
                status, message = "failed", f"Exit status {child.returncode}"
            elif metrics is None:
                status, message = "failed", "Missing or invalid result.json object"
            else:
                status = "succeeded"
    except Exception as exc:
        status, message = "failed", f"{type(exc).__name__}: {exc}"

    elapsed = max(0.0, (stopped or time.monotonic()) - started) if started is not None else 0.0
    with _transaction(database) as db:
        _finish(db, row, status, metrics, elapsed, elapsed * len(spec["gpu_ids"]) / 3600, message)


if __name__ == "__main__" and sys.argv[1:2] == ["_worker"]:
    _worker(Path(sys.argv[2]), sys.argv[3], sys.argv[4])
