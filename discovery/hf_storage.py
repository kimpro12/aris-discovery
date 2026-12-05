"""Private Hugging Face Dataset storage for durable checkpoints and disk overflow."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path


class StorageError(RuntimeError):
    """Raised when private HF storage configuration or upload verification fails."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class HFStorage:
    """Private Hugging Face Dataset repo backing durable checkpoints & overflow offload.

    Privacy invariant: EVERY created repo uses `private=True`, and uploads are refused if
    the target repository is detected as public.
    """

    def __init__(self, settings: dict, *, project_name: str = "campaign", api=None):
        self.settings = dict(settings or {})
        self.enabled = bool(self.settings.get("enabled", False))
        self.token_env = str(self.settings.get("token_env", "HF_TOKEN"))
        self.repo_id = str(self.settings.get("hf_repo_id", "")).strip()
        self.repo_type = "dataset"
        self.prefix = str(self.settings.get("prefix") or project_name).strip("/") or "campaign"
        self._api = api
        self._verified_private = False

    def _token(self) -> str:
        tok = os.environ.get(self.token_env) or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
        if not tok:
            raise StorageError(f"HF storage requires {self.token_env} in environment.")
        return tok

    def _client(self):
        if self._api is not None:
            return self._api
        try:
            from huggingface_hub import HfApi
        except ImportError as exc:
            raise StorageError("Install huggingface-hub to enable HF private storage.") from exc
        self._api = HfApi(token=self._token())
        return self._api

    def ensure_repo(self) -> str:
        """Create or verify that the backing HF dataset repo exists and is strictly PRIVATE."""
        api = self._client()
        if not self.repo_id:
            who = api.whoami()
            username = who.get("name")
            if not username:
                raise StorageError("Could not infer HF username from token; set storage.hf_repo_id explicitly.")
            self.repo_id = f"{username}/aris-discovery-storage"
        if self._verified_private:
            return self.repo_id
        api.create_repo(
            repo_id=self.repo_id,
            repo_type=self.repo_type,
            private=True,
            exist_ok=True,
        )
        info = api.repo_info(repo_id=self.repo_id, repo_type=self.repo_type)
        if not getattr(info, "private", False):
            raise StorageError(
                f"Refusing to upload to public HF dataset repo '{self.repo_id}'. "
                "Make the repository private or choose a new private storage.hf_repo_id."
            )
        self._verified_private = True
        return self.repo_id

    def _remote_path(self, relative_path: str) -> str:
        clean = relative_path.lstrip("/")
        return f"{self.prefix}/{clean}" if self.prefix else clean

    def upload_file(self, local_path: Path, remote_relative_path: str, *, message: str | None = None) -> dict:
        local = Path(local_path)
        if not local.is_file():
            raise StorageError(f"Cannot upload missing file: {local}")
        repo_id = self.ensure_repo()
        remote = self._remote_path(remote_relative_path)
        sha = _sha256_file(local)
        size = local.stat().st_size
        self._client().upload_file(
            path_or_fileobj=str(local),
            path_in_repo=remote,
            repo_id=repo_id,
            repo_type=self.repo_type,
            commit_message=message or f"Sync {remote}",
        )
        return {"repo_id": repo_id, "remote_path": remote, "bytes": size, "sha256": sha}

    def download_file(self, remote_relative_path: str, local_path: Path) -> Path:
        repo_id = self.ensure_repo()
        remote = self._remote_path(remote_relative_path)
        target = Path(local_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise StorageError("Install huggingface-hub to download from HF storage.") from exc
        cached = hf_hub_download(
            repo_id=repo_id,
            filename=remote,
            repo_type=self.repo_type,
            token=self._token(),
        )
        shutil.copy2(cached, target)
        return target

    def upload_dir_archive(self, local_dir: Path, remote_archive_path: str, *, message: str | None = None) -> dict:
        folder = Path(local_dir)
        if not folder.is_dir():
            raise StorageError(f"Cannot archive missing directory: {folder}")
        with tempfile.TemporaryDirectory(prefix="aris-hf-pack-") as tmp:
            archive = Path(tmp) / "bundle.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                tar.add(folder, arcname=".")
            return self.upload_file(archive, remote_archive_path, message=message)

    def download_dir_archive(self, remote_archive_path: str, local_dir: Path) -> Path:
        target = Path(local_dir)
        target.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="aris-hf-unpack-") as tmp:
            archive = Path(tmp) / "bundle.tar.gz"
            self.download_file(remote_archive_path, archive)
            with tarfile.open(archive, "r:gz") as tar:
                for member in tar.getmembers():
                    member_path = (target / member.name).resolve()
                    if not member_path.is_relative_to(target.resolve()):
                        raise StorageError(f"Unsafe archive member path: {member.name!r}")
                tar.extractall(target)
        return target

    def offload_job_checkpoint(self, job_dir: Path, job_id: str, *, delete_local: bool = True) -> dict | None:
        """Archive a completed job's checkpoint to private HF storage and optionally free local disk."""
        job_path = Path(job_dir)
        ckpt = job_path / "checkpoint"
        if not ckpt.is_dir() or not any(
            p.is_file() and p.name != ".hf_offloaded.json" for p in ckpt.rglob("*")
        ):
            return None
        remote = f"checkpoints/{job_id}.tar.gz"
        receipt = self.upload_dir_archive(ckpt, remote, message=f"Offload checkpoint for {job_id}")
        api = self._client()
        if hasattr(api, "file_exists") and not api.file_exists(
            repo_id=receipt["repo_id"], filename=receipt["remote_path"], repo_type=self.repo_type
        ):
            raise StorageError(f"Upload verification failed for {receipt['remote_path']}")
        reclaimed = 0
        if delete_local:
            reclaimed = sum(f.stat().st_size for f in ckpt.rglob("*") if f.is_file())
            shutil.rmtree(ckpt, ignore_errors=True)
            ckpt.mkdir(parents=True, exist_ok=True)
            pointer = ckpt / ".hf_offloaded.json"
            pointer.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
        return {**receipt, "reclaimed_bytes": reclaimed, "deleted_local": delete_local}

    def hydrate_job_checkpoint(self, job_dir: Path, job_id: str) -> bool:
        """Restore an offloaded checkpoint directory from private HF storage if pointer exists."""
        ckpt = Path(job_dir) / "checkpoint"
        pointer = ckpt / ".hf_offloaded.json"
        if not pointer.is_file():
            return False
        info = json.loads(pointer.read_text(encoding="utf-8"))
        remote = info.get("remote_path") or self._remote_path(f"checkpoints/{job_id}.tar.gz")
        rel = remote[len(self.prefix) + 1:] if self.prefix and remote.startswith(self.prefix + "/") else remote
        self.download_dir_archive(rel, ckpt)
        pointer.unlink(missing_ok=True)
        return True
