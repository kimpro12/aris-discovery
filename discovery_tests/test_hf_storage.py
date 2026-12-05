"""Tests for private Hugging Face Dataset overflow storage."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from discovery.hf_storage import HFStorage, StorageError


class FakeHFApi:
    def __init__(self, *, is_private=True):
        self.is_private = is_private
        self.created = []
        self.uploads = {}

    def whoami(self):
        return {"name": "kimpro"}

    def create_repo(self, *, repo_id, repo_type, private, exist_ok):
        self.created.append((repo_id, repo_type, private, exist_ok))

    def repo_info(self, *, repo_id, repo_type):
        return SimpleNamespace(id=repo_id, private=self.is_private)

    def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message):
        self.uploads[(repo_id, path_in_repo)] = Path(path_or_fileobj).read_bytes()

    def file_exists(self, *, repo_id, filename, repo_type):
        return (repo_id, filename) in self.uploads


def test_hf_storage_enforces_private_repo_and_blocks_public():
    public_api = FakeHFApi(is_private=False)
    storage = HFStorage({"enabled": True, "hf_repo_id": "kimpro/public-test"}, api=public_api)
    with pytest.raises(StorageError, match="Refusing to upload to public"):
        storage.ensure_repo()

    private_api = FakeHFApi(is_private=True)
    storage2 = HFStorage({"enabled": True}, project_name="icml-h01", api=private_api)
    repo = storage2.ensure_repo()
    assert repo == "kimpro/aris-discovery-storage"
    assert private_api.created == [("kimpro/aris-discovery-storage", "dataset", True, True)]


def test_offload_and_hydrate_job_checkpoint(tmp_path):
    api = FakeHFApi(is_private=True)
    storage = HFStorage({"enabled": True, "hf_repo_id": "kimpro/aris-storage"}, project_name="h01", api=api)

    job_dir = tmp_path / "job1"
    ckpt = job_dir / "checkpoint"
    ckpt.mkdir(parents=True)
    (ckpt / "seed0.json").write_text('{"acc": 0.91}', encoding="utf-8")

    receipt = storage.offload_job_checkpoint(job_dir, "research-001-001", delete_local=True)
    assert receipt is not None
    assert receipt["deleted_local"] is True
    assert receipt["reclaimed_bytes"] > 0
    assert not (ckpt / "seed0.json").exists()
    assert (ckpt / ".hf_offloaded.json").is_file()

    def fake_download(*, repo_id, filename, repo_type, token):
        out = tmp_path / "dl.tar.gz"
        out.write_bytes(api.uploads[(repo_id, filename)])
        return str(out)

    with patch.dict(os.environ, {"HF_TOKEN": "hf_test"}), patch("huggingface_hub.hf_hub_download", side_effect=fake_download):
        restored = storage.hydrate_job_checkpoint(job_dir, "research-001-001")
    assert restored is True
    assert json.loads((ckpt / "seed0.json").read_text()) == {"acc": 0.91}
    assert not (ckpt / ".hf_offloaded.json").exists()
