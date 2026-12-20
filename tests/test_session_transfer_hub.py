"""GPU waiting, time budgets, resumable copies and private uploads, with in-memory stand-ins."""

import hashlib
import io
import os
from types import SimpleNamespace

import pytest

from times_colab_helpers import (
    TimeBudget,
    find_private_details,
    resumable_copy,
    upload_private,
    visibility_report,
    wait_for_gpu,
)
from times_colab_helpers.exceptions import (
    GPUBusyError,
    IntegrityError,
    StorageError,
    VisibilityError,
)


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def gpu(free_gib, status="observed"):
    return {"status": status, "devices": [{"name": "synthetic", "free_bytes": free_gib * 2**30}]}


def test_wait_for_gpu_returns_once_memory_frees_up():
    clock, states = Clock(), iter([gpu(2), gpu(2), gpu(40)])
    device = wait_for_gpu(
        20 * 2**30, timeout=600, poll=60, probe=lambda: next(states), sleep=clock.sleep, clock=clock
    )
    assert device["free_bytes"] == 40 * 2**30
    assert clock.now == 220.0


def test_wait_for_gpu_gives_up_and_does_not_wait_for_a_missing_gpu():
    clock = Clock()
    with pytest.raises(GPUBusyError, match="needs 20.0 GiB"):
        wait_for_gpu(20 * 2**30, timeout=90, probe=lambda: gpu(2), sleep=clock.sleep, clock=clock)
    assert clock.now == 190.0
    with pytest.raises(GPUBusyError, match="no NVIDIA GPU"):
        wait_for_gpu(1, timeout=3600, probe=lambda: {"status": "nvidia_smi_unavailable"})


def test_time_budget_counts_across_sessions(tmp_path):
    clock, path = Clock(), tmp_path / "budget.json"
    first = TimeBudget(path, 1000, clock=clock)
    clock.sleep(600)
    first.save()
    clock.sleep(10_000)  # the notebook was disconnected
    second = TimeBudget(path, 1000, clock=clock)
    assert second.used() == pytest.approx(600)
    assert second.fits(300) and not second.fits(390)
    path.write_text('{"used_seconds": -1}', encoding="utf-8")
    with pytest.raises(ValueError):
        TimeBudget(path, 1000)


class Flaky(io.BytesIO):
    """Raises once, partway through, like a streaming mount."""

    def __init__(self, data, failures):
        super().__init__(data)
        self.failures = failures

    def read(self, size=-1):
        if self.failures and self.tell() >= 4096:
            self.failures.pop()
            raise OSError(22, "synthetic mount error")
        return super().read(size)


def test_resumable_copy_continues_from_the_failed_offset(tmp_path):
    data = os.urandom(20_000)
    source, target = tmp_path / "source.bin", tmp_path / "out/copy.bin"
    source.write_bytes(data)
    failures, offsets = [1, 2], []

    def opener(path):
        stream = Flaky(path.read_bytes(), failures)
        original = stream.seek
        stream.seek = lambda offset, *a: (offsets.append(offset), original(offset, *a))[1]
        return stream

    receipt = resumable_copy(
        source,
        target,
        sha256=hashlib.sha256(data).hexdigest(),
        chunk_bytes=1024,
        opener=opener,
        sleep=lambda _: None,
    )
    assert target.read_bytes() == data
    assert receipt.read_errors == 2 and offsets[0] == 0 and offsets[1] == 4096
    assert not target.with_name("copy.bin.part").exists()
    assert resumable_copy(source, target, sha256=hashlib.sha256(data).hexdigest()).reused


def test_resumable_copy_never_leaves_a_wrong_destination(tmp_path):
    source, target = tmp_path / "source.bin", tmp_path / "copy.bin"
    source.write_bytes(b"x" * 100)
    with pytest.raises(IntegrityError):
        resumable_copy(source, target, sha256="0" * 64)
    assert not target.exists()
    assert (tmp_path / "copy.bin.part.corrupt-1").read_bytes() == b"x" * 100

    def broken(path):
        raise OSError("mount is gone")

    with pytest.raises(StorageError):
        resumable_copy(source, target, attempts=2, opener=broken, sleep=lambda _: None)
    assert not target.exists()


class FakeHub:
    def __init__(self, private=True):
        self.repos, self.private, self.uploads = {}, private, 0

    def create_repo(self, repo_id, repo_type, private, exist_ok):
        assert private is True
        self.repos.setdefault(repo_id, {})

    def repo_info(self, repo_id, repo_type):
        return SimpleNamespace(private=self.private)

    def repo_exists(self, repo_id, repo_type):
        return repo_id in self.repos

    def upload_folder(self, repo_id, folder_path, repo_type, commit_message):
        self.uploads += 1
        for name in os.listdir(folder_path):
            with open(os.path.join(folder_path, name), "rb") as handle:
                self.repos[repo_id][name] = handle.read()

    def get_paths_info(self, repo_id, paths, repo_type):
        found = []
        for path in paths:
            data = self.repos[repo_id].get(path)
            if data is None:
                continue
            blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
            large = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if len(data) > 50 else None
            found.append(SimpleNamespace(path=path, blob_id=blob, lfs=large))
        return found


def export(tmp_path, card="A small model."):
    folder = tmp_path / "export"
    folder.mkdir(exist_ok=True)
    (folder / "README.md").write_text(card, encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"\x01" * 200)
    return folder


def test_upload_private_verifies_and_is_idempotent(tmp_path):
    hub, folder = FakeHub(), export(tmp_path)
    first = upload_private(hub, "someone/model", folder, commit_message="add")
    assert first.uploaded and first.files == ("README.md", "model.safetensors")
    again = upload_private(hub, "someone/model", folder, commit_message="add")
    assert not again.uploaded and hub.uploads == 1


def test_upload_private_refuses_public_repositories_and_private_details(tmp_path):
    public = FakeHub(private=False)
    with pytest.raises(VisibilityError):
        upload_private(public, "someone/model", export(tmp_path), commit_message="add")
    assert public.uploads == 0
    hub = FakeHub()
    token = "hf_" + "0" * 32
    with pytest.raises(ValueError, match="huggingface token"):
        upload_private(hub, "someone/model", export(tmp_path, token), commit_message="add")
    assert hub.repos == {}


def test_private_detail_scan_and_visibility_report():
    text = "write to someone@example.com or look in C:\\Users\\somebody\\notes"
    assert [kind for kind, _ in find_private_details(text)] == ["user folder path"]
    assert find_private_details("plain text") == []
    mine, stranger = FakeHub(), FakeHub()
    mine.repos["someone/model"] = {}
    report = visibility_report(["someone/model", "someone/missing"], api=mine, anonymous_api=stranger)
    assert [(r.exists, r.private, r.visible_without_token) for r in report] == [
        (True, True, False),
        (False, None, False),
    ]
