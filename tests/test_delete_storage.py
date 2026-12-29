from __future__ import annotations

import json
import os

import pytest

from transcription_service.models import Job, LocalRequest, Record, now
from transcription_service.storage import ActiveTranscription, Store

from .test_storage import sample_video


@pytest.fixture
def published_store(tmp_path):
    store = Store(tmp_path / "data")
    store.open()
    video = sample_video()
    store.publish(video, {"en": "English", "de": "Deutsch"})
    for index, status in enumerate(("completed", "completed", "failed", "interrupted")):
        store.save(
            Record(
                job=Job(
                    id=f"{index:032x}",
                    status=status,
                    stage=status,
                    processed=2,
                    total=2,
                    video_id=video.id if status == "completed" else None,
                    created_at=now(),
                ),
                request=LocalRequest(kind="local", path="lesson.mp4", source_language="en"),
                key=video.id,
                paid_started=True,
                reserved_usd=0.125,
                budget_date=now()[:10],
            )
        )
    try:
        yield store, video
    finally:
        store.close()


def assert_deleted(store, video):
    assert video.id not in store.videos
    assert not list(store.videos_dir.iterdir())
    assert len(store.records) == 4
    assert store.daily_reserved(now()[:10]) == 0.5
    for record in store.records.values():
        assert record.job.video_id is None
        assert record.paid_started is True
        assert record.reserved_usd == 0.125
        assert record.key == video.id
        durable = json.loads((store.jobs_dir / f"{record.job.id}.json").read_bytes())
        assert durable["job"]["video_id"] is None
        assert durable["reserved_usd"] == 0.125
    assert {identifier: record.job.status for identifier, record in store.records.items()} == {
        f"{0:032x}": "deleted",
        f"{1:032x}": "deleted",
        f"{2:032x}": "failed",
        f"{3:032x}": "interrupted",
    }
    with pytest.raises(FileNotFoundError):
        store.markdown(video.id, "en")


def test_delete_removes_publication_and_all_historical_references(published_store):
    store, video = published_store
    lock_identity = (store.root / ".service.lock").stat().st_ino
    assert store.delete(video.id) is True
    assert_deleted(store, video)
    assert store.delete(video.id) is False
    store.close()
    store.open()
    assert_deleted(store, video)
    assert (store.root / ".service.lock").stat().st_ino == lock_identity
    with pytest.raises(RuntimeError, match="Another"):
        Store(store.root).open()


@pytest.mark.parametrize("status", ["queued", "running"])
def test_delete_blocks_any_active_transcription_without_mutation(published_store, status):
    store, video = published_store
    original = store.records["0" * 32]
    store.save(
        original.model_copy(
            update={
                "key": "v-" + "f" * 64,
                "job": original.job.model_copy(update={"status": status, "video_id": None}),
            }
        )
    )
    before = {path.name: path.read_bytes() for path in store.jobs_dir.iterdir()}
    with pytest.raises(ActiveTranscription):
        store.delete(video.id)
    assert store.markdown(video.id, "de") == b"Deutsch"
    assert {path.name: path.read_bytes() for path in store.jobs_dir.iterdir()} == before
    assert not list(store.videos_dir.glob(".deleted-*"))


@pytest.mark.parametrize("failure", ["rename", "sync", "invalidate", "cleanup"])
@pytest.mark.parametrize("restart", [False, True])
def test_delete_failure_converges_on_retry_or_restart(
    published_store, monkeypatch, failure, restart
):
    store, video = published_store
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise OSError("private fixture failure")

        if failure == "rename":
            patch.setattr("transcription_service.storage.os.replace", fail)
        elif failure == "sync":
            patch.setattr("transcription_service.storage.os.fsync", fail)
        elif failure == "invalidate":
            original_save = store.save
            calls = 0

            def fail_second_save(record):
                nonlocal calls
                calls += 1
                if calls == 2:
                    fail()
                original_save(record)

            patch.setattr(store, "save", fail_second_save)
        else:

            def partial_cleanup(name, *, dir_fd):
                os.unlink(f"{name}/en.md", dir_fd=dir_fd)
                fail()

            patch.setattr("transcription_service.storage.shutil.rmtree", partial_cleanup)
        with pytest.raises(OSError):
            store.delete(video.id)
    if failure == "rename":
        assert store.markdown(video.id, "en") == b"English"
    else:
        assert video.id not in store.videos
        assert list(store.videos_dir.glob(".deleted-*"))
    if restart:
        store.close()
        store.open()
        if failure == "rename":
            assert store.delete(video.id) is True
    else:
        assert store.delete(video.id) is True
    assert_deleted(store, video)
    store.close()
    store.open()
    assert_deleted(store, video)


def test_delete_does_not_follow_nested_or_publication_symlinks(published_store, tmp_path):
    store, video = published_store
    outside = tmp_path / "originals"
    outside.mkdir()
    original = outside / "source.mp4"
    original.write_bytes(b"preserve original")
    publication = store.videos_dir / video.id
    (publication / "nested").symlink_to(outside, target_is_directory=True)
    (publication / "de.md").unlink()
    (publication / "de.md").symlink_to(original)
    assert store.delete(video.id)
    assert original.read_bytes() == b"preserve original"
    store.publish(video, {"en": "English", "de": "Deutsch"})
    for path in publication.iterdir():
        path.unlink()
    publication.rmdir()
    publication.symlink_to(outside, target_is_directory=True)
    assert store.delete(video.id)
    assert original.read_bytes() == b"preserve original"
    assert not publication.is_symlink()


def test_startup_cleans_tombstone_symlink_without_following_target(published_store, tmp_path):
    store, video = published_store
    assert store.delete(video.id)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").write_bytes(b"keep")
    (store.videos_dir / f".deleted-{video.id}").symlink_to(outside, target_is_directory=True)
    store.close()
    store.open()
    assert_deleted(store, video)
    assert (outside / "keep").read_bytes() == b"keep"


def test_deleted_historical_jobs_stay_deleted_after_republication(published_store):
    store, video = published_store
    assert store.delete(video.id)
    store.publish(video, {"en": "New English", "de": "Neues Deutsch"})
    store.close()
    store.open()
    assert store.records["0" * 32].job.status == "deleted"
    assert store.records[f"{1:032x}"].job.status == "deleted"
    assert store.records["0" * 32].job.video_id is None
    assert store.markdown(video.id, "en") == b"New English"
    assert store.daily_reserved(now()[:10]) == 0.5


def test_startup_cleanup_failure_releases_lock_and_can_be_retried(published_store, monkeypatch):
    store, video = published_store
    os.replace(store.videos_dir / video.id, store.videos_dir / f".deleted-{video.id}")
    store.close()
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise OSError("fixture cleanup failure")

        patch.setattr("transcription_service.storage.shutil.rmtree", fail)
        with pytest.raises(OSError):
            store.open()
        assert store._lock_file is None
    store.open()
    assert_deleted(store, video)


def test_delete_refuses_symlinked_storage_directory(published_store, tmp_path):
    store, video = published_store
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "original.mp4").write_bytes(b"preserve")
    saved_directory = store.root / "saved-videos"
    store.videos_dir.rename(saved_directory)
    store.videos_dir.symlink_to(outside, target_is_directory=True)
    try:
        with pytest.raises(OSError):
            store.delete(video.id)
        assert (outside / "original.mp4").read_bytes() == b"preserve"
        assert (saved_directory / video.id / "en.md").read_bytes() == b"English"
    finally:
        store.videos_dir.unlink()
        saved_directory.rename(store.videos_dir)
