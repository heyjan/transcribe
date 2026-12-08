from __future__ import annotations

import json
from pathlib import Path

import pytest

from transcription_service.models import Job, LocalRequest, LocalSource, Record, Video, now
from transcription_service.storage import Store, atomic_write


def sample_video() -> Video:
    return Video(
        id="v-" + "a" * 64,
        title="Example",
        channel="",
        source=LocalSource(path="lesson.mp4"),
        duration_seconds=1.0,
        created_at=now(),
        size_bytes=10,
        warnings=[],
    )


def test_unpublished_staging_is_not_visible_after_restart(tmp_path: Path):
    store = Store(tmp_path / "data")
    store.open()
    video = sample_video()
    staging = store.videos_dir / ".staging-incomplete"
    staging.mkdir()
    atomic_write(staging / "en.md", b"English")
    store.close()
    store.open()
    assert not store.videos
    store.publish(video, {"en": "English", "de": "Deutsch"})
    assert set(path.name for path in (store.videos_dir / video.id).iterdir()) == {
        "en.md",
        "de.md",
        "metadata.json",
    }
    store.close()
    reopened = Store(tmp_path / "data")
    reopened.open()
    try:
        assert reopened.videos == {video.id: video}
        assert reopened.markdown(video.id, "de") == b"Deutsch"
    finally:
        reopened.close()


def test_crash_after_video_publication_recovers_completed_job(tmp_path: Path):
    store = Store(tmp_path / "data")
    store.open()
    video = sample_video()
    job = Job(
        id="b" * 32,
        status="running",
        stage="saving",
        processed=2,
        total=2,
        created_at=now(),
    )
    record = Record(
        job=job,
        request=LocalRequest(kind="local", path="lesson.mp4", source_language="en"),
        key=video.id,
        paid_started=True,
        reserved_usd=0.125,
        budget_date=now()[:10],
    )
    store.save(record)
    store.publish(video, {"en": "English", "de": "Deutsch"})
    store.close()
    reopened = Store(tmp_path / "data")
    reopened.open()
    try:
        recovered = reopened.records[job.id]
        assert recovered.job.status == "completed"
        assert recovered.job.video_id == video.id
        assert recovered.job.processed == recovered.job.total
        assert recovered.reserved_usd == 0.125
        assert reopened.daily_reserved(now()[:10]) == 0.125
        durable = json.loads((reopened.jobs_dir / f"{job.id}.json").read_bytes())
        assert durable["job"]["status"] == "completed"
    finally:
        reopened.close()


def test_atomic_write_failure_preserves_previous_file_and_cleans_own_temp(tmp_path, monkeypatch):
    path = tmp_path / "record.json"
    atomic_write(path, b"previous")

    def fail_replace(*args):
        raise OSError("fixture interruption")

    monkeypatch.setattr("transcription_service.storage.os.replace", fail_replace)
    with pytest.raises(OSError):
        atomic_write(path, b"replacement")
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]
