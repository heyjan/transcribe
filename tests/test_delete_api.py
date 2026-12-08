from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from transcription_service.api import create_app
from transcription_service.models import Job, Record, now

from .conftest import HEADERS, wait_job

PAYLOAD = {"kind": "local", "path": "lesson.mp4", "source_language": "en"}


def complete(client):
    submitted = client.post("/api/v1/transcriptions", headers=HEADERS, json=PAYLOAD)
    assert submitted.status_code == 202
    job = wait_job(client, submitted.json()["id"])
    assert job["status"] == "completed", job
    return job


def assert_missing(client, video_id):
    for suffix in ("", "/markdown/en", "/markdown/de"):
        response = client.get(f"/api/v1/videos/{video_id}{suffix}", headers=HEADERS)
        assert response.status_code == 404, response.text
        assert response.json() == {"error": {"message": "Video not found"}}
    assert client.get("/api/v1/videos", headers=HEADERS).json() == {"items": []}


def test_delete_roundtrip_preserves_source_history_and_spend_and_allows_new_paid_work(
    settings, paid_network
):
    source = settings.source_dir / "lesson.mp4"
    original_bytes = source.read_bytes()
    original_stat = source.stat()
    app = create_app(settings)
    with TestClient(app) as client:
        job = complete(client)
        video_id = job["video_id"]
        historical = app.state.store.records[job["id"]]
        other_id = "f" * 32
        app.state.store.save(
            historical.model_copy(
                update={
                    "job": historical.job.model_copy(update={"id": other_id}),
                }
            )
        )
        assert len(paid_network.calls) == 2
        response = client.delete(f"/api/v1/videos/{video_id}", headers=HEADERS)
        assert response.status_code == 204, response.text
        assert response.content == b""
        assert response.headers["cache-control"] == "no-store"
        assert not (settings.data_dir / "videos" / video_id).exists()
        assert not list((settings.data_dir / "videos").iterdir())
        assert_missing(client, video_id)
        for identifier in (job["id"], other_id):
            deleted_job = client.get(f"/api/v1/transcriptions/{identifier}", headers=HEADERS).json()
            assert deleted_job["status"] == deleted_job["stage"] == "deleted"
            assert deleted_job["video_id"] is None
            assert deleted_job["processed"] == deleted_job["total"] == 2
        assert app.state.store.daily_reserved(now()[:10]) == 0.25
        assert client.delete(f"/api/v1/videos/{video_id}", headers=HEADERS).status_code == 404
    restarted = create_app(settings)
    with TestClient(restarted) as client:
        assert_missing(client, video_id)
        assert len(paid_network.calls) == 2
        assert restarted.state.store.daily_reserved(now()[:10]) == 0.25
        new_job = complete(client)
        assert new_job["id"] not in {job["id"], other_id}
        assert new_job["video_id"] == video_id
        assert len(paid_network.calls) == 4
        assert restarted.state.store.daily_reserved(now()[:10]) == 0.375
        assert (
            client.post("/api/v1/transcriptions", headers=HEADERS, json=PAYLOAD).json() == new_job
        )
    with TestClient(create_app(settings)) as client:
        assert (
            client.get(f"/api/v1/transcriptions/{job['id']}", headers=HEADERS).json()["video_id"]
            is None
        )
        assert (
            client.post("/api/v1/transcriptions", headers=HEADERS, json=PAYLOAD).json() == new_job
        )
    assert source.read_bytes() == original_bytes
    assert source.stat().st_ino == original_stat.st_ino
    assert source.stat().st_mtime_ns == original_stat.st_mtime_ns
    assert len(paid_network.calls) == 4


@pytest.mark.parametrize(
    "video_id", ["v-" + "0" * 64, "not-valid", "v-" + "A" * 64, ".service.lock"]
)
def test_delete_unknown_or_invalid_id_returns_canonical_404(settings, video_id):
    with TestClient(create_app(settings)) as client:
        response = client.delete(f"/api/v1/videos/{video_id}", headers=HEADERS)
        assert response.status_code == 404
        assert response.json() == {"error": {"message": "Video not found"}}
        assert (settings.data_dir / ".service.lock").is_file()


def test_delete_requires_existing_authentication(settings):
    with TestClient(create_app(settings)) as client:
        for headers in ({}, {"Authorization": "Bearer incorrect"}):
            response = client.delete("/api/v1/videos/v-" + "a" * 64, headers=headers)
            assert response.status_code == 401
            assert response.json() == {"error": {"message": "Authentication required"}}


@pytest.mark.parametrize("status", ["queued", "running"])
def test_delete_conflicts_with_active_work(settings, paid_network, status):
    app = create_app(settings)
    with TestClient(app) as client:
        job = complete(client)
        store = app.state.store
        record = store.records[job["id"]]
        active = Record(
            job=Job(
                id="f" * 32, status=status, stage=status, processed=0, total=0, created_at=now()
            ),
            request=record.request,
            key="v-" + "f" * 64,
        )
        store.save(active)
        try:
            response = client.delete(f"/api/v1/videos/{job['video_id']}", headers=HEADERS)
            assert response.status_code == 409
            assert (
                client.get(f"/api/v1/videos/{job['video_id']}", headers=HEADERS).status_code == 200
            )
            assert store.records[job["id"]] == record
        finally:
            store.update(active.job.id, status="interrupted", stage="interrupted")
        assert (
            client.delete(f"/api/v1/videos/{job['video_id']}", headers=HEADERS).status_code == 204
        )


def test_markdown_read_is_serialized_with_delete(settings, paid_network, monkeypatch):
    app = create_app(settings)
    reading = threading.Event()
    release = threading.Event()
    deleting = threading.Event()
    read_bytes = Path.read_bytes
    delete = app.state.store.delete

    def slow_read(path):
        if path.name == "en.md":
            reading.set()
            assert release.wait(10)
        return read_bytes(path)

    def started_delete(video_id):
        deleting.set()
        return delete(video_id)

    with TestClient(app) as client:
        job = complete(client)
        url = f"/api/v1/videos/{job['video_id']}"
        monkeypatch.setattr(Path, "read_bytes", slow_read)
        monkeypatch.setattr(app.state.store, "delete", started_delete)
        with ThreadPoolExecutor(max_workers=2) as executor:
            read = executor.submit(client.get, url + "/markdown/en", headers=HEADERS)
            try:
                assert reading.wait(10)
                deleted = executor.submit(client.delete, url, headers=HEADERS)
                assert deleting.wait(10)
                assert not deleted.done()
            finally:
                release.set()
            assert read.result(timeout=10).status_code == 200
            assert deleted.result(timeout=10).status_code == 204
        assert_missing(client, job["video_id"])


def test_cleanup_failure_can_be_retried_without_stale_deduplication(
    settings, paid_network, monkeypatch
):
    app = create_app(settings)
    with TestClient(app) as client:
        job = complete(client)
        url = f"/api/v1/videos/{job['video_id']}"
        with monkeypatch.context() as patch:

            def fail(*args, **kwargs):
                raise OSError("private path and credentials")

            patch.setattr("transcription_service.storage.shutil.rmtree", fail)
            response = client.delete(url, headers=HEADERS)
            assert response.status_code == 503
            assert "private" not in response.text
            assert_missing(client, job["video_id"])
            response = client.post("/api/v1/transcriptions", headers=HEADERS, json=PAYLOAD)
            assert response.status_code == 429
            assert len(paid_network.calls) == 2
        assert client.delete(url, headers=HEADERS).status_code == 204
        assert complete(client)["id"] != job["id"]
        assert len(paid_network.calls) == 4


def test_explicit_resubmission_finishes_pending_cleanup_before_republication(
    settings, paid_network, monkeypatch
):
    app = create_app(settings)
    with TestClient(app) as client:
        job = complete(client)
        with monkeypatch.context() as patch:

            def fail(*args, **kwargs):
                raise OSError("fixture cleanup failure")

            patch.setattr("transcription_service.storage.shutil.rmtree", fail)
            assert (
                client.delete(f"/api/v1/videos/{job['video_id']}", headers=HEADERS).status_code
                == 503
            )
        assert complete(client)["id"] != job["id"]
        assert not list(app.state.store.videos_dir.glob(".deleted-*"))
        assert len(paid_network.calls) == 4
