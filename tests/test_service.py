from __future__ import annotations

import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import requests
from fastapi.testclient import TestClient
from pydantic import ValidationError

from transcription_service.api import create_app
from transcription_service.config import Settings
from transcription_service.models import Job, LocalRequest, Record, YoutubeRequest, now
from transcription_service.sources import LocalFiles, SourceError, identity
from transcription_service.storage import Store
from transcription_service.worker import QueueFull, Worker

from .conftest import HEADERS, wait_job


@pytest.mark.parametrize("language", ["en", "de"])
def test_real_audio_bilingual_roundtrip_and_durable_deduplication(settings, paid_network, language):
    app = create_app(settings)
    payload = {"kind": "local", "path": "lesson.mp4", "source_language": language}
    with TestClient(app) as client:
        assert client.get("/health").json() == {
            "status": "ok",
            "configured": True,
            "source_available": True,
        }
        files = client.get("/api/v1/files", headers=HEADERS).json()
        assert files["available"] is True
        assert {item["path"] for item in files["items"]} == {"lesson.mp4", "other.mp4"}
        response = client.post("/api/v1/transcriptions", json=payload, headers=HEADERS)
        assert response.status_code == 202, response.text
        job_id = response.json()["id"]
        job = wait_job(client, job_id)
        assert job["status"] == "completed", job
        assert job["processed"] == job["total"] == 2
        listing = client.get("/api/v1/videos", headers=HEADERS).json()
        assert len(listing["items"]) == 1
        video = listing["items"][0]
        assert video["id"] == job["video_id"]
        assert video["source"] == {"kind": "local", "path": "lesson.mp4"}
        assert video["languages"] == ["en", "de"]
        assert 1 <= video["duration_seconds"] <= 2
        assert video == client.get(f"/api/v1/videos/{video['id']}", headers=HEADERS).json()
        size = 0
        for output_language in ("en", "de"):
            markdown = client.get(
                f"/api/v1/videos/{video['id']}/markdown/{output_language}", headers=HEADERS
            )
            assert markdown.status_code == 200
            assert markdown.headers["content-type"] == "text/markdown; charset=utf-8"
            assert "## 00:00:00" in markdown.text
            expected = {
                ("en", "en"): "English original.",
                ("en", "de"): "Deutsche Übersetzung.",
                ("de", "de"): "Deutsches Original.",
                ("de", "en"): "English translation.",
            }[(language, output_language)]
            assert expected in markdown.text
            size += len(markdown.content)
        assert video["size_bytes"] == size
        assert client.post("/api/v1/transcriptions", json=payload, headers=HEADERS).json() == job
        assert len(paid_network.calls) == 2
        assert paid_network.calls[0][1]["language"] == language
    with TestClient(create_app(settings)) as client:
        assert client.post("/api/v1/transcriptions", json=payload, headers=HEADERS).json() == job
        assert len(client.get("/api/v1/videos", headers=HEADERS).json()["items"]) == 1
    assert len(paid_network.calls) == 2
    assert not list(settings.data_dir.rglob("*.tmp"))
    assert len(list((settings.data_dir / "videos").glob("v-*/metadata.json"))) == 1


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/videos",
        "/api/v1/files",
        "/api/v1/transcriptions/" + "a" * 32,
        "/api/v1/videos/" + "v-" + "a" * 64,
        "/docs",
        "/openapi.json",
    ],
)
def test_all_private_routes_require_token(settings, path):
    with TestClient(create_app(settings)) as client:
        assert client.get(path).status_code == 401
        assert client.get(path, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.post("/api/v1/transcriptions", content=b"x" * 5000).status_code == 401


def test_bounded_and_validated_requests(settings):
    with TestClient(create_app(settings)) as client:
        assert (
            client.post("/api/v1/transcriptions", content=b"x" * 4097, headers=HEADERS).status_code
            == 413
        )
        response = client.post(
            "/api/v1/transcriptions", content=iter([b"x" * 2048, b"y" * 2049]), headers=HEADERS
        )
        assert response.status_code == 413
        payload = {"kind": "local", "path": "lesson.mp4", "source_language": "fr"}
        assert (
            client.post("/api/v1/transcriptions", json=payload, headers=HEADERS).status_code == 422
        )
        payload["source_language"] = "en"
        payload["unexpected"] = "secret"
        response = client.post("/api/v1/transcriptions", json=payload, headers=HEADERS)
        assert response.status_code == 422
        assert "secret" not in response.text
        assert (
            client.post("/api/v1/transcriptions", content="{", headers=HEADERS).status_code == 422
        )
        assert client.get("/api/v1/videos/../../../etc/passwd", headers=HEADERS).status_code == 404
        assert client.get("/api/v1/transcriptions/not-valid", headers=HEADERS).status_code == 404
        assert client.get("/health", headers=HEADERS).headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    "url",
    [
        "http://youtube.com/watch?v=abc123_-XYZ",
        "https://evil.test/watch?v=abc123_-XYZ",
        "https://youtube.com/playlist?list=foo",
        "https://youtube.com/watch?v=abc123_-XYZ&list=x",
        "https://youtube.com/watch?v=abc123_-XYZ&v=abc123_-XYZ",
        "https://youtube.com/watch?v=short",
        "https://youtube.com.evil.test/watch?v=abc123_-XYZ",
        "https://user:pass@youtube.com/watch?v=abc123_-XYZ",
        "https://youtube.com:443/watch?v=abc123_-XYZ",
        "https://127.0.0.1/watch?v=abc123_-XYZ",
        "https://youtube.com/watch?v=abc123_-XYZ#x",
        "file:///etc/passwd",
        "abc123_-XYZ",
        "https://youtu.be/abc123_-XYZ?list=x",
    ],
)
def test_rejects_noncanonical_youtube_inputs(settings, url):
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/api/v1/transcriptions",
            headers=HEADERS,
            json={"kind": "youtube", "url": url, "source_language": "en"},
        )
        assert response.status_code == 422


def test_youtube_aliases_have_same_identity():
    short = YoutubeRequest(kind="youtube", url="https://youtu.be/abc123_-XYZ", source_language="en")
    full = YoutubeRequest(
        kind="youtube", url="https://youtube.com/watch?v=abc123_-XYZ", source_language="en"
    )
    assert short == full
    assert identity(short, None) == identity(full, None)


@pytest.mark.parametrize(
    "path",
    [
        "../lesson.mp4",
        "/etc/passwd",
        "foo/../lesson.mp4",
        "./lesson.mp4",
        "foo//lesson.mp4",
        "foo\\lesson.mp4",
        "lesson.mp4\x00",
    ],
)
def test_rejects_local_path_escape(settings, path):
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/api/v1/transcriptions",
            headers=HEADERS,
            json={"kind": "local", "path": path, "source_language": "en"},
        )
        assert response.status_code == 422


def test_local_symlinks_and_changed_files_are_not_followed(settings, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.mp4").write_bytes(b"secret")
    (settings.source_dir / "escape").symlink_to(outside, target_is_directory=True)
    (settings.source_dir / "alias.mp4").symlink_to(outside / "secret.mp4")
    local = LocalFiles(settings.source_dir, settings.max_source_bytes)
    for path in ("escape/secret.mp4", "alias.mp4"):
        with pytest.raises(SourceError):
            local.identify(path)
    assert {item["path"] for item in local.listing(100)} == {"lesson.mp4", "other.mp4"}
    fingerprint = local.identify("lesson.mp4")
    with (settings.source_dir / "lesson.mp4").open("ab") as target:
        target.write(b"changed")
    with pytest.raises(SourceError, match="changed"):
        local.snapshot("lesson.mp4", fingerprint, tmp_path / "snapshot.mp4")


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"max_duration_seconds": 1}, "duration"),
        ({"max_spend_usd": 0.01}, "spending"),
        ({"daily_budget_usd": 0.01}, "Daily"),
    ],
)
def test_duration_and_budget_limits_precede_paid_calls(settings, paid_network, overrides, message):
    with TestClient(create_app(settings.model_copy(update=overrides))) as client:
        response = client.post(
            "/api/v1/transcriptions",
            headers=HEADERS,
            json={"kind": "local", "path": "lesson.mp4", "source_language": "en"},
        )
        job = wait_job(client, response.json()["id"])
        assert job["status"] == "failed", job
        assert message.lower() in job["message"].lower()
        assert not paid_network.calls


def test_missing_configuration_disables_paid_work(settings, paid_network):
    disabled = settings.model_copy(
        update={"openrouter_key": Settings.model_fields["openrouter_key"].default}
    )
    with TestClient(create_app(disabled)) as client:
        assert client.get("/health").json()["configured"] is False
        assert (
            client.post(
                "/api/v1/transcriptions",
                headers=HEADERS,
                json={"kind": "local", "path": "lesson.mp4", "source_language": "en"},
            ).status_code
            == 503
        )
    assert not paid_network.calls


@pytest.mark.parametrize("failed_call", [1, 2])
def test_paid_failure_requires_explicit_retry_and_retains_spend(
    settings, paid_network, failed_call
):
    def fail_selected_call():
        if len(paid_network.calls) == failed_call:
            paid_network.error = requests.Timeout("private-error-provider-key")

    paid_network.hook = fail_selected_call
    payload = {"kind": "local", "path": "lesson.mp4", "source_language": "en"}
    with TestClient(create_app(settings)) as client:
        response = client.post("/api/v1/transcriptions", headers=HEADERS, json=payload)
        job = wait_job(client, response.json()["id"])
        assert job["status"] == "failed"
        assert "private-error" not in job["message"]
        assert len(paid_network.calls) == failed_call
    paid_network.error = None
    paid_network.hook = None
    app = create_app(settings)
    with TestClient(app) as client:
        assert client.get(f"/api/v1/transcriptions/{job['id']}", headers=HEADERS).json() == job
        assert len(paid_network.calls) == failed_call
        response = client.post("/api/v1/transcriptions", headers=HEADERS, json=payload)
        assert response.status_code == 202
        assert response.json()["id"] != job["id"]
        retried = wait_job(client, response.json()["id"])
        assert retried["status"] == "completed", retried
        duplicate = client.post("/api/v1/transcriptions", headers=HEADERS, json=payload)
        assert duplicate.json() == retried
        assert app.state.store.daily_reserved(now()[:10]) == 0.25
    assert len(paid_network.calls) == failed_call + 2


def test_provider_cost_overrun_stops_remaining_calls(settings, paid_network):
    paid_network.cost = 1.0
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/api/v1/transcriptions",
            headers=HEADERS,
            json={"kind": "local", "path": "lesson.mp4", "source_language": "en"},
        )
        job = wait_job(client, response.json()["id"])
        assert job["status"] == "failed"
        assert "cost exceeded" in job["message"]
        assert len(paid_network.calls) == 1
        assert client.get("/api/v1/videos", headers=HEADERS).json() == {"items": []}
        stored = json.loads((settings.data_dir / "jobs" / f"{job['id']}.json").read_text())
        assert stored["reserved_usd"] >= 1.0


def test_missing_usage_retains_conservative_reservation(settings, paid_network):
    paid_network.missing_usage = True
    app = create_app(settings)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/transcriptions",
            headers=HEADERS,
            json={"kind": "local", "path": "lesson.mp4", "source_language": "en"},
        )
        job = wait_job(client, response.json()["id"])
        assert job["status"] == "completed"
        video = client.get(f"/api/v1/videos/{job['video_id']}", headers=HEADERS).json()
        assert any("usage was unavailable" in warning for warning in video["warnings"])
        assert app.state.store.records[job["id"]].reserved_usd == 0.125


def test_queue_bound_and_concurrent_idempotency(settings):
    store = Store(settings.data_dir)
    store.open()
    try:
        worker = Worker(settings.model_copy(update={"max_queue": 1}), store)
        request = LocalRequest(kind="local", path="lesson.mp4", source_language="en")
        with ThreadPoolExecutor(max_workers=8) as executor:
            jobs = list(executor.map(lambda _: worker.submit(request), range(16)))
        assert len({job.id for job in jobs}) == 1
        assert len(store.records) == 1
        with pytest.raises(QueueFull):
            worker.submit(LocalRequest(kind="local", path="other.mp4", source_language="en"))
        worker.shutdown()
        assert store.records[jobs[0].id].job.status == "interrupted"
    finally:
        store.close()


def test_http_inflight_deduplication_serial_worker_and_queue_limit(settings, paid_network):
    entered = threading.Event()
    release = threading.Event()

    def block_paid_call():
        entered.set()
        assert release.wait(10)

    paid_network.hook = block_paid_call
    limited = settings.model_copy(update={"max_queue": 1})
    with TestClient(create_app(limited)) as client:
        payload = {"kind": "local", "path": "lesson.mp4", "source_language": "en"}
        first = client.post("/api/v1/transcriptions", headers=HEADERS, json=payload).json()
        try:
            assert entered.wait(10)
            duplicate = client.post("/api/v1/transcriptions", headers=HEADERS, json=payload)
            assert duplicate.status_code == 202
            assert duplicate.json()["id"] == first["id"]
            assert duplicate.json()["status"] == "running"
            payload["path"] = "other.mp4"
            second = client.post("/api/v1/transcriptions", headers=HEADERS, json=payload)
            assert second.status_code == 202
            assert second.json()["status"] == "queued"
            payload["source_language"] = "de"
            rejected = client.post("/api/v1/transcriptions", headers=HEADERS, json=payload)
            assert rejected.status_code == 429
            assert rejected.headers["retry-after"] == "30"
            assert len(paid_network.calls) == 1
        finally:
            release.set()
        first_job = wait_job(client, first["id"])
        second_job = wait_job(client, second.json()["id"])
        assert first_job["status"] == second_job["status"] == "completed"
        listing = client.get("/api/v1/videos", headers=HEADERS).json()["items"]
        assert [video["id"] for video in listing] == [second_job["video_id"], first_job["video_id"]]
    assert len(paid_network.calls) == 4


def test_process_lock_and_recovery(settings):
    first = Store(settings.data_dir)
    first.open()
    try:
        with pytest.raises(RuntimeError, match="Another"):
            Store(settings.data_dir).open()
        request = LocalRequest(kind="local", path="lesson.mp4", source_language="en")
        for status, identifier in (("queued", "a" * 32), ("running", "b" * 32)):
            job = Job(
                id=identifier,
                status=status,
                stage="preparing",
                processed=0,
                total=0,
                created_at=now(),
            )
            first.save(Record(job=job, request=request, key="v-" + "c" * 64))
    finally:
        first.close()
    with TestClient(create_app(settings)) as client:
        for identifier in ("a" * 32, "b" * 32):
            job = client.get(f"/api/v1/transcriptions/{identifier}", headers=HEADERS).json()
            assert job["status"] == "interrupted"
            assert job["video_id"] is None


def test_shutdown_stops_before_next_paid_call(settings, paid_network):
    app = create_app(settings)
    paid_network.hook = app.state.worker.stopping.set
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/transcriptions",
            headers=HEADERS,
            json={"kind": "local", "path": "lesson.mp4", "source_language": "en"},
        )
        job = wait_job(client, response.json()["id"])
        assert job["status"] == "interrupted"
        assert len(paid_network.calls) == 1
        assert not app.state.store.videos
    assert not app.state.worker.thread.is_alive()
    second = Store(settings.data_dir)
    second.open()
    second.close()


def test_rate_limit_and_token_strength(settings):
    with pytest.raises(ValidationError):
        Settings(api_token="short")
    with TestClient(create_app(settings.model_copy(update={"requests_per_minute": 10}))) as client:
        for _ in range(10):
            assert client.get("/health").status_code == 200
        response = client.get("/health")
        assert response.status_code == 429
        assert response.headers["retry-after"] == "60"


def test_daily_reservation_survives_restart(settings, paid_network):
    limited = settings.model_copy(update={"daily_budget_usd": 0.13})
    with TestClient(create_app(limited)) as client:
        response = client.post(
            "/api/v1/transcriptions",
            headers=HEADERS,
            json={"kind": "local", "path": "lesson.mp4", "source_language": "en"},
        )
        assert wait_job(client, response.json()["id"])["status"] == "completed"
    with TestClient(create_app(limited)) as client:
        response = client.post(
            "/api/v1/transcriptions",
            headers=HEADERS,
            json={"kind": "local", "path": "other.mp4", "source_language": "en"},
        )
        job = wait_job(client, response.json()["id"])
        assert job["status"] == "failed"
        assert "Daily" in job["message"]
    assert len(paid_network.calls) == 2


def test_local_playlist_disguised_as_video_cannot_read_another_file(settings, paid_network):
    path = settings.source_dir / "lesson.mp4"
    path.write_text(f"#EXTM3U\n#EXTINF:1,\n{settings.source_dir / 'other.mp4'}\n")
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/api/v1/transcriptions",
            headers=HEADERS,
            json={"kind": "local", "path": "lesson.mp4", "source_language": "en"},
        )
        job = wait_job(client, response.json()["id"])
        assert job["status"] == "failed"
    assert not paid_network.calls


def test_empty_provider_output_is_not_published_or_retried(settings, paid_network):
    paid_network.empty = True
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/api/v1/transcriptions",
            headers=HEADERS,
            json={"kind": "local", "path": "lesson.mp4", "source_language": "en"},
        )
        job = wait_job(client, response.json()["id"])
        assert job["status"] == "failed"
        assert client.get("/api/v1/videos", headers=HEADERS).json() == {"items": []}
    assert len(paid_network.calls) == 1


def test_import_service_does_not_load_gpu_modules():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import transcription_service.api,sys; "
            "assert not any(name in sys.modules for name in "
            "('torch','transformers','numpy','soundfile','pipeline.asr')); "
            "print('CPU-only imports')",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert "CPU-only imports" in result.stdout
