from __future__ import annotations

import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from transcription_service.api import create_app
from transcription_service.config import Settings
from transcription_service.models import LocalRequest, YoutubeRequest, now
from transcription_service.sources import check_duration, identity, run_command
from transcription_service.storage import Store
from transcription_service.worker import Worker

from .conftest import HEADERS, TOKEN, wait_job


@pytest.mark.parametrize(
    "url",
    [
        "https://youtu.be/abc123_-XYZ?si=share-token",
        "https://youtu.be/abc123_-XYZ?si=share-token&t=120",
        "https://www.youtube.com/watch?v=abc123_-XYZ&si=share-token&t=120s",
        "https://m.youtube.com/watch?feature=shared&v=abc123_-XYZ",
    ],
)
def test_share_parameters_are_discarded_before_identity_and_download(url):
    request = YoutubeRequest(kind="youtube", url=url, source_language="en")
    canonical = YoutubeRequest(
        kind="youtube", url="https://www.youtube.com/watch?v=abc123_-XYZ", source_language="en"
    )
    assert request.url == canonical.url
    assert identity(request, None) == identity(canonical, None)


def test_youtube_share_url_reaches_bilingual_pipeline_canonically(
    settings, paid_network, monkeypatch
):
    commands = []
    canonical = "https://www.youtube.com/watch?v=abc123_-XYZ"

    def youtube_command(command, timeout):
        if "yt_dlp" not in command:
            return run_command(command, timeout)
        commands.append(command)
        assert command[-1] == canonical
        if "--skip-download" in command:
            return json.dumps(
                {
                    "id": "abc123_-XYZ",
                    "title": "Shared video",
                    "channel": "Channel",
                    "duration": 1.2,
                }
            )
        output = command[command.index("-o") + 1].replace("%(ext)s", "m4a")
        shutil.copyfile(settings.source_dir / "lesson.mp4", output)
        return ""

    monkeypatch.setattr("transcription_service.sources.run_command", youtube_command)
    with TestClient(create_app(settings)) as client:
        payload = {
            "kind": "youtube",
            "url": "https://youtu.be/abc123_-XYZ?si=share-token&t=120",
            "source_language": "en",
        }
        response = client.post("/api/v1/transcriptions", headers=HEADERS, json=payload)
        assert response.status_code == 202
        job = wait_job(client, response.json()["id"])
        assert job["status"] == "completed", job
        video = client.get(f"/api/v1/videos/{job['video_id']}", headers=HEADERS).json()
        assert video["source"] == {"kind": "youtube", "url": canonical}
        payload["url"] = canonical
        assert client.post("/api/v1/transcriptions", headers=HEADERS, json=payload).json() == job
        assert len(commands) == len(paid_network.calls) == 2


@pytest.mark.parametrize(
    "query",
    ["si=x&list=playlist", "si=x&url=https://evil.test", "v=abc123_-XYZ", "si=x&si=y"],
)
def test_share_parameter_allowlist_does_not_admit_playlists_or_arbitrary_parameters(query):
    with pytest.raises(ValueError):
        YoutubeRequest(
            kind="youtube", url=f"https://youtu.be/abc123_-XYZ?{query}", source_language="en"
        )


@pytest.mark.parametrize(
    "duration, count, expected", [(3900.0, 163, 20.375), (5400.0, 225, 28.125)]
)
def test_defaults_admit_long_pause_aligned_bilingual_audio(tmp_path, duration, count, expected):
    settings = Settings(data_dir=tmp_path / "data", api_token=TOKEN)
    check_duration(duration, settings)
    store = Store(settings.data_dir)
    store.open()
    try:
        worker = Worker(settings, store)
        request = YoutubeRequest(
            kind="youtube", url="https://youtu.be/abc123_-XYZ", source_language="en"
        )
        job = worker.submit(request)
        reserved = worker._reserve(job.id, duration, count=count)
        assert reserved == expected
        assert store.daily_reserved(now()[:10]) == reserved
        assert reserved <= settings.max_spend_usd <= settings.daily_budget_usd
        worker.shutdown()
    finally:
        store.close()


@pytest.mark.parametrize("status", ["failed", "interrupted"])
def test_concurrent_explicit_retries_create_only_one_new_job(settings, status):
    store = Store(settings.data_dir)
    store.open()
    try:
        first_worker = Worker(settings, store)
        request = LocalRequest(kind="local", path="lesson.mp4", source_language="en")
        original = first_worker.submit(request)
        first_worker._reserve(original.id, 1.2, 1)
        store.update(original.id, status=status, stage=status)
        retry_worker = Worker(settings, store)
        with ThreadPoolExecutor(max_workers=8) as executor:
            retries = list(executor.map(lambda _: retry_worker.submit(request), range(16)))
        assert len({retry.id for retry in retries}) == 1
        assert retries[0].id != original.id
        assert len(store.records) == 2
        assert store.records[original.id].job.status == status
        retry_worker.shutdown()
    finally:
        store.close()


@pytest.mark.parametrize(
    "stop_after, expected_commands", [("probe", 1), ("extract", 2), ("segment", 3)]
)
def test_shutdown_does_not_start_more_media_commands(
    settings, paid_network, monkeypatch, stop_after, expected_commands
):
    app = create_app(settings)
    commands = []
    run = subprocess.run

    def stop_after_command(command, *args, **kwargs):
        result = run(command, *args, **kwargs)
        commands.append(command)
        stage = "probe" if command[0] == "ffprobe" else "segment" if "-af" in command else "extract"
        if stage == stop_after:
            app.state.worker.stopping.set()
        return result

    monkeypatch.setattr(subprocess, "run", stop_after_command)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/transcriptions",
            headers=HEADERS,
            json={"kind": "local", "path": "lesson.mp4", "source_language": "en"},
        )
        job = wait_job(client, response.json()["id"])
        assert job["status"] == "interrupted", job
        assert len(commands) == expected_commands
        assert not paid_network.calls
    assert not app.state.worker.thread.is_alive()


def test_shutdown_after_youtube_metadata_does_not_download(settings, paid_network, monkeypatch):
    app = create_app(settings)
    commands = []

    def metadata(command, *args, **kwargs):
        commands.append(command)
        app.state.worker.stopping.set()
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=json.dumps(
                {"id": "abc123_-XYZ", "duration": 1.2, "title": "Title", "live_status": "not_live"}
            ),
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", metadata)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/transcriptions",
            headers=HEADERS,
            json={
                "kind": "youtube",
                "url": "https://youtu.be/abc123_-XYZ",
                "source_language": "en",
            },
        )
        job = wait_job(client, response.json()["id"])
        assert job["status"] == "interrupted", job
        assert len(commands) == 1
        assert not paid_network.calls
