from __future__ import annotations

import io
import json
import subprocess
import time
import wave
from pathlib import Path

import pytest
import requests

from transcription_service.config import Settings

TOKEN = "test-token-" + "a" * 40
HEADERS = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def source_dir(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    source.mkdir()
    for name in ("lesson.mp4", "other.mp4"):
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=400:duration=1.2",
                "-c:a",
                "aac",
                str(source / name),
            ],
            check=True,
            capture_output=True,
            timeout=15,
        )
    return source


@pytest.fixture
def settings(tmp_path: Path, source_dir: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        source_dir=source_dir,
        api_token=TOKEN,
        openrouter_key="test-provider-key",
        command_timeout=15,
    )


class PaidNetwork:
    def __init__(self):
        self.calls = []
        self.cost = 0.001
        self.error = None
        self.empty = False
        self.missing_usage = False
        self.hook = None

    def post(self, session, url, **kwargs):
        payload = json.loads(kwargs["data"])
        self.calls.append((url, payload, kwargs))
        assert kwargs["allow_redirects"] is False
        assert kwargs["stream"] is True
        assert session.trust_env is False
        import base64

        if "input_audio" in payload:
            encoded = payload["input_audio"]["data"]
        else:
            encoded = payload["messages"][0]["content"][1]["input_audio"]["data"]
        with wave.open(io.BytesIO(base64.b64decode(encoded)), "rb") as recording:
            assert recording.getnchannels() == 1
            assert recording.getframerate() == 16000
            assert recording.getsampwidth() == 2
            assert recording.getnframes() > 0
        if self.hook:
            self.hook()
        if self.error:
            raise self.error
        usage = {} if self.missing_usage else {"usage": {"cost": self.cost}}
        if url.endswith("/audio/transcriptions"):
            text = "English original." if payload.get("language") == "en" else "Deutsches Original."
            result = {"text": "" if self.empty else text, **usage}
        else:
            prompt = payload["messages"][0]["content"][0]["text"]
            text = "Deutsche Übersetzung." if "into German" in prompt else "English translation."
            result = {"choices": [{"message": {"content": text}, "finish_reason": "stop"}], **usage}
        response = requests.Response()
        response.status_code = 200
        response.raw = io.BytesIO(json.dumps(result).encode())
        return response


@pytest.fixture
def paid_network(monkeypatch):
    network = PaidNetwork()

    def post(session, url, **kwargs):
        return network.post(session, url, **kwargs)

    monkeypatch.setattr(requests.Session, "post", post)

    def disallow(*args, **kwargs):
        raise AssertionError("Unexpected non-mocked network request")

    monkeypatch.setattr(requests.Session, "request", disallow)
    return network


def wait_job(client, job_id: str) -> dict:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/transcriptions/{job_id}", headers=HEADERS)
        assert response.status_code == 200, response.text
        job = response.json()
        if job["status"] not in {"queued", "running"}:
            return job
        time.sleep(0.025)
    raise AssertionError("Job did not reach a terminal status")
