from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest

from transcription_service.models import LocalRequest, now
from transcription_service.storage import Store

from .conftest import TOKEN


def test_sigterm_during_media_preparation_persists_interrupted_job(tmp_path):
    binaries = tmp_path / "bin"
    binaries.mkdir()
    entered = tmp_path / "probe-entered"
    release = tmp_path / "probe-release"
    unexpected = tmp_path / "unexpected-ffmpeg"
    probe = binaries / "ffprobe"
    probe.write_text(
        f"#!{sys.executable}\n"
        "import time\nfrom pathlib import Path\n"
        f"Path({str(entered)!r}).touch()\n"
        "deadline = time.monotonic() + 10\n"
        f"while not Path({str(release)!r}).exists() and time.monotonic() < deadline:\n"
        "    time.sleep(0.01)\n"
        "print('1.2')\n"
    )
    probe.chmod(0o700)
    ffmpeg = binaries / "ffmpeg"
    ffmpeg.write_text(
        f"#!{sys.executable}\nfrom pathlib import Path\n"
        f"Path({str(unexpected)!r}).touch()\nraise SystemExit(1)\n"
    )
    ffmpeg.chmod(0o700)
    source = tmp_path / "source"
    source.mkdir()
    (source / "test.mp4").write_bytes(b"media fixture")
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    data = tmp_path / "data"
    process = subprocess.Popen(
        [sys.executable, "-m", "transcription_service", "--port", str(port)],
        env={
            **os.environ,
            "PATH": str(binaries) + os.pathsep + os.environ["PATH"],
            "TRANSCRIBE_API_TOKEN": TOKEN,
            "TRANSCRIBE_DATA_DIR": str(data),
            "TRANSCRIBE_SOURCE_DIR": str(source),
            "OPENROUTER_API_KEY": "fixture-not-a-real-key",
        },
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    address = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 10
        while True:
            try:
                with urllib.request.urlopen(address + "/health", timeout=1):
                    break
            except urllib.error.URLError:
                assert process.poll() is None
                assert time.monotonic() < deadline
                time.sleep(0.05)
        request = urllib.request.Request(
            address + "/api/v1/transcriptions",
            data=LocalRequest(kind="local", path="test.mp4", source_language="en")
            .model_dump_json()
            .encode(),
            headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=2) as response:
            job = json.load(response)
        while not entered.exists():
            assert time.monotonic() < deadline
            time.sleep(0.01)
        process.terminate()
        shutdown = b""
        while b"Waiting for application shutdown" not in shutdown:
            assert time.monotonic() < deadline
            shutdown += process.stderr.readline()
        release.touch()
        process.wait(timeout=10)
        assert process.returncode in {0, -signal.SIGTERM}
        assert not unexpected.exists()
    finally:
        release.touch()
        if process.poll() is None:
            process.terminate()
        process.wait(timeout=15)
    store = Store(data)
    store.open()
    try:
        assert store.records[job["id"]].job.status == "interrupted"
        assert store.daily_reserved(now()[:10]) == 0
    finally:
        store.close()


def test_real_http_launcher_and_graceful_shutdown(tmp_path):
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    environment = {
        **os.environ,
        "TRANSCRIBE_API_TOKEN": TOKEN,
        "TRANSCRIBE_DATA_DIR": str(tmp_path / "runtime-data"),
        "TRANSCRIBE_SOURCE_DIR": str(tmp_path / "no-source"),
        "OPENROUTER_API_KEY": "",
    }
    process = subprocess.Popen(
        [sys.executable, "-m", "transcription_service", "--port", str(port)],
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    address = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 10
        while True:
            try:
                with urllib.request.urlopen(address + "/health", timeout=1) as response:
                    health = json.load(response)
                break
            except urllib.error.URLError:
                assert process.poll() is None
                assert time.monotonic() < deadline
                time.sleep(0.05)
        assert health == {"status": "ok", "configured": False, "source_available": False}
        with pytest.raises(urllib.error.HTTPError) as denied:
            urllib.request.urlopen(address + "/api/v1/videos", timeout=2)
        assert denied.value.code == 401
        denied.value.close()
        request = urllib.request.Request(
            address + "/api/v1/videos", headers={"Authorization": f"Bearer {TOKEN}"}
        )
        with urllib.request.urlopen(request, timeout=2) as response:
            assert json.load(response) == {"items": []}
    finally:
        process.terminate()
        process.wait(timeout=15)
    assert process.returncode in {0, -signal.SIGTERM}
    assert b"Application shutdown complete" in process.stderr.read()
    store = Store(tmp_path / "runtime-data")
    store.open()
    store.close()
