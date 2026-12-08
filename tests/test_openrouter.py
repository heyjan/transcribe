from __future__ import annotations

import io
import json

import pytest
import requests

from pipeline.openrouter import MAX_RESPONSE_BYTES, OpenRouter


@pytest.mark.parametrize("language", ["en", "de"])
def test_provider_endpoints_receive_documented_audio_shapes(monkeypatch, language):
    calls = []

    def post(session, url, **options):
        payload = json.loads(options["data"])
        calls.append((url, payload))
        response = requests.Response()
        response.status_code = 200
        result = (
            {"text": "Spoken text."}
            if url.endswith("/audio/transcriptions")
            else {
                "choices": [{"message": {"content": "Translated text."}, "finish_reason": "stop"}]
            }
        )
        response.raw = io.BytesIO(json.dumps({**result, "usage": {"cost": 0.001}}).encode())
        return response

    monkeypatch.setattr(requests.Session, "post", post)
    api = OpenRouter("test-key", tries=1)
    try:
        assert api.transcribe("encoded-wav", language) == "Spoken text."
        assert calls[0] == (
            "https://openrouter.ai/api/v1/audio/transcriptions",
            {
                "model": "mistralai/voxtral-mini-transcribe",
                "input_audio": {"data": "encoded-wav", "format": "wav"},
                "language": language,
            },
        )
        target = "de" if language == "en" else "en"
        assert api.translate("encoded-wav", target) == "Translated text."
        url, translation = calls[1]
        assert url == "https://openrouter.ai/api/v1/chat/completions"
        assert translation["model"] == "mistralai/voxtral-small-24b-2507"
        assert translation["messages"][0]["content"][1] == {
            "type": "input_audio",
            "input_audio": {"data": "encoded-wav", "format": "wav"},
        }
        assert ("German" if target == "de" else "English") in (
            translation["messages"][0]["content"][0]["text"]
        )
        assert api.spend == 0.002
    finally:
        api.close()


@pytest.mark.parametrize("status", [302, 429, 500])
def test_paid_requests_never_follow_redirects_or_retry_in_service(monkeypatch, status):
    calls = []

    def post(session, url, **options):
        calls.append((url, options))
        response = requests.Response()
        response.status_code = status
        response.headers["Location"] = "https://untrusted.example/collect"
        response.raw = io.BytesIO(b"provider-internal-error-secret")
        return response

    monkeypatch.setattr(requests.Session, "post", post)
    api = OpenRouter("test-key", tries=1)
    try:
        with pytest.raises(RuntimeError) as error:
            api._post("/audio/transcriptions", {})
        assert "secret" not in str(error.value)
        assert len(calls) == 1
        assert calls[0][1]["allow_redirects"] is False
    finally:
        api.close()


def test_paid_response_stream_is_bounded(monkeypatch):
    def post(session, url, **options):
        response = requests.Response()
        response.status_code = 200
        response.raw = io.BytesIO(b" " * (MAX_RESPONSE_BYTES + 1))
        return response

    monkeypatch.setattr(requests.Session, "post", post)
    api = OpenRouter("test-key", tries=1)
    try:
        with pytest.raises(RuntimeError, match="exceeded"):
            api._post("/audio/transcriptions", {})
    finally:
        api.close()
