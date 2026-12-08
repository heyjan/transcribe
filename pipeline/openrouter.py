from __future__ import annotations

import json
import math
import time
from typing import Literal

import requests

API = "https://openrouter.ai/api/v1"
ASR_MODEL = "mistralai/voxtral-mini-transcribe"
AST_MODEL = "mistralai/voxtral-small-24b-2507"
LANGUAGES = {"en": "English", "de": "German"}
DE_PROMPT = (
    "Translate the speech in this audio into German. "
    "Reply with the German translation only, with proper punctuation and "
    "capitalization. Do not add commentary."
)
MAX_RESPONSE_BYTES = 256 * 1024


class OpenRouter:
    def __init__(self, key: str, timeout: int = 180, tries: int = 4):
        self.s = requests.Session()
        self.s.trust_env = False
        self.s.headers.update(
            {
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "X-Title": "hosted-transcribe",
            }
        )
        self.timeout = timeout
        self.tries = tries
        self.spend = 0.0
        self.last_cost: float | None = None

    def _post(self, path: str, payload: dict, tries: int | None = None) -> dict:
        attempts = self.tries if tries is None else tries
        for attempt in range(attempts):
            try:
                deadline = time.monotonic() + self.timeout
                with self.s.post(
                    f"{API}{path}",
                    data=json.dumps(payload),
                    timeout=(10, self.timeout),
                    stream=True,
                    allow_redirects=False,
                ) as response:
                    if response.status_code == 200:
                        body = bytearray()
                        for chunk in response.iter_content(8192):
                            if time.monotonic() > deadline:
                                raise RuntimeError("OpenRouter response exceeded its time limit")
                            body.extend(chunk)
                            if len(body) > MAX_RESPONSE_BYTES:
                                raise RuntimeError("OpenRouter response exceeded its limit")
                        result = json.loads(body)
                        if not isinstance(result, dict):
                            raise RuntimeError("Invalid OpenRouter response")
                        return result
                    if response.status_code < 500 and response.status_code != 429:
                        raise RuntimeError("OpenRouter rejected the request")
            except requests.RequestException:
                if attempt + 1 == attempts:
                    raise RuntimeError(
                        "OpenRouter request failed; billing may be uncertain"
                    ) from None
            if attempt + 1 < attempts:
                time.sleep(2**attempt)
        raise RuntimeError("OpenRouter request failed; billing may be uncertain")

    def transcribe(self, b64: str, language: Literal["en", "de"] | None = None) -> str:
        payload = {
            "model": ASR_MODEL,
            "input_audio": {"data": b64, "format": "wav"},
        }
        if language is not None:
            payload["language"] = language
        result = self._post("/audio/transcriptions", payload)
        self._bill(result)
        return self._text(result.get("text"))

    def translate(self, b64: str, language: Literal["en", "de"], max_tokens: int = 1024) -> str:
        prompt = (
            f"Translate the speech in this audio into {LANGUAGES[language]}. "
            f"Reply with the {LANGUAGES[language]} translation only, with proper punctuation "
            "and capitalization. Do not add commentary."
        )
        result = self._post(
            "/chat/completions",
            {
                "model": AST_MODEL,
                "temperature": 0,
                "top_p": 1,
                "max_tokens": max_tokens,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}},
                        ],
                    }
                ],
            },
        )
        self._bill(result)
        try:
            choice = result["choices"][0]
            if choice.get("finish_reason") == "length":
                raise RuntimeError("OpenRouter translation was truncated")
            return self._text(choice["message"]["content"])
        except (KeyError, IndexError, TypeError):
            raise RuntimeError("Invalid OpenRouter translation") from None

    def translate_de(self, b64: str) -> str:
        return self.translate(b64, "de")

    @staticmethod
    def _text(value: object) -> str:
        if not isinstance(value, str) or not value.strip() or len(value) > 64_000:
            raise RuntimeError("OpenRouter returned an empty or invalid transcript")
        return value.strip()

    def _bill(self, result: dict) -> None:
        usage = result.get("usage") or {}
        cost = usage.get("cost") if isinstance(usage, dict) else None
        self.last_cost = None
        if (
            isinstance(cost, (int, float))
            and not isinstance(cost, bool)
            and math.isfinite(cost)
            and cost >= 0
        ):
            self.last_cost = float(cost)
            self.spend += self.last_cost

    def close(self) -> None:
        self.s.close()
