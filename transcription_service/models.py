from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Annotated, Literal
from urllib.parse import parse_qs, urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Language = Literal["en", "de"]
VIDEO_ID = r"^v-[0-9a-f]{64}$"
JOB_ID = r"^[0-9a-f]{32}$"


def now() -> str:
    return datetime.now(UTC).isoformat()


def canonical_youtube(value: str) -> str:
    parsed = urlsplit(value)
    if (
        parsed.scheme != "https"
        or parsed.username
        or parsed.password
        or parsed.port
        or parsed.fragment
        or parsed.netloc not in {"www.youtube.com", "youtube.com", "m.youtube.com", "youtu.be"}
    ):
        raise ValueError("Use a single HTTPS YouTube video URL")
    query = parse_qs(parsed.query, keep_blank_values=True)
    if any(len(values) != 1 for values in query.values()):
        raise ValueError("Duplicate YouTube URL parameters are not allowed")
    share_parameters = {"si", "t", "start", "feature"}
    if parsed.netloc == "youtu.be" and set(query) <= share_parameters:
        video_id = parsed.path.removeprefix("/")
    elif parsed.path == "/watch" and "v" in query and set(query) <= share_parameters | {"v"}:
        video_id = query["v"][0]
    else:
        raise ValueError("Use a single YouTube watch URL, not a playlist")
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("Invalid YouTube video ID")
    return f"https://www.youtube.com/watch?v={video_id}"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class YoutubeRequest(StrictModel):
    kind: Literal["youtube"]
    url: str = Field(max_length=256)
    source_language: Language

    @field_validator("url")
    @classmethod
    def normalize_url(cls, value: str) -> str:
        return canonical_youtube(value)


class LocalRequest(StrictModel):
    kind: Literal["local"]
    path: str = Field(min_length=1, max_length=1024)
    source_language: Language

    @field_validator("path")
    @classmethod
    def relative_path(cls, value: str) -> str:
        if (
            value.startswith("/")
            or "\\" in value
            or any(ord(c) < 32 for c in value)
            or any(p in {"", ".", ".."} for p in value.split("/"))
        ):
            raise ValueError("Use a relative path within the configured source folder")
        return value


TranscriptionRequest = Annotated[YoutubeRequest | LocalRequest, Field(discriminator="kind")]


class YoutubeSource(StrictModel):
    kind: Literal["youtube"] = "youtube"
    url: str


class LocalSource(StrictModel):
    kind: Literal["local"] = "local"
    path: str


class Video(StrictModel):
    id: str = Field(pattern=VIDEO_ID)
    title: str = Field(max_length=500)
    channel: str = Field(max_length=500)
    source: Annotated[YoutubeSource | LocalSource, Field(discriminator="kind")]
    duration_seconds: float = Field(gt=0, allow_inf_nan=False)
    created_at: str
    languages: tuple[Literal["en"], Literal["de"]] = ("en", "de")
    size_bytes: int = Field(ge=0)
    warnings: list[str]


class Job(StrictModel):
    id: str = Field(pattern=JOB_ID)
    status: Literal["queued", "running", "completed", "failed", "interrupted", "deleted"]
    stage: str
    processed: int = Field(ge=0)
    total: int = Field(ge=0)
    video_id: str | None = Field(default=None, pattern=VIDEO_ID)
    message: str | None = None
    created_at: str

    @model_validator(mode="after")
    def completed_video(self) -> Job:
        if self.status == "completed" and self.video_id is None:
            raise ValueError("Completed job requires a video")
        if self.status == "deleted" and self.video_id is not None:
            raise ValueError("Deleted job must not reference a video")
        if self.processed > self.total:
            raise ValueError("Processed count exceeds total")
        return self


class Record(StrictModel):
    job: Job
    request: TranscriptionRequest
    key: str = Field(pattern=VIDEO_ID)
    fingerprint: str | None = None
    reserved_usd: float = 0.0
    budget_date: str = ""
    paid_started: bool = False
