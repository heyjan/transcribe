from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import subprocess
import sys
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from pipeline.audio import MEDIA_FORMATS
from pipeline.sources import VIDEO_EXTS, js_runtime_options

from .config import Settings
from .models import LocalRequest, TranscriptionRequest


class SourceError(ValueError):
    pass


class LocalFiles:
    def __init__(self, root: Path | None, max_bytes: int):
        self.root = root.resolve() if root else None
        self.max_bytes = max_bytes

    @property
    def available(self) -> bool:
        return self.root is not None and self.root.is_dir() and os.access(self.root, os.R_OK)

    @contextmanager
    def open(self, path: str):
        if not self.available or self.root is None:
            raise SourceError("Local source folder is not available")
        request = LocalRequest(kind="local", path=path, source_language="en")
        if Path(request.path).suffix.lower() not in VIDEO_EXTS:
            raise SourceError("Unsupported local video type")
        descriptor = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            parts = request.path.split("/")
            for component in parts[:-1]:
                child = os.open(
                    component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor
                )
                os.close(descriptor)
                descriptor = child
            file_descriptor = os.open(
                parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=descriptor
            )
            with os.fdopen(file_descriptor, "rb") as source:
                info = os.fstat(source.fileno())
                if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= self.max_bytes:
                    raise SourceError("Local video is empty, too large, or not a regular file")
                yield source
        except OSError:
            raise SourceError("Local video is not available within the source folder") from None
        finally:
            os.close(descriptor)

    @staticmethod
    def fingerprint(source: BinaryIO) -> str:
        info = os.fstat(source.fileno())
        identity = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        return hashlib.sha256(repr(identity).encode()).hexdigest()

    def identify(self, path: str) -> str:
        with self.open(path) as source:
            return self.fingerprint(source)

    def snapshot(self, path: str, fingerprint: str, destination: Path) -> None:
        with self.open(path) as source:
            if self.fingerprint(source) != fingerprint:
                raise SourceError("Local video changed after it was queued")
            written = 0
            with destination.open("xb") as output:
                while chunk := source.read(1024 * 1024):
                    written += len(chunk)
                    if written > self.max_bytes:
                        raise SourceError("Local video exceeds the size limit")
                    output.write(chunk)
            if self.fingerprint(source) != fingerprint:
                raise SourceError("Local video changed while it was copied")

    def listing(self, limit: int) -> list[dict]:
        if not self.available or self.root is None:
            return []
        items = []
        visited = 0
        for directory, names, files in os.walk(self.root, followlinks=False):
            names[:] = sorted(name for name in names if not (Path(directory) / name).is_symlink())
            for name in sorted(files):
                visited += 1
                if visited > 10_000 or len(items) >= limit:
                    return items
                path = Path(directory) / name
                if path.suffix.lower() not in VIDEO_EXTS:
                    continue
                relative = path.relative_to(self.root).as_posix()
                try:
                    with self.open(relative) as source:
                        items.append(
                            {"path": relative, "size_bytes": os.fstat(source.fileno()).st_size}
                        )
                except (SourceError, ValueError):
                    continue
        return items


def identity(request: TranscriptionRequest, fingerprint: str | None) -> str:
    payload = {"request": request.model_dump(), "fingerprint": fingerprint, "pipeline": 1}
    return "v-" + hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def run_command(command: list[str], timeout: int) -> str:
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL
        )
    except (subprocess.TimeoutExpired, OSError):
        raise SourceError("Media command timed out or is unavailable") from None
    if result.returncode:
        raise SourceError("Media could not be read or downloaded")
    if len(result.stdout) > 1_000_000:
        raise SourceError("Media command response exceeded its limit")
    return result.stdout


def check_duration(duration: float, settings: Settings) -> float:
    if not math.isfinite(duration) or not 0 < duration <= settings.max_duration_seconds:
        raise SourceError("Video exceeds the configured duration limit or has an invalid duration")
    return duration


def probe(path: Path, settings: Settings) -> float:
    value = run_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-format_whitelist",
            MEDIA_FORMATS,
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(path),
        ],
        settings.command_timeout,
    )
    try:
        return check_duration(float(value.strip()), settings)
    except ValueError:
        raise SourceError("Media duration is invalid or exceeds the configured limit") from None


def youtube_audio(
    url: str,
    directory: Path,
    settings: Settings,
    *,
    checkpoint: Callable[[], None] | None = None,
) -> tuple[Path, str, str]:
    base = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--ignore-config",
        "--no-playlist",
        "--no-cache-dir",
        "--socket-timeout",
        "15",
        "--retries",
        "0",
        "--fragment-retries",
        "0",
        *js_runtime_options("auto"),
    ]
    metadata = run_command(
        [
            *base,
            "--skip-download",
            "--print",
            '{"id":%(id)j,"title":%(title)j,"channel":%(channel)j,'
            '"duration":%(duration)j,"live_status":%(live_status)j}',
            url,
        ],
        settings.command_timeout,
    )
    try:
        info = json.loads(metadata)
        duration = float(info["duration"])
        if info["id"] != url.rsplit("=", 1)[-1] or info.get("live_status") in {
            "is_live",
            "is_upcoming",
            "post_live",
        }:
            raise ValueError("Not a finite single video")
        check_duration(duration, settings)
        title = str(info["title"])[:500]
        channel = str(info.get("channel") or "")[:500]
    except (ValueError, TypeError, KeyError):
        raise SourceError(
            "YouTube metadata is invalid, live, or exceeds the duration limit"
        ) from None
    if checkpoint is not None:
        checkpoint()
    output = directory / "youtube.%(ext)s"
    run_command(
        [
            *base,
            "--no-progress",
            "--max-filesize",
            str(settings.max_source_bytes),
            "--match-filters",
            f"duration <= {settings.max_duration_seconds} & !is_live",
            "-f",
            "bestaudio/best",
            "-o",
            str(output),
            url,
        ],
        settings.command_timeout,
    )
    files = [path for path in directory.glob("youtube.*") if not path.name.endswith(".part")]
    if len(files) != 1 or not 0 < files[0].stat().st_size <= settings.max_source_bytes:
        raise SourceError("YouTube download was unavailable or exceeded its size limit")
    return files[0], title, channel
