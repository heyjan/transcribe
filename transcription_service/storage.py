from __future__ import annotations

import fcntl
import os
import re
import shutil
import stat
import threading
import uuid
from pathlib import Path

from .models import VIDEO_ID, Record, Video


class ActiveTranscription(ValueError):
    pass


def sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write(path: Path, data: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as output:
            os.chmod(temporary, 0o600)
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


class Store:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.jobs_dir = self.root / "jobs"
        self.videos_dir = self.root / "videos"
        self.lock = threading.RLock()
        self.records: dict[str, Record] = {}
        self.videos: dict[str, Video] = {}
        self._lock_file = None

    def open(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._lock_file = (self.root / ".service.lock").open("a+")
        try:
            fcntl.flock(self._lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock_file.close()
            self._lock_file = None
            raise RuntimeError("Another transcription process owns this data directory") from None
        try:
            self.jobs_dir.mkdir(exist_ok=True, mode=0o700)
            self.videos_dir.mkdir(exist_ok=True, mode=0o700)
            if self.jobs_dir.is_symlink() or self.videos_dir.is_symlink():
                raise RuntimeError("Storage directories must not be symlinks")
            self.records.clear()
            self.videos.clear()
            for path in self.videos_dir.glob("v-*/metadata.json"):
                if path.parent.is_symlink() or path.is_symlink():
                    raise RuntimeError("Published video must not contain symlinks")
                video = Video.model_validate_json(path.read_bytes())
                if path.parent.name != video.id:
                    raise RuntimeError("Video metadata identity mismatch")
                for language in video.languages:
                    markdown = path.parent / f"{language}.md"
                    if markdown.is_symlink() or not markdown.is_file():
                        raise RuntimeError("Published video is incomplete")
                self.videos[video.id] = video
            for path in self.jobs_dir.glob("*.json"):
                record = Record.model_validate_json(path.read_bytes())
                if path.stem != record.job.id:
                    raise RuntimeError("Job identity mismatch")
                if record.job.status in {"queued", "running"}:
                    if record.key in self.videos:
                        record = record.model_copy(
                            update={
                                "job": record.job.model_copy(
                                    update={
                                        "status": "completed",
                                        "stage": "completed",
                                        "video_id": record.key,
                                        "processed": record.job.total,
                                        "message": None,
                                    }
                                )
                            }
                        )
                    else:
                        record = record.model_copy(
                            update={
                                "job": record.job.model_copy(
                                    update={
                                        "status": "interrupted",
                                        "stage": "interrupted",
                                        "message": "Service stopped. No paid calls were retried.",
                                    }
                                )
                            }
                        )
                    self.save(record)
                self.records[record.job.id] = record
            with self.lock:
                missing_publications = {
                    record.job.video_id
                    for record in self.records.values()
                    if record.job.video_id is not None and record.job.video_id not in self.videos
                }
                for video_id in missing_publications:
                    self._invalidate_publication(video_id)
                descriptor = self._open_videos()
                try:
                    for name in os.listdir(descriptor):
                        if name.startswith(".deleted-") and re.fullmatch(
                            VIDEO_ID, name.removeprefix(".deleted-")
                        ):
                            self._finish_deletion(name.removeprefix(".deleted-"), descriptor)
                finally:
                    os.close(descriptor)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self._lock_file is not None:
            fcntl.flock(self._lock_file, fcntl.LOCK_UN)
            self._lock_file.close()
            self._lock_file = None

    def save(self, record: Record) -> None:
        with self.lock:
            atomic_write(self.jobs_dir / f"{record.job.id}.json", record.model_dump_json().encode())
            self.records[record.job.id] = record

    def update(self, job_id: str, **changes) -> Record:
        with self.lock:
            record = self.records[job_id]
            updated = record.model_copy(update={"job": record.job.model_copy(update=changes)})
            self.save(updated)
            return updated

    def publish(self, video: Video, markdown: dict[str, str]) -> None:
        with self.lock:
            if video.id in self.videos:
                return
            staging = self.videos_dir / f".staging-{uuid.uuid4().hex}"
            staging.mkdir(mode=0o700)
            for language, text in markdown.items():
                atomic_write(staging / f"{language}.md", text.encode("utf-8"))
            atomic_write(staging / "metadata.json", video.model_dump_json().encode())
            sync_directory(staging)
            os.replace(staging, self.videos_dir / video.id)
            sync_directory(self.videos_dir)
            self.videos[video.id] = video

    def _open_videos(self) -> int:
        return os.open(self.videos_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)

    def _invalidate_publication(self, video_id: str) -> None:
        for record in list(self.records.values()):
            if record.job.video_id == video_id or (
                record.key == video_id and record.job.status == "completed"
            ):
                self.update(
                    record.job.id,
                    status="deleted",
                    stage="deleted",
                    video_id=None,
                    message="Saved transcription deleted. Source video was not removed.",
                )

    def _finish_deletion(self, video_id: str, descriptor: int) -> None:
        self._invalidate_publication(video_id)
        tombstone = f".deleted-{video_id}"
        try:
            info = os.stat(tombstone, dir_fd=descriptor, follow_symlinks=False)
        except FileNotFoundError:
            return
        if stat.S_ISDIR(info.st_mode):
            shutil.rmtree(tombstone, dir_fd=descriptor)
        else:
            os.unlink(tombstone, dir_fd=descriptor)
        os.fsync(descriptor)

    def finish_deletion(self, video_id: str) -> None:
        with self.lock:
            descriptor = self._open_videos()
            try:
                tombstone = f".deleted-{video_id}"
                if os.path.lexists(self.videos_dir / tombstone):
                    self._finish_deletion(video_id, descriptor)
            finally:
                os.close(descriptor)

    def delete(self, video_id: str) -> bool:
        with self.lock:
            if not re.fullmatch(VIDEO_ID, video_id):
                return False
            descriptor = self._open_videos()
            try:
                tombstone = f".deleted-{video_id}"
                pending = os.path.lexists(self.videos_dir / tombstone)
                if video_id not in self.videos and not pending:
                    return False
                if any(
                    record.job.status in {"queued", "running"} for record in self.records.values()
                ):
                    raise ActiveTranscription("Wait for active transcriptions before deleting")
                if video_id in self.videos:
                    os.replace(video_id, tombstone, src_dir_fd=descriptor, dst_dir_fd=descriptor)
                    del self.videos[video_id]
                    os.fsync(descriptor)
                self._finish_deletion(video_id, descriptor)
                return True
            finally:
                os.close(descriptor)

    def markdown(self, video_id: str, language: str) -> bytes:
        with self.lock:
            if video_id not in self.videos or language not in {"en", "de"}:
                raise FileNotFoundError("Video not found")
            return (self.videos_dir / video_id / f"{language}.md").read_bytes()

    def daily_reserved(self, date: str) -> float:
        return sum(
            record.reserved_usd for record in self.records.values() if record.budget_date == date
        )
