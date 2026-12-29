from __future__ import annotations

import base64
import difflib
import io
import logging
import math
import queue
import re
import tempfile
import threading
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path

from pipeline import audio
from pipeline.openrouter import OpenRouter

from .config import Settings
from .models import (
    Job,
    Language,
    LocalRequest,
    LocalSource,
    Record,
    TranscriptionRequest,
    Video,
    YoutubeSource,
    now,
)
from .sources import LocalFiles, SourceError, check_duration, identity, probe, youtube_audio
from .storage import Store

logger = logging.getLogger(__name__)


class QueueFull(ValueError):
    pass


class BudgetExceeded(ValueError):
    pass


class Stopping(Exception):
    pass


def timestamp(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 3600:02d}:{total // 60 % 60:02d}:{total % 60:02d}"


@dataclass(frozen=True)
class TranscriptBlock:
    start: float
    end: float
    text: dict[Language, str]


def render_markdown(title: str, language: Language, blocks: list[TranscriptBlock]) -> str:
    safe_title = re.sub(r"[\r\n\x00-\x1f]", " ", title)
    sections = [f"# {safe_title}", f"Language: {language}"]
    sections.extend(
        f"## {timestamp(block.start)} - {timestamp(block.end)}\n\n{block.text[language]}"
        for block in blocks
    )
    return "\n\n".join(sections) + "\n"


def quality_warnings(blocks: list[TranscriptBlock], source_language: Language) -> list[str]:
    warnings = set()
    other = "de" if source_language == "en" else "en"
    for block in blocks:
        for language, text in block.text.items():
            words = text.lower().split()
            if len(words) >= 15 and not re.search(r"[.!?]", text):
                warnings.add(f"Review {language} punctuation near {timestamp(block.start)}.")
            for size in range(1, 6):
                if any(
                    words[start : start + size] * 4 == words[start : start + size * 4]
                    for start in range(max(0, len(words) - size * 4 + 1))
                ):
                    warnings.add(
                        f"Review repeated {language} speech near {timestamp(block.start)}."
                    )
        source = block.text[source_language].lower().split()[:256]
        target = block.text[other].lower().split()[:256]
        if difflib.SequenceMatcher(None, source, target, autojunk=False).ratio() > 0.85:
            warnings.add(f"Review potentially untranslated speech near {timestamp(block.start)}.")
    return sorted(warnings)[:100]


class Worker:
    def __init__(self, settings: Settings, store: Store):
        self.settings = settings
        self.store = store
        self.local = LocalFiles(settings.source_dir, settings.max_source_bytes)
        self.queue: queue.Queue[str] = queue.Queue(maxsize=settings.max_queue)
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._run, name="transcription-worker", daemon=False)

    def start(self) -> None:
        self.thread.start()

    def shutdown(self) -> None:
        self.stopping.set()
        if self.thread.is_alive():
            self.thread.join()
        with self.store.lock:
            for record in list(self.store.records.values()):
                if record.job.status == "queued":
                    self.store.update(
                        record.job.id,
                        status="interrupted",
                        stage="interrupted",
                        message="Service stopped before processing. No paid calls were retried.",
                    )

    def submit(self, request: TranscriptionRequest) -> Job:
        fingerprint = (
            self.local.identify(request.path) if isinstance(request, LocalRequest) else None
        )
        key = identity(request, fingerprint)
        with self.store.lock:
            if self.stopping.is_set():
                raise QueueFull("Service is stopping")
            try:
                self.store.finish_deletion(key)
            except OSError:
                raise QueueFull("Saved transcription cleanup is pending. Retry later.") from None
            matches = [record for record in self.store.records.values() if record.key == key]
            for record in reversed(matches):
                if record.job.status in {"queued", "running"} or (
                    record.job.status == "completed" and record.job.video_id in self.store.videos
                ):
                    return record.job
            if len(self.store.records) >= self.settings.max_records:
                raise QueueFull("Job storage limit reached")
            video_exists = key in self.store.videos
            reserved_videos = set(self.store.videos) | {
                record.key
                for record in self.store.records.values()
                if record.job.status in {"queued", "running"}
            }
            if not video_exists and len(reserved_videos) >= self.settings.max_videos:
                raise QueueFull("Video library limit reached")
            if not video_exists and self.queue.full():
                raise QueueFull("Transcription queue is full")
            job = Job(
                id=uuid.uuid4().hex,
                status="completed" if video_exists else "queued",
                stage="completed" if video_exists else "queued",
                processed=0,
                total=0,
                video_id=key if video_exists else None,
                created_at=now(),
            )
            self.store.save(Record(job=job, request=request, key=key, fingerprint=fingerprint))
            if not video_exists:
                self.queue.put_nowait(job.id)
            return job

    def _run(self) -> None:
        while not self.stopping.is_set():
            try:
                job_id = self.queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._process(job_id)
            except Stopping:
                self.store.update(
                    job_id,
                    status="interrupted",
                    stage="interrupted",
                    message="Service stopped. Paid calls will not be retried automatically.",
                )
            except (SourceError, BudgetExceeded) as error:
                self.store.update(job_id, status="failed", stage="failed", message=str(error))
            except Exception:
                logger.error("Transcription job %s failed; external error details withheld", job_id)
                self.store.update(
                    job_id,
                    status="failed",
                    stage="failed",
                    message="Transcription failed. Paid requests are not retried automatically.",
                )
            finally:
                self.queue.task_done()

    def _checkpoint(self) -> None:
        if self.stopping.is_set():
            raise Stopping

    def _reserve(self, job_id: str, duration: float, count: int) -> float:
        estimate = max(duration / 60, count * 0.5) * self.settings.reserve_usd_per_minute
        if estimate > self.settings.max_spend_usd:
            raise BudgetExceeded("Estimated transcription cost exceeds the per-job spending limit")
        with self.store.lock:
            record = self.store.records[job_id]
            date = now()[:10]
            if self.store.daily_reserved(date) + estimate > self.settings.daily_budget_usd:
                raise BudgetExceeded("Daily transcription spending limit reached")
            self.store.save(
                record.model_copy(
                    update={"reserved_usd": estimate, "budget_date": date, "paid_started": True}
                )
            )
        return estimate

    def _process(self, job_id: str) -> None:
        self._checkpoint()
        record = self.store.update(job_id, status="running", stage="preparing")
        request = record.request
        with tempfile.TemporaryDirectory(prefix="transcribe-") as temporary:
            directory = Path(temporary)
            if isinstance(request, LocalRequest):
                media = directory / ("input" + Path(request.path).suffix.lower())
                self.local.snapshot(request.path, record.fingerprint, media)
                title = Path(request.path).stem.strip() or "Video"
                channel = ""
                source = LocalSource(path=request.path)
            else:
                media, title, channel = youtube_audio(
                    request.url, directory, self.settings, checkpoint=self._checkpoint
                )
                source = YoutubeSource(url=request.url)
            self._checkpoint()
            duration = probe(media, self.settings)
            self._checkpoint()
            minimum = math.ceil(duration / 30) * 0.5 * self.settings.reserve_usd_per_minute
            if minimum > self.settings.max_spend_usd:
                raise BudgetExceeded(
                    "Estimated transcription cost exceeds the per-job spending limit"
                )
            wav = directory / "audio.wav"
            self.store.update(job_id, stage="extracting")
            audio.extract_audio(
                media,
                wav,
                None,
                timeout=self.settings.command_timeout,
                max_seconds=self.settings.max_duration_seconds + 1,
                restricted=True,
            )
            self._checkpoint()
            with wave.open(str(wav), "rb") as recording:
                duration = check_duration(
                    recording.getnframes() / recording.getframerate(), self.settings
                )
                blocks, _ = audio.segment(
                    wav,
                    duration,
                    timeout=self.settings.command_timeout,
                    checkpoint=self._checkpoint,
                )
                if not blocks:
                    raise SourceError("Video contains no usable audio")
                total = len(blocks) * 2
                self.store.update(job_id, stage="transcribing", total=total)
                self._checkpoint()
                reserved = self._reserve(job_id, duration, len(blocks))
                results, missing_usage = self._transcribe(
                    job_id, recording, blocks, request, reserved
                )
            self._checkpoint()
            markdown = {
                language: render_markdown(title, language, results) for language in ("en", "de")
            }
            size = sum(len(text.encode("utf-8")) for text in markdown.values())
            if size > self.settings.max_markdown_bytes:
                raise SourceError("Transcription output exceeded the configured size limit")
            warnings = quality_warnings(results, request.source_language)
            if missing_usage:
                warnings.append(
                    "Provider usage was unavailable. The full estimated budget remains reserved."
                )
            video = Video(
                id=record.key,
                title=title[:500],
                channel=channel[:500],
                source=source,
                duration_seconds=duration,
                created_at=now(),
                size_bytes=size,
                warnings=warnings,
            )
            self.store.update(job_id, stage="saving")
            self.store.publish(video, markdown)
            self.store.update(
                job_id,
                status="completed",
                stage="completed",
                video_id=video.id,
                processed=total,
            )

    def _transcribe(
        self,
        job_id: str,
        recording: wave.Wave_read,
        blocks: list[audio.Block],
        request: TranscriptionRequest,
        reserved: float,
    ) -> tuple[list[TranscriptBlock], bool]:
        results = []
        missing_usage = False
        api = OpenRouter(
            self.settings.openrouter_key.get_secret_value(),
            timeout=self.settings.network_timeout,
            tries=1,
        )
        charged = 0.0
        output_bytes = 0
        call_allowance = reserved / (2 * len(blocks))
        try:
            for index, block in enumerate(blocks):
                self._checkpoint()
                recording.setpos(int(block.start * recording.getframerate()))
                frames = recording.readframes(round(block.duration * recording.getframerate()))
                buffer = io.BytesIO()
                with wave.open(buffer, "wb") as chunk:
                    chunk.setnchannels(1)
                    chunk.setsampwidth(2)
                    chunk.setframerate(recording.getframerate())
                    chunk.writeframes(frames)
                encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                texts = {}
                target = "de" if request.source_language == "en" else "en"
                for language in (request.source_language, target):
                    self._checkpoint()
                    if charged + call_allowance > reserved + 1e-9:
                        raise BudgetExceeded(
                            "Provider cost exceeded the reserved budget; remaining calls stopped"
                        )
                    self.store.update(job_id, stage="transcribing" if not texts else "translating")
                    if not texts:
                        text = api.transcribe(encoded, request.source_language)
                    else:
                        text = api.translate(encoded, target)
                    missing_usage |= api.last_cost is None
                    charged += max(call_allowance, api.last_cost or 0.0)
                    if charged > reserved:
                        with self.store.lock:
                            record = self.store.records[job_id]
                            self.store.save(record.model_copy(update={"reserved_usd": charged}))
                    if charged > reserved + 1e-9:
                        raise BudgetExceeded(
                            "Provider cost exceeded the reserved budget; remaining calls stopped"
                        )
                    output_bytes += len(text.encode("utf-8")) + 100
                    if output_bytes > self.settings.max_markdown_bytes:
                        raise SourceError("Transcription output exceeded the configured size limit")
                    texts[language] = text
                    self.store.update(job_id, processed=index * 2 + len(texts))
                results.append(TranscriptBlock(start=block.start, end=block.end, text=texts))
        finally:
            try:
                if api.spend > reserved:
                    with self.store.lock:
                        record = self.store.records[job_id]
                        self.store.save(record.model_copy(update={"reserved_usd": api.spend}))
            finally:
                api.close()
        return results, missing_usage
