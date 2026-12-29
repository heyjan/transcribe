from __future__ import annotations

import asyncio
import hmac
import json
import logging
import re
import time
from collections import deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from .config import Settings
from .models import JOB_ID, VIDEO_ID, Language, TranscriptionRequest
from .sources import SourceError
from .storage import ActiveTranscription, Store
from .worker import QueueFull, Worker

MAX_BODY_BYTES = 4096
MAX_JSON_BYTES = 2_000_000
logger = logging.getLogger(__name__)


def error_response(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message}}, status_code=status)


def bounded_json(value: object, status_code: int = 200) -> Response:
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) > MAX_JSON_BYTES:
        raise HTTPException(503, "Response exceeds the configured library limit")
    return Response(encoded, status_code=status_code, media_type="application/json")


class BoundaryMiddleware:
    def __init__(self, app, settings: Settings):
        self.app = app
        self.token = ("Bearer " + settings.api_token.get_secret_value()).encode("ascii")
        self.limit = settings.requests_per_minute
        self.requests: deque[float] = deque()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        if len(scope["path"]) + len(scope.get("query_string", b"")) > 2048:
            await error_response(414, "Request URL is too long")(scope, receive, send)
            return
        headers = scope.get("headers", [])
        if scope["path"] != "/health":
            values = [value for key, value in headers if key == b"authorization"]
            if len(values) != 1 or not hmac.compare_digest(values[0], self.token):
                await error_response(401, "Authentication required")(scope, receive, send)
                return
        current = time.monotonic()
        while self.requests and self.requests[0] <= current - 60:
            self.requests.popleft()
        if len(self.requests) >= self.limit:
            response = error_response(429, "Request rate limit reached")
            response.headers["Retry-After"] = "60"
            await response(scope, receive, send)
            return
        self.requests.append(current)
        lengths = [value for key, value in headers if key == b"content-length"]
        try:
            if len(lengths) > 1 or (lengths and not 0 <= int(lengths[0]) <= MAX_BODY_BYTES):
                raise ValueError
        except ValueError:
            await error_response(413, "Request body is too large or has an invalid length")(
                scope, receive, send
            )
            return
        body = bytearray()
        deadline = time.monotonic() + 10
        try:
            while True:
                message = await asyncio.wait_for(receive(), max(0.001, deadline - time.monotonic()))
                if message["type"] == "http.disconnect":
                    raise ClientDisconnect
                body.extend(message.get("body", b""))
                if len(body) > MAX_BODY_BYTES:
                    await error_response(413, "Request body is too large")(scope, receive, send)
                    return
                if not message.get("more_body", False):
                    break
        except (TimeoutError, ClientDisconnect):
            await error_response(408, "Request body timed out")(scope, receive, send)
            return
        delivered = False

        async def replay():
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        async def secure_send(message):
            if message["type"] == "http.response.start":
                message["headers"] = [
                    *message.get("headers", []),
                    (b"cache-control", b"no-store"),
                    (b"x-content-type-options", b"nosniff"),
                ]
            await send(message)

        await self.app(scope, replay, secure_send)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    store = Store(settings.data_dir)
    worker = Worker(settings, store)

    @asynccontextmanager
    async def lifespan(app):
        store.open()
        try:
            worker.start()
            yield
        finally:
            await run_in_threadpool(worker.shutdown)
            store.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.store = store
    app.state.worker = worker
    app.add_middleware(BoundaryMiddleware, settings=settings)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, error):
        return error_response(422, "Invalid request. Check the source and spoken language.")

    @app.exception_handler(HTTPException)
    async def http_error(request, error):
        response = error_response(error.status_code, str(error.detail))
        response.headers.update(error.headers or {})
        return response

    @app.exception_handler(Exception)
    async def unexpected_error(request, error):
        logger.error("Transcription API request failed; internal details withheld")
        return error_response(500, "The transcription service could not complete this request")

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "configured": settings.configured,
            "source_available": worker.local.available,
        }

    @app.get("/api/v1/files")
    def files():
        return bounded_json(
            {"available": worker.local.available, "items": worker.local.listing(settings.max_files)}
        )

    @app.get("/api/v1/videos")
    def videos():
        with store.lock:
            items = sorted(store.videos.values(), key=lambda video: video.created_at, reverse=True)
            return bounded_json({"items": [video.model_dump(mode="json") for video in items]})

    def find_video(video_id: str):
        with store.lock:
            if not re.fullmatch(VIDEO_ID, video_id) or video_id not in store.videos:
                raise HTTPException(404, "Video not found")
            return store.videos[video_id]

    @app.get("/api/v1/videos/{video_id}")
    def video(video_id: str):
        return find_video(video_id)

    @app.delete("/api/v1/videos/{video_id}", status_code=204)
    def delete_video(video_id: str):
        try:
            if not store.delete(video_id):
                raise HTTPException(404, "Video not found")
        except ActiveTranscription as error:
            raise HTTPException(409, str(error)) from None
        except OSError:
            raise HTTPException(503, "Deletion could not finish. Retry this request.") from None
        return Response(status_code=204)

    @app.get("/api/v1/videos/{video_id}/markdown/{language}")
    def markdown(video_id: str, language: Language):
        with store.lock:
            find_video(video_id)
            try:
                data = store.markdown(video_id, language)
            except FileNotFoundError:
                raise HTTPException(404, "Video not found") from None
        if len(data) > settings.max_markdown_bytes:
            raise HTTPException(503, "Markdown exceeds the configured size limit")
        return Response(data, media_type="text/markdown; charset=utf-8")

    @app.post("/api/v1/transcriptions", status_code=202)
    def transcribe(payload: TranscriptionRequest):
        if not settings.configured:
            raise HTTPException(503, "OpenRouter is not configured")
        if not worker.thread.is_alive():
            raise HTTPException(503, "Transcription worker is unavailable")
        try:
            job = worker.submit(payload)
        except SourceError as error:
            raise HTTPException(422, str(error)) from None
        except QueueFull as error:
            raise HTTPException(429, str(error), headers={"Retry-After": "30"}) from None
        return bounded_json(job.model_dump(mode="json"), 202)

    @app.get("/api/v1/transcriptions/{job_id}")
    def job(job_id: str):
        with store.lock:
            if not re.fullmatch(JOB_ID, job_id) or job_id not in store.records:
                raise HTTPException(404, "Transcription job not found")
            return store.records[job_id].job

    return app
