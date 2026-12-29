FROM docker.io/denoland/deno:bin-2.9.8 AS javascript
FROM ghcr.io/astral-sh/uv:0.9.5 AS uv
FROM docker.io/library/python:3.12.12-slim-bookworm

ARG FFMPEG_VERSION=7:5.1.9-0+deb12u1
ARG YTDLP_EJS_VERSION=0.8.0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH=/app/.venv/bin:$PATH \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/cache \
    DENO_DIR=/tmp/deno \
    TRANSCRIBE_DATA_DIR=/data

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       ca-certificates ffmpeg="${FFMPEG_VERSION}" \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 transcribe \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /tmp transcribe \
    && mkdir -p /app /data \
    && chown 10001:10001 /data

COPY --from=javascript /deno /usr/local/bin/deno
COPY --from=uv /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY transcription_service ./transcription_service
COPY pipeline ./pipeline
RUN uv sync --frozen --no-dev --no-editable \
    && uv pip install --no-deps "yt-dlp-ejs==${YTDLP_EJS_VERSION}" \
    && uv pip check \
    && python -c "import yt_dlp_ejs" \
    && deno --version \
    && ffmpeg -version

USER 10001:10001
EXPOSE 8002
CMD ["python", "-m", "transcription_service", "--host", "0.0.0.0", "--port", "8002"]
