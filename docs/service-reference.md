---
title: "Hosted transcription runtime"
type: "guide"
status: "active"
tags: ["runtime", "storage", "standards"]
created: "2026-11-11"
---

# Hosted transcription runtime

This reference describes the CPU service packaging. The [deployment guide](deployment.md) contains the operational steps.

## Image

| Component | Version or source |
| --- | --- |
| Python | `3.12.12-slim-bookworm` |
| ffmpeg | Debian `7:5.1.9-0+deb12u1` |
| Deno | `2.9.8` |
| uv | `0.9.5` |
| Python dependencies | Frozen production dependencies from `uv.lock` |
| yt-dlp challenge package | `yt-dlp-ejs==0.8.0`, explicitly added by the image |
| Process | `python -m transcription_service --host 0.0.0.0 --port 8002` |
| HTTP | TCP `8002` |
| Identity | UID and GID `10001` |

The image contains no GPU stack or downloaded model weights. The Docker build context allows only dependency manifests, `transcription_service/`, and `pipeline/`. It excludes credentials, the nested starter clone, test fixtures, and transcript output. The build checks that the installed dependencies include `yt_dlp_ejs`.

The `yt-dlp-ejs` image pin matches the default extra required by the locked `yt-dlp` release. It supplements the application lock because the application currently depends on bare `yt-dlp`. Local execution outside the container requires this package separately.

The image tags pin releases, not content digests. Debian package versions can disappear from active mirrors. A failed package installation requires a reviewed pin update, not removal of the pin. A published image digest is the release artifact.

## Storage and process ownership

| Path | Backing storage | Access | Purpose |
| --- | --- | --- | --- |
| `/app` | Image | Read-only | Service and frozen virtual environment |
| `/data` | `transcribe-data` PVC, `10Gi` requested | Read-write | Markdown, metadata, jobs, spend records, and process lock |
| `/tmp` | Disk-backed `emptyDir`, `8Gi` limit | Read-write | Downloads, extracted audio, and JavaScript cache |
| `/videos` | Optional existing `local-video-source` PVC | Read-only | Local video inputs |

`/tmp` is disposable and is not a transcript backup. Scratch use counts against the pod's `10Gi` ephemeral-storage limit, alongside logs and writable container storage. The `8Gi` scratch limit leaves some space for those other uses. Actual node storage must support the workload.

The Deployment requests `250m` CPU, `256Mi` memory, and `1Gi` ephemeral storage. It limits the container to two CPUs, `2Gi` memory, and `10Gi` ephemeral storage. It does not request GPUs, privileged mode, host networking, or host paths.

One replica uses `Recreate` updates. The pod has no service-account token. Its root filesystem is read-only, privilege escalation is disabled, and all Linux capabilities are dropped. The namespace requests the Kubernetes restricted Pod Security Standard.

## Health checks

Startup, readiness, and liveness use unauthenticated `GET /health`. Startup allows up to 120 seconds for storage recovery. Readiness runs every ten seconds. Liveness runs every twenty seconds. Each HTTP probe has a two-second timeout.

These probes check the local API, not a paid OpenRouter call or a YouTube download. A remote outage does not cause a restart loop. Operators inspect the health response's `configured` and `source_available` fields separately. The required Secret references prevent normal pod startup when credentials are absent from Kubernetes.

The pod allows 660 seconds for termination. The worker checks for shutdown between source commands, extraction, and silence-detection attempts. Each media command has a default 300-second timeout. Planned upgrades still require draining active work first. The storage lock prevents a second writer from treating one transcript directory as its own.

## Service configuration

The Kubernetes ConfigMap sets these values.

| Variable | Value |
| --- | --- |
| `TRANSCRIBE_DATA_DIR` | `/data` |
| `TRANSCRIBE_MAX_DURATION_SECONDS` | `5400` |
| `TRANSCRIBE_MAX_SPEND_USD` | `30.0` |
| `TRANSCRIBE_DAILY_BUDGET_USD` | `60.0` |
| `TRANSCRIBE_RESERVE_USD_PER_MINUTE` | `0.25` |
| `TRANSCRIBE_MAX_SOURCE_BYTES` | `1073741824` |
| `TRANSCRIBE_MAX_QUEUE` | `4` |
| `TRANSCRIBE_NETWORK_TIMEOUT` | `120` |

The duration and budget values also match the application's defaults. Videos can last up to 90 minutes. Before paid calls, the worker reserves `max(duration_seconds / 60, block_count * 0.5) * 0.25` USD for both language outputs together. A 65-minute video with 163 pause-aligned blocks reserves $20.375, below the $30 job limit and $60 daily limit. Shorter blocks can require a larger reservation.

These spend values are application admission limits, not provider billing guarantees. The provider may charge for an interrupted request. Reservations remain in the durable daily ledger, including failed attempts. The local-source overlay alone sets `TRANSCRIBE_SOURCE_DIR=/videos`.

`TRANSCRIBE_API_TOKEN` comes from key `api-token` in Secret `transcribe-secrets`. `OPENROUTER_API_KEY` comes from key `openrouter-api-key` in that Secret. Neither value is present in the ConfigMap or checked-in manifests.

The ClusterIP address is `http://transcribe.transcribe.svc.cluster.local:8002` in clusters with the default DNS suffix. The API requires a Bearer token except for health. Leshrug sends the token from its server-side proxy, not from browser code.

## Submissions and retries

Single-video YouTube watch URLs and `youtu.be` links normalize to one canonical watch URL. The parser discards the optional `si`, `t`, `start`, and `feature` parameters before downloads and identity checks. It rejects playlists, duplicate parameters, and other query parameters. Timestamps do not trim the video.

Repeated submissions reuse queued or running jobs and completed jobs whose saved transcription still exists. Failed and interrupted jobs never restart automatically. Submitting the same source again after failure creates an explicit retry with a new job ID. The earlier attempt's reservation remains charged against its original daily limit. Hosted calls from that attempt may already have incurred a charge.

## Delete a saved transcription

`DELETE /api/v1/videos/{video_id}` requires the existing Bearer token. It removes both language Markdown files and the saved metadata. It does not delete, edit, or download the source video.

| Status | Meaning |
| --- | --- |
| `204` | Deletion completed, with no response body |
| `401` | Missing or invalid Bearer token |
| `404` | Unknown, invalid, or already deleted video ID |
| `409` | A transcription is queued or running anywhere in the service |
| `503` | Filesystem deletion could not finish. The same request can be retried. |

A successful deletion removes the video from the library and makes its metadata and both Markdown endpoints return `404`. Historical job records remain available for accounting. Jobs that referenced the removed publication become `deleted` with a null `video_id`. Reservations remain charged against their original daily limit. An explicit submission of the same source can create a new job and incur new provider charges.

Deletion holds the store lock shared with submissions, publication, and Markdown reads. It atomically renames the publication directory to `.deleted-{video_id}` and syncs the parent directory before it invalidates durable job references. It then removes the tombstone directory without following symlinks. Startup finishes interrupted deletions before the worker starts and never retries paid work. A filesystem failure can hide the publication before cleanup finishes. The tombstone remains available for a retry or startup recovery. A new submission must finish any pending cleanup for that identity before it can publish again.

The data-directory process lock and original source files are not part of deletion. Unrelated files and unfinished staging directories are not cleanup targets.

## Starter standards

`ai-starter/` is the retained local clone requested for standards reference. The parent repository ignores the entire directory, including its nested Git metadata. It is not a submodule and does not enter the container build context.

The clone's `AGENTS.md` specifies `uv` and `ruff` for Python, `pnpm` and `oxlint` for JavaScript and TypeScript, no credentials in source, no `.env` reads, and source files below its line cap. Its `docs/AGENTS.md` specifies YAML frontmatter and separate PRD, Arc42, and ADR documents. New service dependencies use `pyproject.toml` and `uv.lock`; legacy GPU CLI requirements remain separate.

Ignoring the clone does not install its hooks or copy its configuration into this repository. The parent repository retains its own Git history and workflow. Future standards updates require an explicit review of the clone rather than treating its nested repository as tracked application code.
