# Transcribe

Create feature branches; preserve the existing GPU CLI while changing the CPU service independently.

The `ai-starter/` checkout contains shared AI standards. Read its `AGENTS.md` and relevant security, coding and API-design skills before changing those boundaries. Keep that nested clone untracked. Use `uv` and Ruff for the hosted service and commit `uv.lock`; do not install the legacy GPU requirements to run the service. Never read or commit `.env`, expose credentials, or upload user media without an explicit transcription request.

The HTTP service lives in `transcription_service/`; shared audio and OpenRouter adapters live in `pipeline/`. Both service languages use hosted Voxtral, not Torch or Granite. Preserve confined read-only local sources, authenticated APIs, atomic Markdown publication, durable jobs, single-writer locks, pre-call budget reservations and duplicate prevention. Never retry paid work automatically after interruption. Do not remove the data-directory lock file or delete records to recover a service.

Run `uv run pytest`, `uv run ruff check transcription_service pipeline/openrouter.py tests`, `uv run ruff format --check transcription_service pipeline/openrouter.py tests`, and `uv build` for service changes. For packaging changes, build the actual image, run `deploy/verify_manifests.py` and validate rendered Kubernetes schemas. Keep one replica and Recreate while storage is filesystem-backed. Do not claim cluster deployment without rollout and live verification.

Documentation under `docs/` uses YAML frontmatter as described in `ai-starter/AGENTS.md`. Keep local credentials/data untracked. Wait for active jobs before graceful restarts and verify the replacement service and its Leshrug client.
