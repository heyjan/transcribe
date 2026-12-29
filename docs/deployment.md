---
title: "Deploy the hosted transcription service"
type: "guide"
status: "active"
tags: ["deployment", "kubernetes", "talos"]
created: "2026-11-11"
---

# Deploy the hosted transcription service

Use this guide to deploy the CPU-only API on Kubernetes, including Talos clusters. Audio leaves the cluster for OpenRouter. The GPU CLI is not the deployed service.

The manifests are deployment templates, not evidence of a running installation. No target cluster has been contacted. Read the [runtime reference](service-reference.md) before changing storage or resource limits.

## Prepare the cluster

1. Select the intended kubeconfig context with your normal operator tooling. Check `kubectl config current-context` and `kubectl cluster-info`.
2. Confirm that the cluster has a CSI driver and a default StorageClass. If it has no default, set `storageClassName` in `deploy/k8s/base/pvc.yaml`.
3. Confirm that the CSI driver supports writable volumes for UID and GID `10001`. The pod requests `fsGroup: 10001`; it has no root init container to repair permissions.
4. Allow outbound DNS and HTTPS for YouTube downloads and OpenRouter API calls. Keep inbound access private. No Ingress, NodePort, or LoadBalancer is supplied.

Do not install Python, ffmpeg, JavaScript, or model weights on Talos nodes. These dependencies belong in the image. Talos does not provide persistent storage by itself.

## Build and validate the image

Build from the repository root with the committed `uv.lock`.

```sh
podman build -t ghcr.io/YOUR-ACCOUNT/transcribe:YOUR-TAG .
```

Use Docker instead of Podman if that is your image builder. Build for the CPU architecture of your nodes. The base image tags are pinned, and ffmpeg has an exact Debian package version. Record the final image digest after publishing through your approved registry workflow.

Replace `ghcr.io/example/transcribe:replace-me` in `deploy/k8s/base/deployment.yaml` with that digest. Configure an `imagePullSecret` if your registry is private.

The image adds an explicitly pinned `yt-dlp-ejs` package to the frozen application dependencies and checks its import. Deno is included for YouTube JavaScript challenges. Review both pins when updating `yt-dlp`. For local YouTube execution outside the image, add `yt-dlp[default]` or an explicit compatible `yt-dlp-ejs` dependency through `uv`. Do not enable remote challenge-component downloads.

Run the local policy checks. They render both variants without contacting a cluster.

```sh
uv run --no-project --with pyyaml==6.0.3 python deploy/verify_manifests.py
kubectl kustomize deploy/k8s/base
kubectl kustomize deploy/k8s/overlays/local-source
```

If `kubectl` is outside your `PATH`, set `KUBECTL` to its absolute path for the Python verifier. If you have `kubeconform`, validate the rendered schema too.

```sh
kubectl kustomize deploy/k8s/base | kubeconform -strict -summary
kubectl kustomize deploy/k8s/overlays/local-source | kubeconform -strict -summary
```

## Create credentials outside Git

Keep the shared API token and the OpenRouter key outside the repository. Never read or commit an existing `.env` file to populate Kubernetes resources. Use your secret manager or private files instead.

For a new installation, create a token once. Do not overwrite a token used by an existing client.

```sh
umask 077
mkdir -p "$HOME/.config/transcribe"
openssl rand -hex 32 | tr -d '\n' > "$HOME/.config/transcribe/api-token"
read -rsp 'OpenRouter API key: ' OPENROUTER_KEY
printf '\n'
printf '%s' "$OPENROUTER_KEY" > "$HOME/.config/transcribe/openrouter-api-key"
unset OPENROUTER_KEY
kubectl apply -f deploy/k8s/base/namespace.yaml
kubectl -n transcribe create secret generic transcribe-secrets \
  --from-file=api-token="$HOME/.config/transcribe/api-token" \
  --from-file=openrouter-api-key="$HOME/.config/transcribe/openrouter-api-key"
```

The token must contain at least 32 non-whitespace ASCII characters. Do not add trailing newlines to either file. The checked-in resources contain Secret references, not Secret values.

## Deploy one writer

Review `TRANSCRIBE_MAX_DURATION_SECONDS`, `TRANSCRIBE_MAX_SPEND_USD`, and `TRANSCRIBE_DAILY_BUDGET_USD` in the ConfigMap before accepting submissions.

```sh
kubectl apply -k deploy/k8s/base
kubectl -n transcribe rollout status deployment/transcribe
kubectl -n transcribe get pods,pvc,service
kubectl -n transcribe port-forward service/transcribe 8002:8002
```

In a second terminal, check the process and the authenticated library.

```sh
curl --fail http://127.0.0.1:8002/health
TOKEN=$(<"$HOME/.config/transcribe/api-token")
curl --fail -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8002/api/v1/videos
unset TOKEN
```

Expect `status: ok` and `configured: true` from health. `source_available: false` is normal without the optional source mount. An empty installation returns an empty video list. A request without the Bearer token must fail with `401`.

Keep `replicas: 1` and `strategy.type: Recreate`. Do not add an HPA or multiple Uvicorn workers. The service owns a filesystem lock and one serial worker. Wait for active transcription jobs to finish before planned upgrades. Interrupted jobs retain their status after a restart. Check the job status before submitting a deliberate retry, since hosted calls may already have been charged.

## Connect Leshrug

Leshrug's deployment ConfigMap uses `http://transcribe.transcribe.svc.cluster.local:8002`. Its server reads the API token from the `transcribe-client` Secret in the `leshrug` namespace. It never receives the OpenRouter key.

After the `leshrug` namespace exists, create the client Secret with the same token file.

```sh
kubectl -n leshrug create secret generic transcribe-client \
  --from-file=api-token="$HOME/.config/transcribe/api-token"
```

Apply the reviewed Leshrug deployment through its normal release procedure. Its Secret reference is optional so an installation without video integration can still start. Without the token, transcription requests cannot succeed. If your cluster uses a different DNS suffix, change `TRANSCRIBE_URL` accordingly.

Verify `/api/media-library/video-health` through your actual Leshrug address. Submit a short approved video from the Video tab, wait for completion, and download both language files. Confirm the audio disclosure before sending private material.

## Mount an existing video library read-only

Provide a PVC named `local-video-source` in the `transcribe` namespace. Populate it outside this service. Grant UID or GID `10001` read access to the directories and files.

Do not assume that a host directory on the Talos node is a PVC. Use a CSI-backed volume. If another pod already uses the volume, confirm that its access mode and node placement allow this reader.

Change `claimName` in `deploy/k8s/overlays/local-source/local-source.yaml` if needed. Apply the overlay instead of the base.

```sh
kubectl apply -k deploy/k8s/overlays/local-source
```

The overlay mounts `/videos` read-only and sets `TRANSCRIBE_SOURCE_DIR`. It does not create or populate the source PVC. Check that health reports `source_available: true` and that authenticated `GET /api/v1/files` lists only the intended source files.

## Back up and restore transcripts

Stop accepting submissions and wait for active work to finish before a consistent backup. Use your storage provider's snapshot or backup procedure for the whole `transcribe-data` PVC. Preserve metadata, Markdown, job records, and spend records together. Back up credentials separately through your secret manager.

Restore the PVC before starting the replacement pod. Keep a single writer during the restore. Verify both language downloads and the job list after restart. Do not delete the PVC or remove its filesystem lock to force startup.

For an unhealthy pod, inspect `kubectl -n transcribe describe pod POD-NAME` and `kubectl -n transcribe logs deployment/transcribe`. Check Secret names, PVC binding, writable `/data`, and scratch-space limits before changing probes.
