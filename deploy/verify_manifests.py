from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import yaml

root = Path(__file__).resolve().parents[1]
kubectl = os.environ.get("KUBECTL") or shutil.which("kubectl")
if not kubectl:
    raise SystemExit("Set KUBECTL to a kubectl executable. No cluster connection is needed.")

for variant in ("base", "overlays/local-source"):
    rendered = subprocess.check_output(
        [kubectl, "kustomize", str(root / "deploy/k8s" / variant)], text=True
    )
    documents = [document for document in yaml.safe_load_all(rendered) if document]
    resources = {document["kind"]: document for document in documents}
    assert "Secret" not in resources, "Credentials must stay outside the repository."
    assert set(resources) == {
        "Namespace",
        "ConfigMap",
        "PersistentVolumeClaim",
        "Deployment",
        "Service",
    }
    for document in documents:
        if document["kind"] != "Namespace":
            assert document["metadata"]["namespace"] == "transcribe"
    spec = resources["Deployment"]["spec"]
    assert spec["replicas"] == 1
    assert spec["strategy"] == {"type": "Recreate"}
    pod = spec["template"]["spec"]
    assert pod["automountServiceAccountToken"] is False
    assert pod["terminationGracePeriodSeconds"] >= 660
    assert pod["securityContext"] == {
        "runAsNonRoot": True,
        "runAsUser": 10001,
        "runAsGroup": 10001,
        "fsGroup": 10001,
        "fsGroupChangePolicy": "OnRootMismatch",
        "seccompProfile": {"type": "RuntimeDefault"},
    }
    assert len(pod["containers"]) == 1
    container = pod["containers"][0]
    assert container["securityContext"] == {
        "allowPrivilegeEscalation": False,
        "readOnlyRootFilesystem": True,
        "capabilities": {"drop": ["ALL"]},
    }
    for probe in ("startupProbe", "readinessProbe", "livenessProbe"):
        assert container[probe]["httpGet"] == {"path": "/health", "port": "http"}
        assert container[probe]["timeoutSeconds"] >= 2
    env = {entry["name"]: entry for entry in container["env"]}
    for name, key in (
        ("TRANSCRIBE_API_TOKEN", "api-token"),
        ("OPENROUTER_API_KEY", "openrouter-api-key"),
    ):
        assert env[name] == {
            "name": name,
            "valueFrom": {"secretKeyRef": {"name": "transcribe-secrets", "key": key}},
        }
    volumes = {volume["name"]: volume for volume in pod["volumes"]}
    assert volumes["data"]["persistentVolumeClaim"]["claimName"] == "transcribe-data"
    assert volumes["tmp"]["emptyDir"] == {"sizeLimit": "8Gi"}
    assert not any("hostPath" in volume for volume in volumes.values())
    mounts = {mount["name"]: mount for mount in container["volumeMounts"]}
    assert mounts["data"]["mountPath"] == "/data"
    assert mounts["tmp"]["mountPath"] == "/tmp"
    for limits in container["resources"].values():
        assert {"cpu", "memory", "ephemeral-storage"} <= limits.keys()
        assert not any("gpu" in key.lower() for key in limits)
    service = resources["Service"]["spec"]
    assert service["type"] == "ClusterIP"
    assert service["selector"] == spec["selector"]["matchLabels"]
    assert service["ports"] == [{"name": "http", "port": 8002, "targetPort": "http"}]
    assert resources["PersistentVolumeClaim"]["spec"]["accessModes"] == ["ReadWriteOnce"]
    config = resources["ConfigMap"]["data"]
    assert config["TRANSCRIBE_DATA_DIR"] == "/data"
    if variant == "overlays/local-source":
        assert env["TRANSCRIBE_SOURCE_DIR"]["value"] == "/videos"
        assert mounts["local-source"] == {
            "name": "local-source",
            "mountPath": "/videos",
            "readOnly": True,
        }
        assert volumes["local-source"]["persistentVolumeClaim"] == {
            "claimName": "local-video-source",
            "readOnly": True,
        }
    else:
        assert "local-source" not in volumes
        assert "TRANSCRIBE_SOURCE_DIR" not in env
    print(f"PASS {variant}: storage, probes, secrets, resources, and security")
