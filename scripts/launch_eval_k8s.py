"""Launch evaluation script inside an NVIDIA H200 MIG GPU pod on Kubernetes."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import uuid


def launch() -> None:
    """Submit a Kubernetes GPU pod running the evaluation script."""
    pod_name = f"tb-eval-{uuid.uuid4().hex[:8]}"
    namespace = os.environ.get("TB_K8S_NAMESPACE", "default")
    home_dir = os.environ.get("HOME", str(Path.home()))
    workspace = os.environ.get("TB_WORKSPACE", str(Path.cwd()))
    hf_home = os.environ.get("HF_HOME", str(Path(home_dir) / ".cache/huggingface"))
    py_bin = f"{workspace}/.venv/bin/python"
    full_cmd = [py_bin, "scripts/eval_dinov2_large_test.py"]

    manifest = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": pod_name, "namespace": namespace},
        "spec": {
            "restartPolicy": "Never",
            "volumes": [
                {"name": "home-dir", "hostPath": {"path": home_dir}},
                {"name": "dshm", "emptyDir": {"medium": "Memory"}},
            ],
            "containers": [
                {
                    "name": "evaluator",
                    "image": "nvidia/cuda:12.4.1-base-ubuntu22.04",
                    "workingDir": workspace,
                    "command": full_cmd,
                    "env": [
                        {"name": "PYTHONUNBUFFERED", "value": "1"},
                        {"name": "HOME", "value": home_dir},
                        {"name": "MPLCONFIGDIR", "value": "/tmp/matplotlib"},
                        {"name": "HF_HOME", "value": hf_home},
                    ],
                    "volumeMounts": [
                        {"name": "home-dir", "mountPath": home_dir},
                        {"name": "dshm", "mountPath": "/dev/shm"},
                    ],
                    "resources": {
                        "limits": {
                            "nvidia.com/mig-1g.18gb": "1",
                            "cpu": "4",
                            "memory": "16Gi",
                        },
                        "requests": {
                            "nvidia.com/mig-1g.18gb": "1",
                            "cpu": "4",
                            "memory": "16Gi",
                        },
                    },
                }
            ],
        },
    }

    manifest_json = json.dumps(manifest)
    print(f"Submitting GPU eval pod: {pod_name}...")
    sub = subprocess.run(
        ["kubectl", "apply", "-f", "-"],
        input=manifest_json,
        text=True,
        capture_output=True,
    )
    if sub.returncode != 0:
        raise RuntimeError(f"Failed to submit GPU pod: {sub.stderr}")

    try:
        ready_cmd = (
            f"kubectl wait --for=condition=Ready pod/{pod_name} "
            f"-n {namespace} --timeout=120s"
        )
        subprocess.run(["bash", "-c", ready_cmd], check=False)

        stream_cmd = f"kubectl logs -f {pod_name} -n {namespace}"
        subprocess.run(["bash", "-c", stream_cmd], check=False)

        wait_done_cmd = (
            f"kubectl wait --for=jsonpath='{{.status.phase}}'=Succeeded "
            f"pod/{pod_name} -n {namespace} --timeout=3600s"
        )
        res = subprocess.run(
            ["bash", "-c", wait_done_cmd], capture_output=True, text=True
        )
        if (
            "condition met" not in res.stdout
            and "condition met" not in res.stderr
        ):
            print(f"Warning: Pod phase wait returned: {res.stdout} {res.stderr}")
    finally:
        print(f"Cleaning up pod {pod_name}...")
        subprocess.run(
            [
                "kubectl",
                "delete",
                "pod",
                pod_name,
                "-n",
                namespace,
                "--wait=false",
            ],
            check=False,
        )


if __name__ == "__main__":
    launch()
