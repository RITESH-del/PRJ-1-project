"""Launch DANN + FDA domain adaptation training on Kubernetes H200 GPU."""

import json
from pathlib import Path
import subprocess
import sys
import uuid


def launch():
    pod_name = f"tb-dann-{uuid.uuid4().hex[:8]}"
    namespace = "dgx-s-bmu-soet-240609-restricted"
    workspace = "/home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model"
    py_bin = f"{workspace}/.venv/bin/python"
    full_cmd = [
        py_bin,
        "scripts/train_dann_fda_loho.py",
        "--data-dir", "data/segmented_nih_mont_to_shenzhen",
        "--epochs", "5",
        "--batch-size", "32",
        "--lr", "1e-4",
        "--domain-weight", "0.5",
        "--fda-prob", "0.5",
        "--model-name", "densenet121",
    ]

    manifest = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": pod_name, "namespace": namespace},
        "spec": {
            "restartPolicy": "Never",
            "volumes": [
                {"name": "home-dir", "hostPath": {"path": "/home/dgx-s-bmu-soet-240609"}},
                {"name": "dshm", "emptyDir": {"medium": "Memory"}},
            ],
            "containers": [
                {
                    "name": "trainer",
                    "image": "nvidia/cuda:12.4.1-base-ubuntu22.04",
                    "workingDir": workspace,
                    "command": full_cmd,
                    "env": [
                        {"name": "PYTHONUNBUFFERED", "value": "1"},
                        {"name": "HOME", "value": "/home/dgx-s-bmu-soet-240609"},
                        {"name": "MPLCONFIGDIR", "value": "/tmp/matplotlib"},
                        {"name": "HF_HOME", "value": "/home/dgx-s-bmu-soet-240609/.cache/huggingface"},
                        {"name": "OMP_NUM_THREADS", "value": "4"},
                        {"name": "OPENBLAS_NUM_THREADS", "value": "4"},
                        {"name": "MKL_NUM_THREADS", "value": "4"},
                        {"name": "NUMEXPR_NUM_THREADS", "value": "4"},
                    ],
                    "volumeMounts": [
                        {"name": "home-dir", "mountPath": "/home/dgx-s-bmu-soet-240609"},
                        {"name": "dshm", "mountPath": "/dev/shm"},
                    ],
                    "resources": {
                        "limits": {"nvidia.com/mig-1g.18gb": "1", "cpu": "4", "memory": "16Gi"},
                        "requests": {"nvidia.com/mig-1g.18gb": "1", "cpu": "4", "memory": "16Gi"},
                    },
                }
            ],
        },
    }

    manifest_json = json.dumps(manifest)
    print(f"Submitting GPU DANN+FDA pod: {pod_name}...")
    sub = subprocess.run(
        ["kubectl", "apply", "-f", "-"],
        input=manifest_json,
        text=True,
        capture_output=True,
    )
    if sub.returncode != 0:
        raise RuntimeError(f"Failed to submit GPU pod: {sub.stderr}")

    try:
        ready_cmd = f"kubectl wait --for=condition=Ready pod/{pod_name} -n {namespace} --timeout=120s"
        subprocess.run(["bash", "-c", ready_cmd], check=False)

        stream_cmd = f"kubectl logs -f {pod_name} -n {namespace}"
        subprocess.run(["bash", "-c", stream_cmd], check=False)

        wait_done_cmd = (
            f"kubectl wait --for=jsonpath='{{.status.phase}}'=Succeeded "
            f"pod/{pod_name} -n {namespace} --timeout=3600s"
        )
        res = subprocess.run(["bash", "-c", wait_done_cmd], capture_output=True, text=True)
        if "condition met" not in res.stdout and "condition met" not in res.stderr:
            print(f"Warning: Pod phase wait returned: {res.stdout} {res.stderr}")
    finally:
        print(f"Cleaning up pod {pod_name}...")
        subprocess.run(["kubectl", "delete", "pod", pod_name, "-n", namespace, "--wait=false"], check=False)


if __name__ == "__main__":
    launch()
