"""Sequential MIG-pod and queue runner for Approach 1-4 experiment suites."""

from __future__ import annotations

import json
import os
import subprocess
import uuid
from pathlib import Path
from typing import Sequence

from tb_detection.core.tracking.queue import JobQueue
from tb_detection.core.tracking.registry import build_results_index
from tb_detection.core.train.approach_runner import (
    ExperimentConfig,
    run_experiment,
)

K8S_MOD_PREFIX = (
    "source /etc/profile.d/modules.sh && "
    "module load kubernetes/BMU-Cluster/1.32.11-1.1 && "
)


def run_config_batch_local(
    config_paths: Sequence[Path],
    *,
    skip_completed: bool = True,
    max_runs: int | None = None,
) -> list[str]:
    """Run TOML experiment configs sequentially through JobQueue."""
    executed: list[str] = []
    queue = JobQueue(queue_dir=Path("results/.queue"))
    for cfg_path in config_paths:
        if max_runs is not None and len(executed) >= max_runs:
            break
        cfg = ExperimentConfig.from_toml(cfg_path)
        metrics_file = (
            cfg.results_root / cfg.approach / cfg.run_id / "metrics.json"
        )
        if skip_completed and metrics_file.is_file():
            continue
        job = queue.submit(["tb", "train", "--config", str(cfg_path)])
        try:
            run_experiment(cfg)
            build_results_index(cfg.results_root)
            executed.append(cfg.run_id)
        finally:
            queue.cancel(job.job_id)
    return executed


def build_mig_pod_manifest(
    pod_name: str,
    command: list[str],
    *,
    namespace: str = "dgx-s-bmu-soet-240609-restricted",
    workspace: Path | None = None,
    deadline_seconds: int = 5400,
) -> dict[str, object]:
    """Build single-MIG H200 Kubernetes pod manifest matching cluster quota."""
    home_dir = os.environ.get("HOME", str(Path.home()))
    ws = str(workspace or Path.cwd())
    hf_home = os.environ.get("HF_HOME", f"{home_dir}/.cache/huggingface")
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": pod_name, "namespace": namespace},
        "spec": {
            "restartPolicy": "Never",
            "activeDeadlineSeconds": deadline_seconds,
            "volumes": [
                {"name": "home-dir", "hostPath": {"path": home_dir}},
                {"name": "dshm", "emptyDir": {"medium": "Memory"}},
            ],
            "containers": [
                {
                    "name": "tb-worker",
                    "image": "nvidia/cuda:12.4.1-base-ubuntu22.04",
                    "workingDir": ws,
                    "command": command,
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


def launch_mig_pod(
    command: list[str],
    *,
    tag: str = "tb-batch",
    namespace: str = "dgx-s-bmu-soet-240609-restricted",
    deadline_seconds: int = 5400,
) -> None:
    """Launch a single MIG pod, stream logs, wait completion, and clean up."""
    pod_name = f"{tag}-{uuid.uuid4().hex[:6]}"
    manifest = build_mig_pod_manifest(
        pod_name,
        command,
        namespace=namespace,
        deadline_seconds=deadline_seconds,
    )
    sub = subprocess.run(
        ["bash", "-c", f"{K8S_MOD_PREFIX}kubectl apply -f -"],
        input=json.dumps(manifest),
        text=True,
        capture_output=True,
    )
    if sub.returncode != 0:
        raise RuntimeError(f"Pod apply failed: {sub.stderr}")
    try:
        subprocess.run(
            [
                "bash",
                "-c",
                (
                    f"{K8S_MOD_PREFIX}kubectl wait --for=condition=Ready "
                    f"pod/{pod_name} -n {namespace} --timeout=180s"
                ),
            ],
            check=False,
        )
        subprocess.run(
            [
                "bash",
                "-c",
                f"{K8S_MOD_PREFIX}kubectl logs -f {pod_name} -n {namespace}",
            ],
            check=False,
        )
        res = subprocess.run(
            [
                "bash",
                "-c",
                (
                    f"{K8S_MOD_PREFIX}kubectl wait "
                    f"--for=jsonpath='{{.status.phase}}'=Succeeded "
                    f"pod/{pod_name} -n {namespace} --timeout=60s"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"MIG pod {pod_name} did not reach Succeeded: "
                f"{res.stdout} {res.stderr}"
            )
    finally:
        subprocess.run(
            [
                "bash",
                "-c",
                (
                    f"{K8S_MOD_PREFIX}kubectl delete pod {pod_name} "
                    f"-n {namespace} --ignore-not-found --wait=false"
                ),
            ],
            check=False,
        )
