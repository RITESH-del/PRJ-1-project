"""Launch 3-Fold LOHO Training & Evaluation on Kubernetes H200 GPU."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid


def launch(
    fold: str,
    model_name: str,
    epochs: int,
    batch_size: int,
    eval_only: bool = False,
) -> None:
    """Submit Kubernetes GPU pod to execute LOHO training and evaluation."""
    pod_name = f"tb-loho-{uuid.uuid4().hex[:8]}"
    namespace = "dgx-s-bmu-soet-240609-restricted"
    workspace = "/home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model"
    py_bin = f"{workspace}/.venv/bin/python"

    full_cmd = [
        py_bin,
        "scripts/train_and_eval_loho_folds.py",
        "--fold",
        fold,
        "--model-name",
        model_name,
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--lr",
        "5e-4",
        "--backbone-lr",
        "3e-5",
        "--train-top-k",
        "4",
    ]
    if eval_only:
        full_cmd.append("--eval-only")

    manifest = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": pod_name, "namespace": namespace},
        "spec": {
            "restartPolicy": "Never",
            "volumes": [
                {
                    "name": "home-dir",
                    "hostPath": {"path": "/home/dgx-s-bmu-soet-240609"},
                },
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
                        {
                            "name": "HOME",
                            "value": "/home/dgx-s-bmu-soet-240609",
                        },
                        {
                            "name": "MPLCONFIGDIR",
                            "value": "/tmp/matplotlib",
                        },
                        {
                            "name": "HF_HOME",
                            "value": (
                                "/home/dgx-s-bmu-soet-240609/.cache/"
                                "huggingface"
                            ),
                        },
                        {"name": "OMP_NUM_THREADS", "value": "4"},
                        {"name": "OPENBLAS_NUM_THREADS", "value": "4"},
                        {"name": "MKL_NUM_THREADS", "value": "4"},
                        {"name": "NUMEXPR_NUM_THREADS", "value": "4"},
                    ],
                    "volumeMounts": [
                        {
                            "name": "home-dir",
                            "mountPath": "/home/dgx-s-bmu-soet-240609",
                        },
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
    print(f"Submitting GPU LOHO pod: {pod_name} (Fold: {fold})...")
    sub = subprocess.run(
        ["kubectl", "apply", "-f", "-"],
        input=manifest_json,
        text=True,
        capture_output=True,
    )
    if sub.returncode != 0:
        print(f"Error submitting pod: {sub.stderr}", file=sys.stderr)
        sys.exit(sub.returncode)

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
            ["bash", "-c", wait_done_cmd],
            capture_output=True,
            text=True,
        )
        if "condition met" not in res.stdout and (
            "condition met" not in res.stderr
        ):
            print(f"Pod wait note: {res.stdout} {res.stderr}")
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch GPU LOHO training.")
    parser.add_argument(
        "--fold",
        type=str,
        default="fold_2",
        choices=["fold_1", "fold_2", "fold_3", "all"],
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="facebook/dinov2-base",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and run evaluation on existing checkpoint.",
    )
    args = parser.parse_args()

    folds = (
        ["fold_2", "fold_1", "fold_3"] if args.fold == "all" else [args.fold]
    )
    for f in folds:
        print(f"\n=================== Launching {f} ===================")
        launch(
            fold=f,
            model_name=args.model_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            eval_only=args.eval_only,
        )


if __name__ == "__main__":
    main()
