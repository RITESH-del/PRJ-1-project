"""Multi-model ensemble evaluation with de-confounded inputs and TTA.

Evaluates single models or blended multi-model ensembles on the held-out
Shenzhen chest X-ray cohort (662 images) using strict lung-field isolation,
per-image Z-score normalization, multi-scale Test-Time Augmentation (TTA),
and optimal decision threshold search.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any
import uuid

import cv2
import numpy as np
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from tb_detection_model.data.make_dataset import (
    compute_high_pass_residual,
    generate_lung_mask,
)
from tb_detection_model.models.predict_model import (
    LABEL_TO_ID,
    _load_from_directory,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
LOGGER = logging.getLogger("eval_deconfounded_ensemble")


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate de-confounded multi-model ensemble on Shenzhen."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        type=str,
        default=["models/dinov2_deconfounded_loho"],
        help="One or more model checkpoint paths or directory names.",
    )
    parser.add_argument(
        "--weights",
        nargs="*",
        type=float,
        default=None,
        help="Optional blend weights for each model.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/processed_nih_mont_to_shenzhen",
        help="Root directory containing dataset splits.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Split name containing Shenzhen images (default: 'test').",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Inference batch size.",
    )
    parser.add_argument(
        "--scales",
        nargs="+",
        type=int,
        default=[224],
        help="Multi-scale TTA resolutions (e.g. 224 or 224 252).",
    )
    parser.add_argument(
        "--no-flip",
        action="store_true",
        help="Disable horizontal flip during Test-Time Augmentation.",
    )
    parser.add_argument(
        "--blend-method",
        type=str,
        choices=["mean", "rank", "geom"],
        default="mean",
        help="Ensemble blending strategy: 'mean', 'rank', or 'geom'.",
    )
    parser.add_argument(
        "--report-dir",
        type=str,
        default="reports/deconfounded_ensemble_shenzhen",
        help="Destination directory for metrics and markdown report.",
    )
    parser.add_argument(
        "--save-npz",
        type=str,
        default="predictions_shenzhen_deconfounded.npz",
        help="Filename for cached/saved predictions NPZ inside report-dir.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device ('cuda' or 'cpu'). Auto-detected by default.",
    )
    parser.add_argument(
        "--k8s-gpu",
        action="store_true",
        help="Submit and run evaluation job as a Kubernetes GPU Pod.",
    )
    return parser.parse_args()


def _normalize_lung_channel(
    channel: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Normalize pixel intensities inside lung parenchyma to zero mean."""
    lung_pixels = channel[mask > 0]
    if len(lung_pixels) > 20:
        mean_val = float(np.mean(lung_pixels))
        std_val = float(np.std(lung_pixels)) + 1e-6
    else:
        mean_val, std_val = 128.0, 64.0
    normalized = (channel.astype(np.float32) - mean_val) / std_val
    normalized[mask == 0] = 0.0
    return normalized


def deconfound_preprocess(
    image: np.ndarray, target_size: tuple[int, int] = (224, 224)
) -> torch.Tensor:
    """Extract strict 3-channel de-confounded lung representation."""
    if image.shape[:2] != target_size:
        image = cv2.resize(
            image,
            (target_size[1], target_size[0]),
            interpolation=cv2.INTER_AREA,
        )

    h, w = image.shape[:2]
    raw_mask = generate_lung_mask(image)

    k_size = max(3, int(min(h, w) * 0.02))
    k_size = k_size if k_size % 2 == 1 else k_size + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    dilated_mask = cv2.dilate(raw_mask, kernel, iterations=1)

    ch0 = _normalize_lung_channel(image, dilated_mask)

    edge_map = compute_high_pass_residual(image)
    ch1 = _normalize_lung_channel(edge_map, dilated_mask)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_img = clahe.apply(image)
    ch2 = _normalize_lung_channel(clahe_img, dilated_mask)

    tensor_3ch = np.stack([ch0, ch1, ch2], axis=0)
    return torch.from_numpy(tensor_3ch).float()


class DeconfoundedTBDataset(Dataset):
    """Dataset providing de-confounded lung parenchyma representations."""

    def __init__(
        self,
        data_dir: Path | str,
        split: str = "test",
        target_size: tuple[int, int] = (224, 224),
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.target_size = target_size
        self.samples: list[tuple[Path, int]] = []

        split_dir = self.data_dir / split
        for label_name, label_id in sorted(LABEL_TO_ID.items()):
            label_dir = split_dir / label_name
            if not label_dir.is_dir():
                continue
            for ext in ("*.png", "*.jpg", "*.jpeg"):
                for img_path in sorted(label_dir.glob(ext)):
                    self.samples.append((img_path, label_id))

        LOGGER.info(
            "Loaded %d samples for split '%s' from %s",
            len(self.samples),
            split,
            split_dir,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        img_path, label = self.samples[idx]
        image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not read image: {img_path}")
        tensor = deconfound_preprocess(image, target_size=self.target_size)
        return tensor, label, str(img_path)


def load_model_for_evaluation(
    model_path: Path | str, device: torch.device
) -> nn.Module:
    """Load model checkpoint into evaluation mode."""
    p = Path(model_path)
    model_name = p.name
    LOGGER.info("Loading model from %s on %s...", p, device)
    model = _load_from_directory(p, model_name, device)
    model.to(device)
    model.eval()
    return model


def _adjust_scale_for_model(model: nn.Module, scale: int) -> int:
    """Ensure scale satisfies ViT patch divisibility (multiple of 14)."""
    if hasattr(model, "dinov2"):
        return max(14, int(round(scale / 14.0)) * 14)
    return scale


def predict_batch_tta(
    model: nn.Module,
    images: torch.Tensor,
    scale: int,
    use_flip: bool,
    device: torch.device,
) -> torch.Tensor:
    """Compute TTA probabilities for a batch at a given scale."""
    target_scale = _adjust_scale_for_model(model, scale)
    if images.shape[2:] != (target_scale, target_scale):
        scaled = nn.functional.interpolate(
            images,
            size=(target_scale, target_scale),
            mode="bilinear",
            align_corners=False,
        )
    else:
        scaled = images

    scaled = scaled.to(device)
    out_orig = model(pixel_values=scaled)
    logits_orig = out_orig.logits if hasattr(out_orig, "logits") else out_orig
    prob_orig = torch.softmax(logits_orig, dim=1)[:, LABEL_TO_ID["TB"]]

    if not use_flip:
        return prob_orig

    scaled_flip = torch.flip(scaled, dims=[3])
    out_flip = model(pixel_values=scaled_flip)
    logits_flip = out_flip.logits if hasattr(out_flip, "logits") else out_flip
    prob_flip = torch.softmax(logits_flip, dim=1)[:, LABEL_TO_ID["TB"]]

    return 0.5 * (prob_orig + prob_flip)


def evaluate_single_model(
    model: nn.Module,
    loader: DataLoader,
    scales: list[int],
    use_flip: bool,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Evaluate single model across scales with TTA."""
    all_probs: list[float] = []
    all_targets: list[int] = []
    all_paths: list[str] = []

    with torch.no_grad():
        for batch_images, batch_labels, batch_paths in loader:
            batch_scale_probs: list[torch.Tensor] = []
            for sc in scales:
                p_sc = predict_batch_tta(
                    model, batch_images, sc, use_flip, device
                )
                batch_scale_probs.append(p_sc)

            avg_prob = torch.stack(batch_scale_probs, dim=0).mean(dim=0)
            all_probs.extend(avg_prob.cpu().numpy().tolist())
            all_targets.extend(batch_labels.numpy().tolist())
            all_paths.extend(batch_paths)

    return np.array(all_probs), np.array(all_targets), all_paths


def blend_model_predictions(
    prob_dict: dict[str, np.ndarray],
    weights: list[float] | None = None,
    method: str = "mean",
) -> np.ndarray:
    """Blend prediction probabilities from multiple models."""
    names = list(prob_dict.keys())
    m = len(names)
    if weights is None or len(weights) != m:
        w = np.full(m, 1.0 / m)
    else:
        w_arr = np.array(weights, dtype=np.float64)
        w = w_arr / np.sum(w_arr)

    if method == "rank":
        blended = np.zeros_like(prob_dict[names[0]], dtype=np.float64)
        n_samples = len(blended)
        for idx, name in enumerate(names):
            ranks = rankdata(prob_dict[name]) / float(n_samples)
            blended += w[idx] * ranks
        return blended

    if method == "geom":
        logit_sum = np.zeros_like(prob_dict[names[0]], dtype=np.float64)
        for idx, name in enumerate(names):
            clipped = np.clip(prob_dict[name], 1e-6, 1.0 - 1e-6)
            logit_sum += w[idx] * logit(clipped)
        return expit(logit_sum)

    blended_mean = np.zeros_like(prob_dict[names[0]], dtype=np.float64)
    for idx, name in enumerate(names):
        blended_mean += w[idx] * prob_dict[name]
    return blended_mean


def compute_metrics_at_tau(
    y_true: np.ndarray, y_prob: np.ndarray, tau: float
) -> dict[str, Any]:
    """Calculate diagnostic performance metrics at decision threshold tau."""
    preds = (y_prob >= tau).astype(int)
    cm = confusion_matrix(y_true, preds).tolist()
    tn = cm[0][0] if len(cm) > 0 and len(cm[0]) > 0 else 0
    fp = cm[0][1] if len(cm) > 0 and len(cm[0]) > 1 else 0
    fn = cm[1][0] if len(cm) > 1 and len(cm[1]) > 0 else 0
    tp = cm[1][1] if len(cm) > 1 and len(cm[1]) > 1 else 0

    acc = float(accuracy_score(y_true, preds))
    sens = float(recall_score(y_true, preds, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    prec = float(precision_score(y_true, preds, zero_division=0))
    f1 = float(f1_score(y_true, preds, zero_division=0))

    return {
        "threshold": float(tau),
        "accuracy": acc,
        "sensitivity": sens,
        "specificity": spec,
        "precision": prec,
        "f1": f1,
        "confusion_matrix": cm,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "total_errors": fn + fp,
    }


def sweep_optimal_thresholds(
    y_true: np.ndarray, y_prob: np.ndarray
) -> dict[str, Any]:
    """Sweep thresholds to locate peak and clinical operating points."""
    thresholds = np.linspace(0.10, 0.90, 801)
    best_acc_point = compute_metrics_at_tau(y_true, y_prob, 0.50)
    best_f1_point = best_acc_point
    best_youden_point = best_acc_point
    max_youden_val = -1.0

    for tau in thresholds:
        pt = compute_metrics_at_tau(y_true, y_prob, float(tau))
        if pt["accuracy"] > best_acc_point["accuracy"]:
            best_acc_point = pt
        if pt["f1"] > best_f1_point["f1"]:
            best_f1_point = pt
        j_val = pt["sensitivity"] + pt["specificity"] - 1.0
        if j_val > max_youden_val:
            max_youden_val = j_val
            best_youden_point = pt

    triage_point = compute_metrics_at_tau(y_true, y_prob, 0.50)
    for tau in reversed(thresholds):
        pt = compute_metrics_at_tau(y_true, y_prob, float(tau))
        if pt["sensitivity"] >= 0.90:
            triage_point = pt
            break

    confirmatory_point = compute_metrics_at_tau(y_true, y_prob, 0.50)
    for tau in thresholds:
        pt = compute_metrics_at_tau(y_true, y_prob, float(tau))
        if pt["specificity"] >= 0.95:
            confirmatory_point = pt
            break

    return {
        "standard_0_50": compute_metrics_at_tau(y_true, y_prob, 0.50),
        "peak_accuracy": best_acc_point,
        "peak_f1": best_f1_point,
        "youden_index": best_youden_point,
        "who_tpp_triage": triage_point,
        "who_confirmatory": confirmatory_point,
    }


def extract_discordant_samples(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    paths: list[str],
    tau: float,
    top_k: int = 8,
) -> dict[str, list[dict[str, Any]]]:
    """Identify top false-negative and false-positive cases."""
    fn_list: list[dict[str, Any]] = []
    fp_list: list[dict[str, Any]] = []

    for idx, (lbl, prob, p) in enumerate(zip(y_true, y_prob, paths)):
        fn_cond = (lbl == 1) and (prob < tau)
        fp_cond = (lbl == 0) and (prob >= tau)
        fname = Path(p).name
        if fn_cond:
            fn_list.append(
                {
                    "file": fname,
                    "true": 1,
                    "prob": float(prob),
                    "margin": tau - prob,
                }
            )
        elif fp_cond:
            fp_list.append(
                {
                    "file": fname,
                    "true": 0,
                    "prob": float(prob),
                    "margin": prob - tau,
                }
            )

    fn_list.sort(key=lambda item: item["prob"], reverse=True)
    fp_list.sort(key=lambda item: item["prob"])
    return {
        "top_false_negatives": fn_list[:top_k],
        "top_false_positives": fp_list[:top_k],
    }


def format_markdown_report(
    ensemble_results: dict[str, Any],
    individual_metrics: dict[str, dict[str, Any]],
    discordant: dict[str, list[dict[str, Any]]],
    args: argparse.Namespace,
) -> str:
    """Format evaluation results into a GitHub-style markdown report."""
    auc = ensemble_results["roc_auc"]
    opt = ensemble_results["operating_points"]["peak_accuracy"]
    std = ensemble_results["operating_points"]["standard_0_50"]
    triage = ensemble_results["operating_points"]["who_tpp_triage"]
    youden = ensemble_results["operating_points"]["youden_index"]

    n_count = ensemble_results["normal_count"]
    tb_count = ensemble_results["tb_count"]
    total_count = ensemble_results["sample_count"]

    lines = [
        "# De-Confounded Multi-Model Ensemble Evaluation Report",
        "",
        "## Executive Summary",
        "",
        "- **Evaluation Cohort**: Shenzhen No. 3 People's Hospital (Held-Out)",
        f"- **Cohort Size**: {total_count} chest radiographs "
        f"({n_count} Normal, {tb_count} TB)",
        "- **Preprocessing Strategy**: Strict lung-field isolation, "
        "per-image lung Z-score normalization, high-pass edge, and CLAHE",
        f"- **Ensemble Architecture**: {len(individual_metrics)} models via "
        f"{args.blend_method.upper()} weighting",
        f"- **Multi-Scale TTA**: Scales {args.scales} with horizontal flip",
        f"- **Ensemble ROC-AUC**: **{auc:.4f}** ({auc * 100:.2f}%)",
        "",
        "## Diagnostic Operating Points",
        "",
        "| Operating Point | Threshold | Accuracy | Sensitivity | "
        "Specificity | Precision | F1-Score | Errors (FN / FP) |",
        "|---|---|---|---|---|---|---|---|",
        f"| **Standard Cutoff** | {std['threshold']:.3f} | "
        f"{std['accuracy']*100:.2f}% | {std['sensitivity']*100:.2f}% | "
        f"{std['specificity']*100:.2f}% | {std['precision']*100:.2f}% | "
        f"{std['f1']:.4f} | {std['total_errors']} "
        f"({std['fn']} FN / {std['fp']} FP) |",
        f"| **Peak Accuracy** | {opt['threshold']:.3f} | "
        f"{opt['accuracy']*100:.2f}% | {opt['sensitivity']*100:.2f}% | "
        f"{opt['specificity']*100:.2f}% | {opt['precision']*100:.2f}% | "
        f"{opt['f1']:.4f} | {opt['total_errors']} "
        f"({opt['fn']} FN / {opt['fp']} FP) |",
        f"| **Youden Index (J)** | {youden['threshold']:.3f} | "
        f"{youden['accuracy']*100:.2f}% | "
        f"{youden['sensitivity']*100:.2f}% | "
        f"{youden['specificity']*100:.2f}% | "
        f"{youden['precision']*100:.2f}% | {youden['f1']:.4f} | "
        f"{youden['total_errors']} ({youden['fn']} FN / {youden['fp']} FP) |",
        f"| **WHO TPP Triage** | {triage['threshold']:.3f} | "
        f"{triage['accuracy']*100:.2f}% | "
        f"{triage['sensitivity']*100:.2f}% | "
        f"{triage['specificity']*100:.2f}% | "
        f"{triage['precision']*100:.2f}% | {triage['f1']:.4f} | "
        f"{triage['total_errors']} ({triage['fn']} FN / {triage['fp']} FP) |",
        "",
        "## Confusion Matrix (Peak Accuracy)",
        "",
        "```text",
        "             Pred Normal  Pred TB",
        f"True Normal:   {opt['tn']:5d}      {opt['fp']:5d}",
        f"True TB:       {opt['fn']:5d}      {opt['tp']:5d}",
        "```",
        "",
        "## Individual Model Standalone Performance",
        "",
        "| Model Name | Standalone AUC | Acc @ 0.50 | Peak Acc | Peak Tau |",
        "|---|---|---|---|---|",
    ]

    for m_name, m_stats in individual_metrics.items():
        m_auc = m_stats["roc_auc"]
        m_std_acc = m_stats["standard_0_50"]["accuracy"] * 100.0
        m_peak_acc = m_stats["peak_accuracy"]["accuracy"] * 100.0
        m_tau = m_stats["peak_accuracy"]["threshold"]
        lines.append(
            f"| `{m_name}` | {m_auc:.4f} | {m_std_acc:.2f}% | "
            f"{m_peak_acc:.2f}% | {m_tau:.3f} |"
        )

    lines.extend([
        "",
        "## Discordant Boundary Analysis",
        "",
        "Top False Negatives (actual TB with lowest risk score):",
    ])
    for item in discordant["top_false_negatives"][:5]:
        lines.append(
            f"- `{item['file']}`: Prob = {item['prob']:.4f} "
            f"(Margin: {item['margin']:.4f})"
        )

    lines.extend([
        "",
        "Top False Positives (actual Normal with highest risk score):",
    ])
    for item in discordant["top_false_positives"][:5]:
        lines.append(
            f"- `{item['file']}`: Prob = {item['prob']:.4f} "
            f"(Margin: {item['margin']:.4f})"
        )

    lines.extend([
        "",
        "## Clinical Notice",
        "",
        "> This model and evaluation pipeline are designed strictly for",
        "> investigational computer-aided detection (CAD) research.",
        "> They do not constitute automated clinical diagnosis or",
        "> replace expert radiological consultation.",
        "",
    ])
    return "\n".join(lines)


def launch_k8s_job(args: argparse.Namespace) -> None:
    """Submit evaluation job to Kubernetes GPU cluster."""
    import subprocess

    pod_name = f"tb-eval-ensemble-{uuid.uuid4().hex[:8]}"
    namespace = "dgx-s-bmu-soet-240609-restricted"
    workspace = "/home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model"
    py_bin = f"{workspace}/.venv/bin/python"
    hf_cache = "/home/dgx-s-bmu-soet-240609/.cache/huggingface"

    cli_cmd = [
        py_bin,
        "scripts/evaluate_deconfounded_ensemble.py",
        "--models",
        *args.models,
        "--data-dir",
        args.data_dir,
        "--split",
        args.split,
        "--batch-size",
        str(args.batch_size),
        "--scales",
        *[str(s) for s in args.scales],
        "--blend-method",
        args.blend_method,
        "--report-dir",
        args.report_dir,
    ]
    if args.no_flip:
        cli_cmd.append("--no-flip")
    if args.weights:
        cli_cmd.extend(["--weights", *[str(w) for w in args.weights]])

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
                    "name": "evaluator",
                    "image": "nvidia/cuda:12.4.1-base-ubuntu22.04",
                    "workingDir": workspace,
                    "command": cli_cmd,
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
                        {"name": "HF_HOME", "value": hf_cache},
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

    manifest_str = json.dumps(manifest)
    LOGGER.info("Submitting Kubernetes GPU evaluation pod: %s...", pod_name)
    sub = subprocess.run(
        ["kubectl", "apply", "-f", "-"],
        input=manifest_str,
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
    finally:
        LOGGER.info("Cleaning up pod %s...", pod_name)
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
    """Execute evaluation and reporting pipeline."""
    args = parse_arguments()

    if args.k8s_gpu:
        launch_k8s_job(args)
        return

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    LOGGER.info("Target execution device: %s", device)
    LOGGER.info("Loading Shenzhen test cohort from %s...", args.data_dir)

    ds = DeconfoundedTBDataset(
        data_dir=args.data_dir,
        split=args.split,
        target_size=(args.scales[0], args.scales[0]),
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4 if device.type == "cuda" else 2,
        pin_memory=(device.type == "cuda"),
    )

    y_true: np.ndarray | None = None
    all_paths: list[str] = []
    model_probs: dict[str, np.ndarray] = {}
    individual_metrics: dict[str, dict[str, Any]] = {}

    for m_path_str in args.models:
        m_path = Path(m_path_str)
        m_name = m_path.name
        model = load_model_for_evaluation(m_path, device)
        probs, targets, paths = evaluate_single_model(
            model=model,
            loader=loader,
            scales=args.scales,
            use_flip=not args.no_flip,
            device=device,
        )
        model_probs[m_name] = probs
        if y_true is None:
            y_true = targets
            all_paths = paths

        m_auc = float(roc_auc_score(y_true, probs))
        m_pts = sweep_optimal_thresholds(y_true, probs)
        individual_metrics[m_name] = {
            "roc_auc": m_auc,
            **m_pts,
        }
        LOGGER.info(
            "Model %s: AUC = %.4f | Peak Acc = %.2f%% @ tau = %.3f",
            m_name,
            m_auc,
            m_pts["peak_accuracy"]["accuracy"] * 100.0,
            m_pts["peak_accuracy"]["threshold"],
        )

    if y_true is None:
        raise RuntimeError("No evaluation samples found.")

    blended_probs = blend_model_predictions(
        prob_dict=model_probs,
        weights=args.weights,
        method=args.blend_method,
    )
    ensemble_auc = float(roc_auc_score(y_true, blended_probs))
    ensemble_pts = sweep_optimal_thresholds(y_true, blended_probs)

    peak_tau = ensemble_pts["peak_accuracy"]["threshold"]
    discordant = extract_discordant_samples(
        y_true=y_true,
        y_prob=blended_probs,
        paths=all_paths,
        tau=peak_tau,
        top_k=10,
    )

    results_data = {
        "sample_count": len(y_true),
        "normal_count": int(np.sum(y_true == 0)),
        "tb_count": int(np.sum(y_true == 1)),
        "roc_auc": ensemble_auc,
        "blend_method": args.blend_method,
        "models_evaluated": list(model_probs.keys()),
        "blend_weights": args.weights,
        "scales": args.scales,
        "operating_points": ensemble_pts,
        "individual_models": individual_metrics,
        "discordant_analysis": discordant,
    }

    # Save JSON metrics
    json_path = report_dir / "deconfounded_ensemble_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_data, f, indent=2)
    LOGGER.info("Saved metrics JSON to %s", json_path)

    # Save NPZ predictions
    npz_path = report_dir / args.save_npz
    npz_dict = {
        "y_true": y_true,
        "y_prob_ensemble": blended_probs,
        "image_paths": np.array(all_paths),
    }
    for m_name, p_arr in model_probs.items():
        npz_dict[f"p_{m_name}"] = p_arr
    np.savez(npz_path, **npz_dict)
    LOGGER.info("Saved predictions NPZ to %s", npz_path)

    # Save Markdown report
    md_content = format_markdown_report(
        ensemble_results=results_data,
        individual_metrics=individual_metrics,
        discordant=discordant,
        args=args,
    )
    md_path = report_dir / "DECONFOUNDED_ENSEMBLE_REPORT.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content + "\n")
    LOGGER.info("Saved evaluation report to %s", md_path)

    print("\n" + md_content)


if __name__ == "__main__":
    main()
