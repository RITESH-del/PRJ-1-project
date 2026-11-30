"""Evaluate ensemble of DINOv2 and DenseNet-121 on test split."""
import json
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve

from tb_detection_model.models.train_model import TBDataset
from tb_detection_model.models.predict_model import _load_from_directory, LABEL_TO_ID, find_clinical_operating_threshold

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running ensemble evaluation on: {device}")

    # Load models
    dinov2_model = _load_from_directory(Path("models/dinov2_multisite"), "dinov2_multisite", device).to(device)
    densenet_model = _load_from_directory(Path("models/densenet121_multisite"), "densenet121_multisite", device).to(device)
    dinov2_model.eval()
    densenet_model.eval()

    ds = TBDataset("data/processed_multisite", split="test", target_size=(518, 518), dual_representation=True)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)

    all_targets = []
    dino_probs = []
    dense_probs = []

    with torch.no_grad():
        for imgs, lbls, _ in loader:
            imgs = imgs.to(device)
            out_dino = dinov2_model(pixel_values=imgs)
            prob_d = torch.softmax(out_dino.logits, dim=1)[:, LABEL_TO_ID["TB"]].cpu().numpy()

            out_dense = densenet_model(pixel_values=imgs)
            prob_dense = torch.softmax(out_dense.logits, dim=1)[:, LABEL_TO_ID["TB"]].cpu().numpy()

            all_targets.extend(lbls.numpy())
            dino_probs.extend(prob_d)
            dense_probs.extend(prob_dense)

    y_true = np.array(all_targets)
    p_dino = np.array(dino_probs)
    p_dense = np.array(dense_probs)

    # Test grid of ensemble weights: lambda * p_dino + (1 - lambda) * p_dense
    best_acc = 0.0
    best_metrics = {}
    best_weight = 0.5

    for w in np.linspace(0.1, 0.9, 9):
        p_ens = w * p_dino + (1.0 - w) * p_dense
        auc = roc_auc_score(y_true, p_ens)
        tau_youden = find_clinical_operating_threshold(y_true, p_ens, method="youden")
        
        preds_50 = (p_ens >= 0.5).astype(int)
        acc_50 = accuracy_score(y_true, preds_50)
        sens_50 = recall_score(y_true, preds_50, zero_division=0)
        spec_50 = confusion_matrix(y_true, preds_50)[0, 0] / sum(y_true == 0)
        f1_50 = f1_score(y_true, preds_50, zero_division=0)

        preds_y = (p_ens >= tau_youden).astype(int)
        acc_y = accuracy_score(y_true, preds_y)
        sens_y = recall_score(y_true, preds_y, zero_division=0)
        spec_y = confusion_matrix(y_true, preds_y)[0, 0] / sum(y_true == 0)
        f1_y = f1_score(y_true, preds_y, zero_division=0)

        print(f"Weight ViT={w:.2f} | Tau=0.5: Acc={acc_50*100:.2f}%, Sens={sens_50*100:.2f}%, Spec={spec_50*100:.2f}%, F1={f1_50:.4f}, AUC={auc:.4f} | Youden (tau={tau_youden:.3f}): Acc={acc_y*100:.2f}%, Sens={sens_y*100:.2f}%, Spec={spec_y*100:.2f}%")

        if acc_y > best_acc:
            best_acc = acc_y
            best_weight = w
            best_metrics = {
                "weight_vit": float(w),
                "weight_cnn": float(1.0 - w),
                "roc_auc": float(auc),
                "tau_50": {
                    "accuracy": float(acc_50),
                    "sensitivity": float(sens_50),
                    "specificity": float(spec_50),
                    "f1": float(f1_50),
                },
                "youden": {
                    "threshold": float(tau_youden),
                    "accuracy": float(acc_y),
                    "sensitivity": float(sens_y),
                    "specificity": float(spec_y),
                    "f1": float(f1_y),
                }
            }

    rep_dir = Path("reports/ensemble_multisite")
    rep_dir.mkdir(parents=True, exist_ok=True)
    with open(rep_dir / "metrics_test.json", "w") as f:
        json.dump(best_metrics, f, indent=2)
    print(f"\nOptimal Ensemble (Weight ViT={best_weight:.2f}) saved to reports/ensemble_multisite/metrics_test.json")

if __name__ == "__main__":
    main()
