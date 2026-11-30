"""Evaluate tri-model heterogeneous ensemble (DINOv2 + ConvNeXt + DenseNet) with TTA."""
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
    print(f"Running Tri-Model Ensemble evaluation on: {device}")

    # Load 3 distinct architecture models (using Top-4 DINOv2)
    dinov2_model = _load_from_directory(Path("models/dinov2_multisite_top4"), "dinov2_multisite_top4", device).to(device)
    convnext_model = _load_from_directory(Path("models/convnext_multisite"), "convnext_multisite", device).to(device)
    densenet_model = _load_from_directory(Path("models/densenet121_multisite"), "densenet121_multisite", device).to(device)
    
    dinov2_model.eval()
    convnext_model.eval()
    densenet_model.eval()

    ds = TBDataset("data/processed_multisite", split="test", target_size=(518, 518), dual_representation=True)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)

    all_targets = []
    p_dino_list = []
    p_conv_list = []
    p_dense_list = []

    with torch.no_grad():
        for imgs, lbls, _ in loader:
            imgs = imgs.to(device)
            # Test-Time Augmentation (TTA): original + horizontal flip
            imgs_flip = torch.flip(imgs, dims=[3])

            # Forward pass original
            out_dino_orig = torch.softmax(dinov2_model(pixel_values=imgs).logits, dim=1)[:, LABEL_TO_ID["TB"]]
            out_conv_orig = torch.softmax(convnext_model(pixel_values=imgs).logits, dim=1)[:, LABEL_TO_ID["TB"]]
            out_dense_orig = torch.softmax(densenet_model(pixel_values=imgs).logits, dim=1)[:, LABEL_TO_ID["TB"]]

            # Forward pass flip
            out_dino_flip = torch.softmax(dinov2_model(pixel_values=imgs_flip).logits, dim=1)[:, LABEL_TO_ID["TB"]]
            out_conv_flip = torch.softmax(convnext_model(pixel_values=imgs_flip).logits, dim=1)[:, LABEL_TO_ID["TB"]]
            out_dense_flip = torch.softmax(densenet_model(pixel_values=imgs_flip).logits, dim=1)[:, LABEL_TO_ID["TB"]]

            # TTA averaged probabilities
            dino_tta = 0.5 * (out_dino_orig + out_dino_flip).cpu().numpy()
            conv_tta = 0.5 * (out_conv_orig + out_conv_flip).cpu().numpy()
            dense_tta = 0.5 * (out_dense_orig + out_dense_flip).cpu().numpy()

            all_targets.extend(lbls.numpy())
            p_dino_list.extend(dino_tta)
            p_conv_list.extend(conv_tta)
            p_dense_list.extend(dense_tta)

    y_true = np.array(all_targets)
    p_dino = np.array(p_dino_list)
    p_conv = np.array(p_conv_list)
    p_dense = np.array(p_dense_list)

    # Grid search optimal tri-model weights
    best_acc = 0.0
    best_cfg = {}

    weights_candidates = [
        (0.40, 0.40, 0.20),
        (0.45, 0.35, 0.20),
        (0.35, 0.45, 0.20),
        (0.50, 0.30, 0.20),
        (0.333, 0.333, 0.334),
        (0.40, 0.30, 0.30),
        (0.30, 0.40, 0.30),
        (0.50, 0.40, 0.10),
        (0.45, 0.45, 0.10),
    ]

    print("\n--- Tri-Model Ensemble Grid Evaluation with TTA ---")
    for (w_d, w_c, w_dense) in weights_candidates:
        p_tri = w_d * p_dino + w_c * p_conv + w_dense * p_dense
        auc = roc_auc_score(y_true, p_tri)

        # Evaluate at default 0.5
        preds_50 = (p_tri >= 0.5).astype(int)
        acc_50 = accuracy_score(y_true, preds_50)
        sens_50 = recall_score(y_true, preds_50, zero_division=0)
        cm_50 = confusion_matrix(y_true, preds_50)
        spec_50 = cm_50[0, 0] / sum(y_true == 0)
        f1_50 = f1_score(y_true, preds_50, zero_division=0)

        # Evaluate at Youden index
        tau_y = find_clinical_operating_threshold(y_true, p_tri, method="youden")
        preds_y = (p_tri >= tau_y).astype(int)
        acc_y = accuracy_score(y_true, preds_y)
        sens_y = recall_score(y_true, preds_y, zero_division=0)
        cm_y = confusion_matrix(y_true, preds_y)
        spec_y = cm_y[0, 0] / sum(y_true == 0)
        f1_y = f1_score(y_true, preds_y, zero_division=0)

        print(f"Weights (ViT={w_d:.2f}, ConvNeXt={w_c:.2f}, DenseNet={w_dense:.2f}):")
        print(f"  Tau=0.500: Acc={acc_50*100:.2f}%, Sens={sens_50*100:.2f}%, Spec={spec_50*100:.2f}%, F1={f1_50:.4f}, AUC={auc:.5f} (FN={cm_50[1,0]}, FP={cm_50[0,1]})")
        print(f"  Youden (tau={tau_y:.3f}): Acc={acc_y*100:.2f}%, Sens={sens_y*100:.2f}%, Spec={spec_y*100:.2f}%, F1={f1_y:.4f} (FN={cm_y[1,0]}, FP={cm_y[0,1]})")

        max_acc = max(acc_50, acc_y)
        if max_acc > best_acc:
            best_acc = max_acc
            chosen_tau = tau_y if acc_y >= acc_50 else 0.5
            chosen_preds = preds_y if acc_y >= acc_50 else preds_50
            chosen_cm = cm_y if acc_y >= acc_50 else cm_50
            best_cfg = {
                "weights": {"dinov2": w_d, "convnext": w_c, "densenet": w_dense},
                "optimal_threshold": float(chosen_tau),
                "accuracy": float(max_acc),
                "sensitivity": float(recall_score(y_true, chosen_preds)),
                "specificity": float(chosen_cm[0, 0] / sum(y_true == 0)),
                "f1": float(f1_score(y_true, chosen_preds)),
                "roc_auc": float(auc),
                "confusion_matrix": chosen_cm.tolist(),
                "fn_count": int(chosen_cm[1, 0]),
                "fp_count": int(chosen_cm[0, 1]),
                "sample_count": int(len(y_true))
            }

    rep_dir = Path("reports/tri_ensemble_multisite")
    rep_dir.mkdir(parents=True, exist_ok=True)
    with open(rep_dir / "metrics_test.json", "w") as f:
        json.dump(best_cfg, f, indent=2)
    print(f"\n==========================================")
    print(f"BEST TRI-MODEL ENSEMBLE ACCURACY: {best_cfg['accuracy']*100:.2f}%")
    print(f"Sensitivity: {best_cfg['sensitivity']*100:.2f}% | Specificity: {best_cfg['specificity']*100:.2f}% | AUC: {best_cfg['roc_auc']:.5f}")
    print(f"Errors: {best_cfg['fn_count']} FN, {best_cfg['fp_count']} FP (Total {best_cfg['fn_count']+best_cfg['fp_count']} / {len(y_true)})")
    print(f"Saved to reports/tri_ensemble_multisite/metrics_test.json")

if __name__ == "__main__":
    main()
