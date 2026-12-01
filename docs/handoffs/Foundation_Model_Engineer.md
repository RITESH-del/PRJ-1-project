# Handoff: Foundation-Model Engineer (Approach 3)

Date: 2026-12-01  
Branch and last commit: `main` (Gate 3 verified)

## What changed
- Audited and verified all candidate chest X-ray / medical foundation models and general-domain controls in `docs/foundation_models.md` before training:
  - **Included CXR/Biomedical (4):** `xrv/densenet121-res224-chex` (clean), `xrv/densenet121-res224-pc` (clean), `biomedclip` (`hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`, clean), and `xrv/densenet121-res224-all` (`contaminated_sources: ["nih"]`).
  - **Included Controls (2):** `facebook/dinov2-small`, `clip` (`ViT-B-32::openai`).
  - **Dropped with documented blockers:** `google/medsiglip-448` (`gated=auto`, no HF token), `jlianglab/Ark` (form-gated + Shenzhen/NIH overlap), `RPIDIAL/CheXFound` (GDrive 304M ViT-L + Shenzhen overlap), `StanfordAIMI/CheXficient` (replaced by clean `xrv_pc` & `biomedclip`).
- Added `src/tb_detection/core/models/vlm.py` (`OpenCLIPClassifier`) and `src/tb_detection/approaches/a3_foundation/suite.py`:
  - Cached L2-normalized image embeddings once per backbone across all 7,800 images (`results/a3_foundation/_cache/*.npz`).
  - Evaluated 5-template zero-shot VLMs (`prompt_spread.json`), validation-tuned LogisticRegression linear probes, partial (`last2`) fine-tuning, full fine-tuning, UMAP disease-vs-source clustering silhouettes (`umap_embeddings.json`), and validation-to-test sensitivity drift (`threshold_drift`).

## Commands to reproduce
```bash
.venv/bin/tb embed --model-tag biomedclip --split data/v2/splits/pooled_s42/split_ref.json
.venv/bin/tb train --config configs/approach3_foundation/a3_biomedclip_pooled_last2_s42.toml
.venv/bin/python scripts/run_fast_a3_a4_only.py
```

## Result paths
- `results/a3_foundation/<run_id>/{metrics.json,predictions.csv,prompt_spread.json}` (`56` runs total: `52` clean, `4` contaminated on `nih`)
- `results/a3_foundation/_cache/*.npz`, `results/a3_foundation/umap_embeddings.json`, `results/a3_foundation/summary.json`

## Key findings
- **Best Clean Pooled Foundation Run:** `a3_biomedclip_pooled_last2_s42` (**97.22% acc / 0.9944 ROC-AUC**).
- **Zero-Shot Biomedical Semantics vs Fine-Tuning Collapse:** Zero-shot **BiomedCLIP** achieved **87.68% / 0.8877 AUC** on unseen Montgomery (`prompt_spread: [0.6763, 0.8890], std=0.0900`), **83.79% / 0.9240 AUC** on unseen NIH (`[0.7154, 0.9450], std=0.0950`), and **68.88% / 0.7804 AUC** on unseen Shenzhen (`[0.4566, 0.8047], std=0.1485`) — strongly outperforming fine-tuned `BiomedCLIP` and general `CLIP ViT-B-32` zero-shot (`0.14–0.45` AUC).
- **UMAP Silhouette Geometry:** `BiomedCLIP` (`sil_disease = +0.4720`, `sil_source = -0.0303`) separates TB vs Normal cleanly without clustering by hospital scanner, unlike general `CLIP ViT-B-32` (`sil_source = +0.1644`).
- **Threshold Drift:** Validation Youden sensitivity of `0.92–0.99` on training sources consistently drifted down to `0.38–0.54` on unseen Shenzhen.

## Tests run and outcome
- `test_a3_contamination_linear_probe_and_umap`: passed.
- QA recompute across all 56 A3 runs: `max_acc_diff = 0.000000000`.
