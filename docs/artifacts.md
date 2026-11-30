# Model Checkpoints, Datasets, and Binary Artifacts Catalog

**Last Audited:** 2026-12-01  
**Branch:** `audit/phase0`  
**Storage Location:** Local GPU server workspace (`/home/dgx-s-bmu-soet-240609/projects/TB_Detection_Model/`)  
**Git Status:** Excluded from version control via `.gitignore` (`/models/`, `/data/`, `reports/**/*.npz`).

---

## 1. Model Checkpoints (`models/`, 11 GB total)

All 19 model runs and 56 checkpoint/config files on disk are cataloged below with exact byte sizes, timestamps, embedded checkpoint metadata (`torch.load`), and associated evaluation reports.

### 1.1 Pre-Nov 1 Cross-Hospital Baseline Runs (2026-10-15)
Trained on `data/processed` (`train`: NIH 7,000 + Montgomery 138 = 7,138; `val`: Shenzhen 331; `test`: Shenzhen 331).

| Run Directory | File | Size (Bytes) | Size (MB) | Modified | Architecture (`config.json` / `.pt`) | Embedded Checkpoint Metadata | Headline Report Path |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `models/dinov2/` | `best_model.pt` | 116,767,652 | 111.36 | 2026-10-15 18:27 | `facebook/dinov2-small` (518px cfg) | `epoch=1`, `val_loss=0.6495`, `val_acc=0.6284` | `reports/metrics_test.json` |
| `models/dinov2/` | `final_model.pt` | 116,768,061 | 111.36 | 2026-10-15 18:28 | `facebook/dinov2-small` | `epoch=3`, `val_loss=0.6603`, `val_acc=0.6495` | `reports/dinov2_evaluation_report_test.md` |
| `models/dinov2/` | `model.safetensors` | 88,257,824 | 84.17 | 2026-10-15 18:28 | `Dinov2ForImageClassification` | HF safetensors export | — |
| `models/densenet121/` | `best_model.pt` | 84,401,247 | 80.49 | 2026-10-15 18:42 | `densenet121` | `epoch=3`, `val_loss=0.7953`, `val_acc=0.6465` | `reports/densenet121/metrics_test.json` |
| `models/densenet121/` | `final_model.pt` | 84,403,072 | 80.49 | 2026-10-15 18:42 | `densenet121` | `epoch=3`, `val_loss=0.7953`, `val_acc=0.6465` | — |
| `models/densenet121/` | `model.pt` | 28,399,127 | 27.08 | 2026-10-15 18:42 | `densenet121` | Raw state_dict export | — |
| `models/dinov2_frozen/` | `best_model.pt` | 88,333,304 | 84.24 | 2026-10-15 19:09 | `facebook/dinov2-small` (frozen) | `epoch=1`, `val_loss=0.6514`, `val_acc=0.6556` | `reports/dinov2_frozen/metrics_test.json` |
| `models/dinov2_frozen/` | `final_model.pt` | 88,333,541 | 84.24 | 2026-10-15 19:09 | `facebook/dinov2-small` (frozen) | `epoch=3`, `val_loss=0.7082`, `val_acc=0.6193` | — |
| `models/dinov2_frozen/` | `model.safetensors` | 88,257,824 | 84.17 | 2026-10-15 19:09 | `Dinov2ForImageClassification` | HF safetensors export | — |
| `models/dinov2_top2/` | `best_model.pt` | 116,775,530 | 111.37 | 2026-10-15 19:10 | `facebook/dinov2-small` (top-2) | `epoch=2`, `val_loss=0.6294`, `val_acc=0.6647` | `reports/dinov2_top2/metrics_test.json` |
| `models/dinov2_top2/` | `final_model.pt` | 116,775,881 | 111.37 | 2026-10-15 19:11 | `facebook/dinov2-small` (top-2) | `epoch=4`, `val_loss=0.7304`, `val_acc=0.6586` | — |
| `models/dinov2_top2/` | `model.safetensors` | 88,257,824 | 84.17 | 2026-10-15 19:11 | `Dinov2ForImageClassification` | HF safetensors export | — |
| `models/dinov2_top4/` | `best_model.pt` | 145,209,750 | 138.48 | 2026-10-15 19:11 | `facebook/dinov2-small` (top-4) | `epoch=1`, `val_loss=0.7573`, `val_acc=0.6375` | `reports/dinov2_top4/metrics_test.json` |
| `models/dinov2_top4/` | `final_model.pt` | 145,210,209 | 138.48 | 2026-10-15 19:12 | `facebook/dinov2-small` (top-4) | `epoch=4`, `val_loss=0.8083`, `val_acc=0.6495` | — |
| `models/dinov2_top4/` | `model.safetensors` | 88,257,824 | 84.17 | 2026-10-15 19:12 | `Dinov2ForImageClassification` | HF safetensors export | — |
| **`models/dinov2_518/`** | `best_model.pt` | 116,775,530 | 111.37 | 2026-10-15 20:40 | `facebook/dinov2-small` (518px) | `epoch=4`, `val_loss=0.5683`, `val_acc=0.8036` | **`reports/dinov2_518/metrics_test.json` (76.74% / 0.8307)** |
| `models/dinov2_518/` | `final_model.pt` | 116,775,881 | 111.37 | 2026-10-15 20:40 | `facebook/dinov2-small` (518px) | `epoch=4`, `val_loss=0.5683`, `val_acc=0.8036` | — |
| `models/dinov2_518/` | `model.safetensors` | 88,257,824 | 84.17 | 2026-10-15 20:40 | `Dinov2ForImageClassification` | HF safetensors export | — |
| `models/densenet121_518/` | `best_model.pt` | 84,401,247 | 80.49 | 2026-10-15 20:53 | `densenet121` (518px) | `epoch=1`, `val_loss=0.5696`, `val_acc=0.7462` | `reports/densenet121_518/metrics_test.json` |
| `models/densenet121_518/` | `final_model.pt` | 84,403,072 | 80.49 | 2026-10-15 20:59 | `densenet121` (518px) | `epoch=4`, `val_loss=0.9265`, `val_acc=0.5378` | — |
| `models/densenet121_518/` | `model.pt` | 28,399,127 | 27.08 | 2026-10-15 20:59 | `densenet121` (518px) | Raw state_dict export | — |

### 1.2 Nov 21–24 Multi-Site Pooled Runs
Trained on `data/processed_multisite` (`train`: 5,460; `val`: 1,170; `test`: 1,170; pooled across NIH, Shenzhen, Montgomery; **contains 75 cross-split Belarus patient leaks**).

| Run Directory | File | Size (Bytes) | Size (MB) | Modified | Architecture | Embedded Checkpoint Metadata | Headline Report Path |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `models/dinov2_multisite/` | `best_model.pt` | 116,775,530 | 111.37 | 2026-11-21 20:47 | `facebook/dinov2-small` | `epoch=5`, `val_loss=0.2298`, `val_acc=0.9838` | `reports/dinov2_multisite/metrics_test.json` (97.61% / 0.9974) |
| `models/dinov2_multisite/` | `final_model.pt` | 116,775,881 | 111.37 | 2026-11-21 20:47 | `facebook/dinov2-small` | `epoch=5`, `val_loss=0.2298`, `val_acc=0.9838` | — |
| `models/dinov2_multisite/` | `model.safetensors` | 88,257,824 | 84.17 | 2026-11-21 20:47 | `Dinov2ForImageClassification` | HF safetensors export | — |
| `models/densenet121_multisite/` | `best_model.pt` | 84,401,247 | 80.49 | 2026-11-21 20:55 | `densenet121` | `epoch=4`, `val_loss=0.2733`, `val_acc=0.9598` | `reports/densenet121_multisite/metrics_test.json` (95.30% / 0.9967) |
| `models/densenet121_multisite/` | `final_model.pt` | 84,403,072 | 80.49 | 2026-11-21 20:56 | `densenet121` | `epoch=5`, `val_loss=0.2748`, `val_acc=0.9564` | — |
| `models/densenet121_multisite/` | `model.pt` | 28,399,127 | 27.08 | 2026-11-21 20:56 | `densenet121` | Raw state_dict export | — |
| **`models/convnext_multisite/`** | `best_model.pt` | 334,088,489 | 318.61 | 2026-11-21 21:41 | `timm` (`convnext_tiny`) | `epoch=4`, `val_loss=0.2356`, `val_acc=0.9795` | **`reports/convnext_multisite/metrics_test.json` (97.95% / 0.9966)** |
| `models/convnext_multisite/` | `final_model.pt` | 334,089,223 | 318.61 | 2026-11-21 21:43 | `timm` (`convnext_tiny`) | `epoch=6`, `val_loss=0.2618`, `val_acc=0.9547` | — |
| `models/convnext_multisite/` | `model.pt` | 111,347,547 | 106.19 | 2026-11-21 21:43 | `timm` (`convnext_tiny`) | Raw state_dict export | — |
| **`models/dinov2_multisite_top4/`** | `best_model.pt` | 145,209,750 | 138.48 | 2026-11-21 21:52 | `facebook/dinov2-small` (top-4) | `epoch=7`, `val_loss=0.2211`, `val_acc=0.9846` | **`reports/dinov2_multisite_top4/metrics_test.json` (98.46% / 0.9990)** |
| `models/dinov2_multisite_top4/` | `final_model.pt` | 145,210,209 | 138.48 | 2026-11-21 21:53 | `facebook/dinov2-small` (top-4) | `epoch=8`, `val_loss=0.2220`, `val_acc=0.9846` | — |
| `models/dinov2_multisite_top4/` | `model.safetensors` | 88,257,824 | 84.17 | 2026-11-21 21:53 | `Dinov2ForImageClassification` | HF safetensors export | — |
| `models/dinov2_base_multisite/` | `best_model.pt` | 573,383,574 | 546.82 | 2026-11-21 22:04 | `facebook/dinov2-base` | `epoch=4`, `val_loss=0.2217`, `val_acc=0.9872` | `reports/dinov2_base_multisite/metrics_val.json` |
| `models/dinov2_base_multisite/` | `final_model.pt` | 573,384,033 | 546.82 | 2026-11-21 22:07 | `facebook/dinov2-base` | `epoch=6`, `val_loss=0.2227`, `val_acc=0.9846` | — |
| `models/dinov2_base_multisite/` | `model.safetensors` | 346,359,928 | 330.31 | 2026-11-21 22:07 | `Dinov2ForImageClassification` | HF safetensors export | — |
| `models/dinov2_large_multisite/` | `best_model.pt` | 1,620,919,022 | 1,545.83 | 2026-11-22 17:25 | `facebook/dinov2-large` | `epoch=5`, `val_loss=0.2252`, `val_acc=0.9855` | `reports/dinov2_large_multisite/metrics_val.json` |
| `models/dinov2_large_multisite/` | `final_model.pt` | 1,620,919,697 | 1,545.83 | 2026-11-22 17:28 | `facebook/dinov2-large` | `epoch=6`, `val_loss=0.2254`, `val_acc=0.9863` | — |
| `models/dinov2_large_multisite/` | `model.safetensors` | 1,217,542,512 | 1,161.14 | 2026-11-22 17:28 | `Dinov2ForImageClassification` | HF safetensors export | — |

### 1.3 Nov 22–24 LOHO, Deconfounded, and Domain Adaptation Runs

| Run Directory | File | Size (Bytes) | Size (MB) | Modified | Architecture | Embedded Checkpoint Metadata | Headline Report Path |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `models/dinov2_loho_shenzhen/` | `best_model.pt` | 145,209,750 | 138.48 | 2026-11-22 22:49 | `facebook/dinov2-small` | `epoch=4`, `val_loss=0.2197`, `val_acc=0.9879` | `reports/loho_shenzhen_eval/metrics_test.json` (71.75% / 0.7893, N=662) |
| `models/dinov2_loho_shenzhen/` | `final_model.pt` | 145,210,209 | 138.48 | 2026-11-22 22:50 | `facebook/dinov2-small` | `epoch=5`, `val_loss=0.2271`, `val_acc=0.9832` | `reports/dinov2_loho_shenzhen/metrics_val.json` |
| `models/dinov2_loho_shenzhen/` | `model.safetensors` | 88,257,824 | 84.17 | 2026-11-22 22:50 | `Dinov2ForImageClassification` | HF safetensors export | — |
| `models/dinov2_deconfounded_loho/` | `best_model.pt` | 88,318,706 | 84.23 | 2026-11-23 15:04 | `facebook/dinov2-small` (224px, deconfounded) | State dict (225 tensors) | `reports/deconfounded_loho_shenzhen/deconfounded_metrics_shenzhen_test.json` (55.44% / 0.5743) |
| `models/dinov2_deconfounded_loho/` | `model.safetensors` | 88,257,824 | 84.17 | 2026-11-23 15:04 | `facebook/dinov2-small` | HF safetensors export | — |
| `models/dann_fda_loho/` | `best_model.pt` | 29,645,560 | 28.27 | 2026-11-23 23:46 | `DANNModel` (`densenet121` + GRL) | State dict (743 tensors) | `reports/dann_fda_loho/metrics_test.json` (50.30% / 0.5466) |
| `models/loho_folds/fold_1/` | `best_model.pt` | 346,420,594 | 330.37 | 2026-11-24 01:08 | `facebook/dinov2-base` (518px) | `epoch=4`, `val_auc=0.7022` (Target: NIH) | `reports/loho_folds/fold_1/metrics_test.json` (59.24% / 0.6837) |
| `models/loho_folds/fold_2/` | `best_model.pt` | 346,420,594 | 330.37 | 2026-11-24 00:26 | `facebook/dinov2-base` (518px) | `epoch=5`, `val_auc=0.9697` (Target: Shenzhen) | `reports/loho_folds/fold_2/metrics_test.json` (58.31% / 0.6082) |
| `models/loho_folds/fold_3/` | `best_model.pt` | 346,420,594 | 330.37 | 2026-11-24 01:02 | `facebook/dinov2-base` (518px) | `epoch=5`, `val_auc=0.9580` (Target: Montgomery) | `reports/loho_folds/fold_3/metrics_test.json` (61.59% / 0.6836) |

---

## 2. Cached Prediction Archives (`reports/**/*.npz`)

| Path | Size (Bytes) | Modified | Description |
| :--- | ---: | :--- | :--- |
| `reports/sota_ensemble/dinov2_large_test_preds.npz` | 14,550 | 2026-11-22 17:44 | Cached TTA probabilities for `dinov2_large_multisite` on `processed_multisite:test` ($N=1,170$) |
| `reports/sota_ensemble/predictions_test.npz` | 39,254 | 2026-11-22 18:31 | Cached TTA probabilities for 5 multisite models + `y_true` ($N=1,170$) |
| `reports/deconfounded_ensemble_shenzhen/predictions_shenzhen_deconfounded.npz` | 189,074 | 2026-11-23 15:16 | Cached deconfounded ensemble predictions on Shenzhen ($N=662$) |
| `reports/dann_fda_loho/predictions_test.npz` | 6,078 | 2026-11-23 23:46 | Cached DANN+FDA predictions on Shenzhen ($N=662$) |
| `reports/loho_folds/fold_2/predictions_test.npz` | 5,352 | 2026-11-24 00:34 | Cached DINOv2-Base LOHO Fold 2 predictions on Shenzhen ($N=662$) |
| `reports/loho_folds/fold_3/predictions_test.npz` | 1,911 | 2026-11-24 01:04 | Cached DINOv2-Base LOHO Fold 3 predictions on Montgomery ($N=138$) |
| `reports/loho_folds/fold_1/predictions_test.npz` | 47,627 | 2026-11-24 01:24 | Cached DINOv2-Base LOHO Fold 1 predictions on NIH ($N=7,000$) |

---

## 3. Dataset Directories (`data/`, 22 GB total)

| Directory | Disk Size | Image Count | Resolution | Split Composition | Modified |
| :--- | ---: | ---: | :--- | :--- | :--- |
| `data/raw/` | 20 GB | 8 ZIPs (7,800 unique) | Native | `nih.zip` (7,000), `shenzen.zip` / `shen_663.zip` / `partitioned_*` (662), `mont_139.zip` / `Montgomary*` / `partitioned*(montgomery)*` (138) | 2026-09-25 14:25 |
| `data/processed/` | 993 MB | 7,800 PNGs | 518x518 uint8 | Train: 7,138 (NIH 7,000 + Mont 138); Val: 331 (Shenzhen); Test: 331 (Shenzhen) | 2026-10-15 20:36 |
| `data/processed_multisite/` | 804 KB (hardlinks) | 7,800 PNGs | 518x518 uint8 | Pooled 70/15/15 (Train: 5,460, Val: 1,170, Test: 1,170); **75 leaked Belarus `P*` patients** | 2026-11-21 20:43 |
| `data/processed_nih_mont_to_shenzhen/` | 824 KB (hardlinks) | 7,800 PNGs | 518x518 uint8 | Train: 6,067, Val: 1,071 (NIH+Mont), Test: 662 (Shenzhen); **63 leaked Belarus `P*` patients** | 2026-11-22 22:45 |
| `data/processed_hospitals/` | 993 MB | 7,800 PNGs | 518x518 uint8 | Segregated `nih/` (7,000; **72 leaked Belarus `P*` patients**), `shenzhen/` (662), `montgomery/` (138) | 2026-11-23 16:13 |
| `data/segmented_nih_mont_to_shenzhen/` | 68 MB | 7,800 PNGs | 224x224 uint8 | Precomputed lung-segmented mirror of `processed_nih_mont_to_shenzhen/` | 2026-11-23 23:38 |
