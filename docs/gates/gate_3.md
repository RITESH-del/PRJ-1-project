# Gate 3: Approach 3 Chest X-Ray Foundation Models

Date and verifier: 2026-12-01 — QA Verifier  

| Criterion | Result | Evidence (command, output, path) |
| :--- | :---: | :--- |
| >= 3 verified CXR/medical foundation models evaluated across protocol steps | **PASS** | 4 CXR/medical encoders (`xrv_chex`, `xrv_pc`, `biomedclip`, `xrv_all`) + 2 controls (`dinov2s`, `clip_vitb32`) across zero-shot, linear probe, partial `last2`, and full fine-tuning (**56 runs total**, `results/a3_foundation/summary.json`) |
| Contamination flags & access blockers documented | **PASS** | `docs/foundation_models.md` documents `medsiglip-448`/`Ark+`/`CheXFound` access issues; all `xrv_all` runs carry `contaminated_sources: ["nih"]` and `n_runs_clean = 52` excludes `xrv_all` on NIH |
| Zero-shot prompt spread, UMAP, & threshold drift artifacts | **PASS** | `prompt_spread.json`, `umap_embeddings.json`, and `threshold_drift` recorded across all runs |
| Best foundation vs Approach 1/2 comparison on identical splits | **PASS** | Identical `pooled_s42` / `loso_*_s42` split hashes verified against A1 (`98.30%` vs `BiomedCLIP last2 97.22%`) and A2 |
| Recompute check (`predictions.csv` -> `metrics.json`) | **PASS** | `evaluate_run(..., recompute=True)` across all 56 A3 runs yielded `max_acc_diff = 0.000000000` |

**Decision:** **PASS** — Gate 3 signed.
