# Frozen Results Contract & Schema Specification (Version 1)

**Status:** FROZEN at End of Phase 1 (`T1.2`)  
**Producer:** `tb_detection.core.eval.harness.evaluate_run()`  
**Indexer:** `tb_detection.core.tracking.registry.build_results_index()`  

Any modification to `metrics.json`, `predictions.csv`, `split_ref.json`, or `status.json` requires Orchestrator approval, bumping `schema_version`, and shipping a migration for existing runs under `results/`.

## 1. Run Directory Layout (`results/<approach>/<run_id>/`)
- `config.resolved.toml` — Fully resolved configuration for the run.
- `metrics.json` — Overall and mandatory `per_source` metrics with patient-clustered 95% bootstrap CIs, validation-selected thresholds, calibration before/after temperature scaling, flags, and provenance.
- `predictions.csv` — Columns in exact order: `image_id,source,patient_id,split,label,prob_raw,prob_calibrated,fold_or_seed`. Private/patient IDs are anonymized (`pt_<sha256[:12]>`) in public exports; metrics must be recomputable from `predictions.csv` within `1e-6`.
- `split_ref.json` — Scheme, seed, `split_hash`, `manifest_hash`, split counts/patients, and leakage validator output.
- `status.json` — Live run state (`queued|running|complete|failed|timeout|blocked`), epoch progress, validation AUC, loss, ETA, GPU memory.
- `env.json` — Python, PyTorch, CUDA, package versions, and git commit SHA.
- `curves.json` — ROC (`fpr`, `tpr`) and Precision-Recall (`precision`, `recall`) coordinates.
- `calibration.json` — 10-bin reliability curve counts, mean probabilities, and empirical positive rates before and after temperature scaling.
- `errors.json` — Top-20 false positives and top-20 false negatives with `image_id`, `source`, and calibrated probability.
- `logs/train.jsonl` — Epoch-by-epoch structured JSON lines log.
- `gradcam/` — Grad-CAM / saliency overlays (public sources only).
- `checkpoints/` — Checkpoint directory (tracked in `docs/artifacts.md`, never committed to Git).

## 2. Canonical `run_id` Format
`<approach>__<model>__<pretraining>__<augmentation>__<depth>__<split_scheme>__s<seed>`
Example: `a1__densenet121__xrv__clahe_scanner__full__pooled__s42`
