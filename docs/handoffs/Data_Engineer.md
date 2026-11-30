# Handoff: Data Engineer

Date: 2026-12-01  
Branch and last commit: `feat/data` (integrated to `main` at Gate 1)

## What changed
- Created `src/tb_detection/core/data/splits.py`:
  - `build_canonical_manifest()`: Ingests `nih.zip`, `shenzen.zip`, `mont_139.zip` (`data/raw/` remains untouched), deduplicates exact SHA-256 hashes, crops thorax ROI without destructively baking CLAHE, materializes 518x518 PNGs under `data/v2/images/`, computes 64-bit pHash + dHash signatures, writes `data/v2/dedup_report.csv`, merges patient + longitudinal Montgomery links + pHash clusters into `split_group`, and writes `data/v2/manifest.parquet` (`7,800` unique images) and `manifest.csv`.
  - `build_split_file()`: Builds `pooled_s42..s46` (stratified by label and source, 70/15/15), `loso_shenzhen_s42`, `loso_montgomery_s42`, and `loso_nih_s42` with `split_ref.json`, `split_hash`, and automatic leakage validation (`validate_split_ref`).
- Created `src/tb_detection/core/data/text_inventory.py`:
  - Audits `shenzhen_metadata.csv` and `montgomery_metadata1.csv` in `data/raw/`, detects explicit longitudinal same-patient links in Montgomery (`MCUCXR_0113`+`0117`; `MCUCXR_0162`+`0166`+`0170`), audits label-leaking text fields (`findings_tb`, Shenzhen/Montgomery `findings`), and writes `docs/text_availability.md`.
- Upgraded `src/tb_detection/core/transforms/pipeline.py` with switchable `apply_clahe_uint8`, `apply_scanner_augmentation`, and `apply_augmentation_pipeline` (`none`, `clahe`, `scanner`, `clahe_scanner`, plus `use_lung_mask_crop`).
- Added `tb data manifest` subcommand in `src/tb_detection/cli.py`.
- Added Phase 1 tests in `tests/test_phase1_foundation.py`.

## Commands to reproduce
```bash
.venv/bin/tb data manifest --raw-dir data/raw --out-dir data/v2 --scheme pooled --seed 42
.venv/bin/tb data validate --split data/v2/splits/pooled_s42/split_ref.json
```

## Result paths
- `data/v2/manifest.parquet`, `data/v2/manifest.csv`, `data/v2/dedup_report.csv`
- `data/v2/splits/{pooled_s42..s46,loso_shenzhen_s42,loso_montgomery_s42,loso_nih_s42}/split_ref.json`
- `docs/text_availability.md`

## Tests run (pytest, ruff, mypy) and outcome
- Verified `black`, `ruff`, `flake8`, `mypy`, and `pytest` (all 8 real splits validated with 0 patient overlap and 0 pHash duplicate overlap).

## Assumptions made
- `loso_nih_s42` evaluates the confounded `nih.zip` archive (`NIH ChestX-ray14 Normal` vs `Belarus TB`); its results must carry the documented confounder caveat (`docs/label_mapping.md`).
- Approach 4 will run on the `800`-image `shenzhen + montgomery` subset using non-leaking structured attributes (`age`, `sex`/`gender`).

## Open issues and blockers
- None; ready for Gate 1 sign-off.
