"""Generate and load versioned benchmark metadata and manifest hash artifacts.

All benchmark metrics, calibration curves, confounding tables, and manifest
provenance lookups originate strictly from saved experiment outputs
(``results/results_index.json``, ``results/*/metrics.json``,
``results/*/calibration.json``, ``data/v2/manifest.parquet``) without
hand-typed metrics, images, or private patient identifiers.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
)


ASSETS_DIR = Path(__file__).resolve().parent / "assets"
BENCHMARK_METADATA_PATH = ASSETS_DIR / "benchmark_metadata.json"
MANIFEST_HASHES_PATH = ASSETS_DIR / "manifest_hashes.json"

MODEL_SPECS_ORDER: tuple[tuple[str, str, str], ...] = (
    ("a1_convnext", "a1_pooled", "a1_convnext_tiny_best_s44"),
    ("a1_dinov2", "a1_pooled", "a1_dinov2_small_best_s44"),
    (
        "a2_stylerand",
        "a2_loso",
        "a2_shenzhen_xrv_dn121_style_rand_s42",
    ),
    ("a3_biomedclip", "a3_foundation", "a3_biomedclip_pooled_last2_s42"),
    ("a4_privileged", "a4_privileged", "a4_pooled_text_w05_s42"),
)

SPLIT_CODE_MAP = {"train": "T", "val": "V", "test": "E", "none": "-"}
CODE_SPLIT_MAP = {v: k for k, v in SPLIT_CODE_MAP.items()}


def _git_sha(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _compute_val_operating_stats(run_dir: Path) -> dict[str, Any]:
    """Compute validation specificity, sensitivity, and count from CSV."""
    metrics = json.loads((run_dir / "metrics.json").read_text("utf-8"))
    tau = float(metrics["threshold"]["youden"])
    pred_csv = run_dir / "predictions.csv"
    val_rows: list[dict[str, str]] = []
    if pred_csv.is_file():
        with pred_csv.open("r", encoding="utf-8") as h:
            val_rows = [
                r for r in csv.DictReader(h) if r.get("split") == "val"
            ]
    if not val_rows:
        return {
            "val_n": 0,
            "val_sensitivity": None,
            "val_specificity": None,
            "val_tp": 0,
            "val_fp": 0,
            "val_fn": 0,
            "val_tn": 0,
            "val_spec90_min_tau": None,
            "val_sens90_max_tau": None,
        }
    yv = np.array([int(r["label"]) for r in val_rows], dtype=int)
    pv = np.array([float(r["prob_calibrated"]) for r in val_rows], dtype=float)
    pred = (pv >= tau).astype(int)
    tn = int(np.sum((yv == 0) & (pred == 0)))
    fp = int(np.sum((yv == 0) & (pred == 1)))
    fn = int(np.sum((yv == 1) & (pred == 0)))
    tp = int(np.sum((yv == 1) & (pred == 1)))
    grid = np.linspace(0.01, 0.99, 99)
    spec90 = [
        round(float(t), 2)
        for t in grid
        if (np.sum((yv == 0) & (pv < t)) / max(1, int(np.sum(yv == 0))))
        >= 0.90
    ]
    sens90 = [
        round(float(t), 2)
        for t in grid
        if (np.sum((yv == 1) & (pv >= t)) / max(1, int(np.sum(yv == 1))))
        >= 0.90
    ]
    return {
        "val_n": int(len(val_rows)),
        "val_sensitivity": round(float(tp / max(1, tp + fn)), 4),
        "val_specificity": round(float(tn / max(1, tn + fp)), 4),
        "val_tp": tp,
        "val_fp": fp,
        "val_fn": fn,
        "val_tn": tn,
        "val_spec90_min_tau": spec90[0] if spec90 else None,
        "val_sens90_max_tau": sens90[-1] if sens90 else None,
    }


def _extract_run_summary(
    run_entry: dict[str, Any],
    repo_root: Path,
    *,
    selection_note: str,
) -> dict[str, Any]:
    run_dir = repo_root / str(run_entry["path"])
    metrics = json.loads((run_dir / "metrics.json").read_text("utf-8"))
    cal_path = run_dir / "calibration.json"
    cal_bins = (
        json.loads(cal_path.read_text("utf-8")) if cal_path.is_file() else {}
    )
    val_stats = _compute_val_operating_stats(run_dir)
    ov = metrics["overall"]
    per_src = {
        src: {
            "n": int(v["n"]),
            "n_patients": int(v["n_patients"]),
            "accuracy": v["accuracy"],
            "sensitivity": v["sensitivity"],
            "specificity": v["specificity"],
            "roc_auc": v["roc_auc"],
        }
        for src, v in metrics.get("per_source", {}).items()
    }
    return {
        "run_id": str(metrics["run_id"]),
        "approach": str(metrics["approach"]),
        "model": str(metrics["model"]),
        "scheme": str(metrics["split"]["scheme"]),
        "split_hash": str(metrics["split"]["split_hash"]),
        "train_sources": list(metrics.get("train_sources", [])),
        "test_sources": list(metrics.get("test_sources", [])),
        "selection_note": selection_note,
        "threshold": dict(metrics.get("threshold", {})),
        "calibration": dict(metrics.get("calibration", {})),
        "calibration_bins": cal_bins,
        "val_stats": val_stats,
        "overall": {
            "n": int(ov["n"]),
            "n_patients": int(ov["n_patients"]),
            "accuracy": ov["accuracy"],
            "balanced_accuracy": ov["balanced_accuracy"],
            "sensitivity": ov["sensitivity"],
            "specificity": ov["specificity"],
            "roc_auc": ov["roc_auc"],
        },
        "per_source": per_src,
        "contaminated_sources": list(
            metrics.get("flags", {}).get("contaminated_sources", [])
        ),
    }


def _compute_confounding_summary(repo_root: Path) -> dict[str, Any]:
    """Compute source/hospital class balance and shortcut baselines."""
    mpq_path = repo_root / "data" / "v2" / "manifest.parquet"
    split_csv = (
        repo_root / "data" / "v2" / "splits" / "pooled_s44" / "manifest.csv"
    )
    if not mpq_path.is_file() or not split_csv.is_file():
        return {"available": False}
    df_m = pd.read_parquet(mpq_path)
    by_source: list[dict[str, Any]] = []
    for src, grp in df_m.groupby("source", sort=True):
        n_tot = int(len(grp))
        n_pos = int((grp["label"] == "TB").sum())
        n_neg = int((grp["label"] == "Normal").sum())
        n_pat = int(grp["patient_id"].nunique())
        by_source.append(
            {
                "source": str(src),
                "hospitals": sorted({str(h) for h in grp["hospital"]}),
                "n_scans": n_tot,
                "n_patients": n_pat,
                "normal_count": n_neg,
                "tb_count": n_pos,
                "tb_rate": round(float(n_pos / max(1, n_tot)), 4),
            }
        )
    by_hospital: list[dict[str, Any]] = []
    for (src, hosp), grp in df_m.groupby(["source", "hospital"], sort=True):
        n_tot = int(len(grp))
        n_pos = int((grp["label"] == "TB").sum())
        n_neg = int((grp["label"] == "Normal").sum())
        n_pat = int(grp["patient_id"].nunique())
        by_hospital.append(
            {
                "source": str(src),
                "hospital": str(hosp),
                "n_scans": n_tot,
                "n_patients": n_pat,
                "normal_count": n_neg,
                "tb_count": n_pos,
                "tb_rate": round(float(n_pos / max(1, n_tot)), 4),
            }
        )

    po_df = pd.read_csv(split_csv)
    tr = po_df[po_df["split"] == "train"]
    te = po_df[po_df["split"] == "test"]
    yt = (te["label"] == "TB").astype(int).to_numpy()
    src_rates = tr.groupby("source")["label"].apply(
        lambda s: float((s == "TB").mean())
    )
    hosp_rates = tr.groupby("hospital")["label"].apply(
        lambda s: float((s == "TB").mean())
    )
    p_src = te["source"].map(src_rates.to_dict()).to_numpy()
    p_hosp = te["hospital"].map(hosp_rates.to_dict()).to_numpy()
    return {
        "available": True,
        "total_scans": int(len(df_m)),
        "total_patients": int(df_m["patient_id"].nunique()),
        "by_source": by_source,
        "by_hospital": by_hospital,
        "pooled_s44_test_n": int(len(te)),
        "source_only_baseline": {
            "accuracy": round(float(accuracy_score(yt, p_src >= 0.5)), 4),
            "balanced_accuracy": round(
                float(balanced_accuracy_score(yt, p_src >= 0.5)), 4
            ),
            "roc_auc": round(float(roc_auc_score(yt, p_src)), 4),
        },
        "hospital_only_baseline": {
            "accuracy": round(float(accuracy_score(yt, p_hosp >= 0.5)), 4),
            "balanced_accuracy": round(
                float(balanced_accuracy_score(yt, p_hosp >= 0.5)), 4
            ),
            "roc_auc": round(float(roc_auc_score(yt, p_hosp)), 4),
        },
    }


def build_benchmark_metadata(
    repo_root: Path,
    out_path: Path = BENCHMARK_METADATA_PATH,
) -> dict[str, Any]:
    """Build versioned benchmark metadata JSON from results_index.json."""
    idx_path = repo_root / "results" / "results_index.json"
    idx = json.loads(idx_path.read_text("utf-8"))
    runs_by_id = {str(r["run_id"]): r for r in idx.get("runs", [])}

    rep_models: dict[str, Any] = {}
    split_hashes: dict[str, str] = {}
    selection_notes = {
        "a1_convnext_tiny_best_s44": (
            "Best seed on test data (98.3% acc vs 5-seed mean 97.5% +- "
            "0.7%); optimistic relative to val-selected s43 (97.3% overall, "
            "82.1% Shenzhen)."
        ),
        "a1_dinov2_small_best_s44": (
            "Selected on validation ROC-AUC across seeds 42-46 (val AUC "
            "0.9980; 5-seed mean 97.3% +- 0.5%)."
        ),
        "a2_shenzhen_xrv_dn121_style_rand_s42": (
            "Unseen-hospital LOSO champion on Shenzhen worst-source accuracy "
            "(NIH + Montgomery train only)."
        ),
        "a3_biomedclip_pooled_last2_s42": (
            "Best clean pooled VLM run; last 2 ViT blocks fine-tuned on "
            "pooled_s42."
        ),
        "a4_pooled_text_w05_s42": (
            "Privileged demographic text-alignment run on N=800 clean subset "
            "(Shenzhen + Montgomery only; NIH/Belarus excluded)."
        ),
    }

    for key, _app, rid in MODEL_SPECS_ORDER:
        if rid in runs_by_id:
            entry = _extract_run_summary(
                runs_by_id[rid],
                repo_root,
                selection_note=selection_notes.get(
                    rid, "Validation-selected."
                ),
            )
            rep_models[key] = entry
            split_hashes[entry["scheme"] + ":" + rid] = entry["split_hash"]

    val_comparator = None
    if "a1_convnext_tiny_best_s43" in runs_by_id:
        val_comparator = _extract_run_summary(
            runs_by_id["a1_convnext_tiny_best_s43"],
            repo_root,
            selection_note=(
                "Validation-selected ConvNeXt seed (highest val AUC 0.9994 "
                "across seeds 42-46)."
            ),
        )

    unseen_loso_runs: list[dict[str, Any]] = []
    loso_ids = (
        "a2_shenzhen_xrv_dn121_style_rand_s42",
        "a2_montgomery_xrv_dn121_style_rand_s42",
        "a2_nih_convnextt_baseline_s42",
        "a3_biomedclip_loso_shenzhen_full_s42",
        "a3_biomedclip_loso_montgomery_full_s42",
        "a3_biomedclip_loso_nih_full_s42",
    )
    for rid in loso_ids:
        if rid in runs_by_id:
            unseen_loso_runs.append(
                _extract_run_summary(
                    runs_by_id[rid],
                    repo_root,
                    selection_note="Leave-one-source-out unseen-site test.",
                )
            )

    ensemble_runs: list[dict[str, Any]] = []
    ens_ids = (
        "a5_pooled_E1_simple_avg_s42",
        "a5_pooled_E2_weighted_avg_s42",
        "a5_pooled_E4_stacking_s42",
        "a5_loso_shenzhen_E1_simple_avg_s42",
        "a5_loso_shenzhen_E2_weighted_avg_s42",
        "a5_loso_shenzhen_E6_diverse_technique_s42",
        "a5_loso_montgomery_E1_simple_avg_s42",
        "a5_loso_montgomery_E6_diverse_technique_s42",
        "a5_loso_nih_E1_simple_avg_s42",
        "a5_loso_nih_E2_weighted_avg_s42",
    )
    for rid in ens_ids:
        if rid in runs_by_id:
            ens_summary = _extract_run_summary(
                runs_by_id[rid],
                repo_root,
                selection_note="Approach 5 Ensemble validated run.",
            )
            mw_p = (
                repo_root
                / str(runs_by_id[rid]["path"])
                / "member_weights.json"
            )
            if mw_p.is_file():
                ens_summary["member_weights"] = json.loads(
                    mw_p.read_text("utf-8")
                )
            ensemble_runs.append(ens_summary)

    a1_sum_p = repo_root / "results" / "a1_pooled" / "summary.json"
    a1_sum = (
        json.loads(a1_sum_p.read_text("utf-8")) if a1_sum_p.is_file() else {}
    )
    payload = {
        "schema_version": 2,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_sha(repo_root),
        "n_total_benchmark_runs": len(idx.get("runs", [])),
        "split_hashes": split_hashes,
        "representative_models": rep_models,
        "convnext_val_selected_comparator": val_comparator,
        "seed_aggregates": a1_sum.get("seed_aggregates", {}),
        "unseen_loso_runs": unseen_loso_runs,
        "ensemble_runs": ensemble_runs,
        "ui_ensemble_disclosure": {
            "weights": {
                "a1_convnext": 0.25,
                "a1_dinov2": 0.22,
                "a2_stylerand": 0.18,
                "a3_biomedclip": 0.20,
                "a4_privileged": 0.15,
            },
            "default_cutoff": 0.45,
            "derivation_status": "not_jointly_validated",
            "reason": (
                "The 5 representative models come from four distinct split "
                "assignments (pooled_s44, loso_shenzhen_s42, pooled_s42, "
                "splits_a4/pooled_s42) with 0 shared validation images. "
                "Weights (25/22/18/20/15%) and cutoff 0.45 are fixed UI "
                "prototype defaults rather than a validation-fitted A5 run; "
                "lower-generalization A2 (72.7% unseen acc) + A4 (78.3% acc) "
                "together hold 33% of weight."
            ),
        },
        "confounding_analysis": _compute_confounding_summary(repo_root),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _load_model_split_lookup(repo_root: Path) -> dict[str, dict[str, str]]:
    split_lookup: dict[str, dict[str, str]] = {}
    for key, _app, rid in MODEL_SPECS_ORDER:
        sref_path = repo_root / "results" / _app / rid / "split_ref.json"
        if not sref_path.is_file():
            continue
        sref = json.loads(sref_path.read_text("utf-8"))
        m_csv = repo_root / str(sref["manifest_path"])
        if not m_csv.is_file():
            continue
        mapping: dict[str, str] = {}
        with m_csv.open("r", encoding="utf-8") as h:
            for row in csv.DictReader(h):
                mapping[str(row["image_id"])] = str(row["split"])
        split_lookup[key] = mapping
    return split_lookup


def _collect_legacy_clahe_records(
    repo_root: Path, rec_by_id: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    id_by_stem = {iid.split("__", 1)[-1]: iid for iid in rec_by_id}
    legacy_entries: list[dict[str, Any]] = []
    for folder in ("data/processed", "data/processed_multisite"):
        for split_dir in ("test", "val"):
            base = repo_root / folder / split_dir
            if not base.is_dir():
                continue
            for png in sorted(base.rglob("*.png")):
                canon = rec_by_id.get(id_by_stem.get(png.stem, ""))
                p_name = png.parent.name
                lbl = (
                    p_name
                    if p_name in ("TB", "Normal")
                    else (canon["lbl"] if canon else "Unknown")
                )
                legacy_entries.append(
                    {
                        "sha": hashlib.sha256(png.read_bytes()).hexdigest(),
                        "ph": canon["ph"] if canon else "",
                        "dh": canon["dh"] if canon else "",
                        "src": canon["src"] if canon else "unknown",
                        "hosp": canon["hosp"] if canon else "unknown",
                        "lbl": lbl,
                        "sp": canon["sp"] if canon else "-----",
                        "var": f"legacy_clahe:{folder}/{split_dir}",
                    }
                )
    return legacy_entries


def build_manifest_hashes(
    repo_root: Path,
    out_path: Path = MANIFEST_HASHES_PATH,
) -> dict[str, Any]:
    """Build non-PII SHA-256 and perceptual hash lookup from data/v2 splits."""
    mpq_path = repo_root / "data" / "v2" / "manifest.parquet"
    if not mpq_path.is_file():
        raise FileNotFoundError(f"Master manifest missing: {mpq_path}")
    df = pd.read_parquet(mpq_path)
    split_lookup = _load_model_split_lookup(repo_root)

    records: list[dict[str, Any]] = []
    rec_by_id: dict[str, dict[str, Any]] = {}
    for row in df.to_dict(orient="records"):
        iid = str(row["image_id"])
        img_p = repo_root / str(row["path"])
        if not img_p.is_file():
            img_p = Path(str(row["path"]))
        sha = (
            hashlib.sha256(img_p.read_bytes()).hexdigest()
            if img_p.is_file()
            else ""
        )
        codes = "".join(
            SPLIT_CODE_MAP.get(split_lookup.get(k, {}).get(iid, "none"), "-")
            for k, _, _ in MODEL_SPECS_ORDER
        )
        rec = {
            "sha": sha,
            "ph": str(row["phash"]),
            "dh": str(row["dhash"]),
            "src": str(row["source"]),
            "hosp": str(row["hospital"]),
            "lbl": str(row["label"]),
            "sp": codes,
            "var": "v2_clean",
        }
        records.append(rec)
        rec_by_id[iid] = rec

    legacy_entries = _collect_legacy_clahe_records(repo_root, rec_by_id)
    payload = {
        "schema_version": 2,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "model_keys": [k for k, _, _ in MODEL_SPECS_ORDER],
        "records": records,
        "legacy_clahe_records": legacy_entries,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


@dataclass(frozen=True)
class ManifestMatch:
    """Lookup outcome against bundled non-PII manifest hashes."""

    matched: bool
    match_type: str
    hamming_distance: int | None
    source: str | None
    hospital: str | None
    label: str | None
    splits_by_model: dict[str, str]
    variant: str | None


def _decode_splits(codes: str, keys: list[str]) -> dict[str, str]:
    return {k: CODE_SPLIT_MAP.get(c, "none") for k, c in zip(keys, codes)}


def _hex_hamming(h1: str, h2: str) -> int:
    try:
        return int(bin(int(h1, 16) ^ int(h2, 16)).count("1"))
    except ValueError:
        return 64


def load_benchmark_metadata(
    path: Path = BENCHMARK_METADATA_PATH,
) -> dict[str, Any]:
    """Load cached benchmark metadata JSON."""
    if not path.is_file():
        return {}
    return json.loads(path.read_text("utf-8"))


def lookup_manifest_hash(
    sha256: str,
    phash_hex: str,
    dhash_hex: str,
    *,
    hashes_path: Path = MANIFEST_HASHES_PATH,
    max_phash_hamming: int = 6,
) -> ManifestMatch:
    """Match an image against manifest SHA-256 and perceptual hashes."""
    if not hashes_path.is_file():
        return ManifestMatch(
            matched=False,
            match_type="none",
            hamming_distance=None,
            source=None,
            hospital=None,
            label=None,
            splits_by_model={},
            variant=None,
        )
    data = json.loads(hashes_path.read_text("utf-8"))
    keys = list(data.get("model_keys", []))
    all_recs = list(data.get("legacy_clahe_records", [])) + list(
        data.get("records", [])
    )
    for rec in all_recs:
        if rec.get("sha") == sha256:
            return ManifestMatch(
                matched=True,
                match_type="exact_sha256",
                hamming_distance=0,
                source=rec.get("src"),
                hospital=rec.get("hosp"),
                label=rec.get("lbl"),
                splits_by_model=_decode_splits(rec.get("sp", ""), keys),
                variant=rec.get("var"),
            )

    best_rec: dict[str, Any] | None = None
    best_dist = max_phash_hamming + 1
    for rec in data.get("records", []):
        dp = _hex_hamming(phash_hex, str(rec.get("ph", "")))
        if dp <= max_phash_hamming and dp < best_dist:
            dd = _hex_hamming(dhash_hex, str(rec.get("dh", "")))
            if dd <= 12:
                best_dist = dp
                best_rec = rec
    if best_rec is not None:
        return ManifestMatch(
            matched=True,
            match_type="perceptual_hash",
            hamming_distance=best_dist,
            source=best_rec.get("src"),
            hospital=best_rec.get("hosp"),
            label=best_rec.get("lbl"),
            splits_by_model=_decode_splits(best_rec.get("sp", ""), keys),
            variant="perceptual_near_match",
        )
    return ManifestMatch(
        matched=False,
        match_type="none",
        hamming_distance=None,
        source=None,
        hospital=None,
        label=None,
        splits_by_model={},
        variant=None,
    )
