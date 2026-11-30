"""Ensembles E1-E6 from saved predictions.csv and cached embeddings."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

from tb_detection.core.eval.biostatistics import compute_patient_bootstrap_ci
from tb_detection.core.eval.harness import RunMetadata, evaluate_run
from tb_detection.core.eval.metrics import PREDICTIONS_CSV_COLUMNS
from tb_detection.core.models.registry import LABEL_TO_ID
from tb_detection.core.tracking.registry import ensure_run_dir


def _load_member_table(
    run_dir: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    val_map: dict[str, dict[str, Any]] = {}
    test_map: dict[str, dict[str, Any]] = {}
    with (run_dir / "predictions.csv").open("r", encoding="utf-8") as h:
        for row in csv.DictReader(h):
            rec = {
                "image_id": str(row["image_id"]),
                "source": str(row["source"]),
                "patient_id": str(row["patient_id"]),
                "label": int(row["label"]),
                "prob": float(row["prob_calibrated"]),
            }
            if row["split"] == "val":
                val_map[rec["image_id"]] = rec
            elif row["split"] == "test":
                test_map[rec["image_id"]] = rec
    return val_map, test_map


def _align_members(
    member_dirs: list[Path],
) -> tuple[
    list[dict[str, Any]],
    np.ndarray,
    list[dict[str, Any]],
    np.ndarray,
    list[str],
]:
    loaded = [_load_member_table(d) for d in member_dirs]
    val_ids = sorted(set.intersection(*(set(v.keys()) for v, _ in loaded)))
    test_ids = sorted(set.intersection(*(set(t.keys()) for _, t in loaded)))
    if not val_ids or not test_ids:
        raise ValueError("Ensemble members share zero aligned val/test IDs")

    val_meta = [loaded[0][0][iid] for iid in val_ids]
    test_meta = [loaded[0][1][iid] for iid in test_ids]
    val_mat = np.stack(
        [np.array([v[iid]["prob"] for iid in val_ids]) for v, _ in loaded],
        axis=1,
    )
    test_mat = np.stack(
        [np.array([t[iid]["prob"] for iid in test_ids]) for _, t in loaded],
        axis=1,
    )
    return (
        val_meta,
        val_mat,
        test_meta,
        test_mat,
        [d.name for d in member_dirs],
    )


def _within_source_rank(
    probs_mat: np.ndarray, meta: list[dict[str, Any]]
) -> np.ndarray:
    sources = np.array([m["source"] for m in meta])
    out = np.zeros_like(probs_mat, dtype=np.float64)
    for src in np.unique(sources):
        mask = sources == src
        n_sub = int(mask.sum())
        for j in range(probs_mat.shape[1]):
            ranks = rankdata(probs_mat[mask, j], method="average")
            out[mask, j] = (ranks - 0.5) / max(1, n_sub)
    return out


def compute_pairwise_diversity(
    member_names: list[str], probs_mat: np.ndarray, tau: float = 0.5
) -> dict[str, Any]:
    """Compute pairwise Pearson correlation and binary disagreement rate."""
    pairs: list[dict[str, Any]] = []
    n_m = len(member_names)
    preds = (probs_mat >= tau).astype(int)
    for i in range(n_m):
        for j in range(i + 1, n_m):
            p_i, p_j = probs_mat[:, i], probs_mat[:, j]
            if float(np.std(p_i)) < 1e-8 or float(np.std(p_j)) < 1e-8:
                corr = 1.0
            else:
                corr = float(np.corrcoef(p_i, p_j)[0, 1])
            dis = float(np.mean(preds[:, i] != preds[:, j]))
            pairs.append(
                {
                    "member_a": member_names[i],
                    "member_b": member_names[j],
                    "pearson_corr": round(corr, 4),
                    "disagreement_rate": round(dis, 4),
                }
            )
    return {"pairs": pairs}


def greedy_forward_select(
    val_probs: np.ndarray,
    y_val: np.ndarray,
    *,
    max_members: int = 5,
) -> list[int]:
    """Select up to ``max_members`` via greedy forward selection on val AUC."""
    n_m = val_probs.shape[1]
    if n_m <= 1:
        return list(range(n_m))
    aucs = [
        (
            float(roc_auc_score(y_val, val_probs[:, j]))
            if len(set(y_val)) > 1
            else 0.5
        )
        for j in range(n_m)
    ]
    selected = [int(np.argmax(aucs))]
    best_auc = aucs[selected[0]]
    while len(selected) < min(max_members, n_m):
        cand_best_idx: int | None = None
        cand_best_auc = best_auc
        for j in range(n_m):
            if j in selected:
                continue
            avg = np.mean(val_probs[:, selected + [j]], axis=1)
            auc = float(roc_auc_score(y_val, avg))
            if auc > cand_best_auc + 1e-5:
                cand_best_auc = auc
                cand_best_idx = j
        if cand_best_idx is None:
            break
        selected.append(cand_best_idx)
        best_auc = cand_best_auc
    return selected


def _fit_simplex_weights(val_mat: np.ndarray, y_val: np.ndarray) -> np.ndarray:
    n_m = val_mat.shape[1]
    if n_m == 1:
        return np.array([1.0])

    def _loss(w: np.ndarray) -> float:
        p = np.clip(val_mat @ w, 1e-6, 1.0 - 1e-6)
        bce = -np.mean(y_val * np.log(p) + (1.0 - y_val) * np.log(1.0 - p))
        return float(bce)

    init = np.full(n_m, 1.0 / n_m)
    res = minimize(
        _loss,
        init,
        bounds=[(0.0, 1.0)] * n_m,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        method="SLSQP",
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / max(1e-8, float(w.sum()))


def _fit_nested_stacking(
    val_mat: np.ndarray,
    y_val: np.ndarray,
    pids_val: list[str],
    test_mat: np.ndarray,
    *,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    unique_groups = len(set(pids_val))
    n_splits = min(5, max(2, unique_groups))
    oof_val = np.zeros(len(y_val), dtype=np.float64)
    test_preds: list[np.ndarray] = []
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    for tr_idx, va_idx in sgkf.split(val_mat, y_val, groups=pids_val):
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        clf.fit(val_mat[tr_idx], y_val[tr_idx])
        oof_val[va_idx] = clf.predict_proba(val_mat[va_idx])[:, 1]
        test_preds.append(clf.predict_proba(test_mat)[:, 1])
    full_clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    full_clf.fit(val_mat, y_val)
    coef_info = {"coef": [round(float(c), 4) for c in full_clf.coef_[0]]}
    return oof_val, np.mean(np.stack(test_preds, axis=0), axis=0), coef_info


def _paired_vs_best_single(
    test_mat: np.ndarray,
    ens_test: np.ndarray,
    y_test: np.ndarray,
    pids_test: list[str],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    single_aucs = [
        (
            float(roc_auc_score(y_test, test_mat[:, j]))
            if len(set(y_test)) > 1
            else 0.5
        )
        for j in range(test_mat.shape[1])
    ]
    best_j = int(np.argmax(single_aucs))
    best_p = test_mat[:, best_j]
    ci = compute_patient_bootstrap_ci(
        y_test,
        np.arange(len(y_test), dtype=float),
        pids_test,
        lambda yt, idx: (
            float(
                roc_auc_score(yt, ens_test[idx.astype(int)])
                - roc_auc_score(yt, best_p[idx.astype(int)])
            )
            if len(set(yt)) > 1
            else 0.0
        ),
        n_bootstrap=300,
        seed=seed,
    )
    return {
        "best_single_index": best_j,
        "best_single_auc": round(single_aucs[best_j], 6),
        "ensemble_auc": round(
            (
                float(roc_auc_score(y_test, ens_test))
                if len(set(y_test)) > 1
                else 0.5
            ),
            6,
        ),
        "auc_delta": round(float(ci.estimate), 6),
        "ci95": [round(float(ci.ci_lower), 6), round(float(ci.ci_upper), 6)],
        "significant_improvement": bool(ci.ci_lower > 0.0),
    }


def _save_and_evaluate_ensemble(
    run_id: str,
    combiner_name: str,
    member_names: list[str],
    split_ref_path: Path,
    results_root: Path,
    val_meta: list[dict[str, Any]],
    p_val: np.ndarray,
    test_meta: list[dict[str, Any]],
    p_test: np.ndarray,
    weights_info: dict[str, Any],
    diversity_info: dict[str, Any],
    paired_info: dict[str, Any],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    split_ref = json.loads(split_ref_path.read_text(encoding="utf-8"))
    run_dir = ensure_run_dir(results_root, "a5_ensemble", run_id)
    (run_dir / "split_ref.json").write_text(
        json.dumps(split_ref, indent=2) + "\n", encoding="utf-8"
    )
    pred_rows: list[dict[str, Any]] = []
    for sp, meta_list, probs in (
        ("val", val_meta, p_val),
        ("test", test_meta, p_test),
    ):
        for m, p in zip(meta_list, probs.tolist()):
            pred_rows.append(
                {
                    "image_id": m["image_id"],
                    "source": m["source"],
                    "patient_id": m["patient_id"],
                    "split": sp,
                    "label": m["label"],
                    "prob_raw": f"{float(p):.8f}",
                    "prob_calibrated": f"{float(p):.8f}",
                    "fold_or_seed": seed,
                }
            )
    with (run_dir / "predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as h:
        writer = csv.DictWriter(h, fieldnames=list(PREDICTIONS_CSV_COLUMNS))
        writer.writeheader()
        writer.writerows(pred_rows)

    (run_dir / "member_weights.json").write_text(
        json.dumps(
            {
                "combiner": combiner_name,
                "members": member_names,
                "weights": weights_info,
                "paired_vs_best_single": paired_info,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "diversity.json").write_text(
        json.dumps(diversity_info, indent=2) + "\n", encoding="utf-8"
    )

    meta = RunMetadata(
        run_id=run_id,
        approach="a5_ensemble",
        model=f"ensemble_{combiner_name}",
        pretraining="multi_family",
        augmentation="inherited",
        finetune_depth="ensemble",
        scheme=str(split_ref["scheme"]),
        split_hash=str(split_ref["split_hash"]),
        seed=seed,
        train_sources=tuple(sorted({str(m["source"]) for m in val_meta})),
        test_sources=tuple(sorted({str(m["source"]) for m in test_meta})),
        config_hash=f"{combiner_name}_{len(member_names)}m",
        command=f"tb ensemble --run-id {run_id}",
        n_bootstrap=300,
    )
    return evaluate_run(run_dir, meta)


def run_prediction_ensemble(
    run_id: str,
    combiner: str,
    member_dirs: list[Path],
    split_ref_path: Path,
    results_root: Path,
    *,
    max_members: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run E1, E2, E3, E4, or E6 strictly from saved ``predictions.csv``."""
    val_m, val_mat, test_m, test_mat, names = _align_members(member_dirs)
    y_val = np.array([m["label"] for m in val_m], dtype=int)
    y_test = np.array([m["label"] for m in test_m], dtype=int)
    pids_val = [m["patient_id"] for m in val_m]
    pids_test = [m["patient_id"] for m in test_m]

    sel = greedy_forward_select(val_mat, y_val, max_members=max_members)
    names_s = [names[i] for i in sel]
    v_sub = val_mat[:, sel]
    t_sub = test_mat[:, sel]
    diversity = compute_pairwise_diversity(names_s, t_sub)

    if combiner == "E1_simple_avg":
        w = np.full(len(sel), 1.0 / len(sel))
        p_val, p_test = v_sub @ w, t_sub @ w
        w_info: dict[str, Any] = {
            n: round(float(v), 4) for n, v in zip(names_s, w)
        }
    elif combiner == "E2_weighted_avg":
        w = _fit_simplex_weights(v_sub, y_val)
        p_val, p_test = v_sub @ w, t_sub @ w
        w_info = {n: round(float(v), 4) for n, v in zip(names_s, w)}
    elif combiner == "E3_rank_avg":
        p_val = np.mean(_within_source_rank(v_sub, val_m), axis=1)
        p_test = np.mean(_within_source_rank(t_sub, test_m), axis=1)
        w_info = {n: round(1.0 / len(sel), 4) for n in names_s}
    elif combiner == "E4_stacking":
        p_val, p_test, w_info = _fit_nested_stacking(
            v_sub, y_val, pids_val, t_sub, seed=seed
        )
    else:
        w = _fit_simplex_weights(v_sub, y_val)
        p_val, p_test = v_sub @ w, t_sub @ w
        w_info = {n: round(float(v), 4) for n, v in zip(names_s, w)}

    paired = _paired_vs_best_single(
        t_sub, p_test, y_test, pids_test, seed=seed
    )
    return _save_and_evaluate_ensemble(
        run_id,
        combiner,
        names_s,
        split_ref_path,
        results_root,
        val_m,
        p_val,
        test_m,
        p_test,
        w_info,
        diversity,
        paired,
        seed=seed,
    )


def run_embedding_gbdt_ensemble(
    run_id: str,
    cache_paths: list[Path],
    split_ref_path: Path,
    results_root: Path,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Run E5 XGBoost on concatenated frozen foundation embeddings."""
    loaded = [np.load(p, allow_pickle=False) for p in cache_paths]
    base_ids = loaded[0]["image_id"].tolist()
    mats = [arr["embeddings"] for arr in loaded]
    full_x = np.concatenate(mats, axis=1)
    id_to_idx = {str(iid): i for i, iid in enumerate(base_ids)}

    split_ref = json.loads(split_ref_path.read_text(encoding="utf-8"))
    with Path(split_ref["manifest_path"]).open("r", encoding="utf-8") as h:
        rows = list(csv.DictReader(h))
    by_sp: dict[str, list[tuple[int, dict[str, str]]]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    for r in rows:
        sp = str(r.get("split", ""))
        iid = str(r["image_id"])
        if sp in by_sp and iid in id_to_idx:
            by_sp[sp].append((id_to_idx[iid], r))

    x_tr = full_x[[i for i, _ in by_sp["train"]]]
    y_tr = np.array([LABEL_TO_ID[r["label"]] for _, r in by_sp["train"]])
    x_va = full_x[[i for i, _ in by_sp["val"]]]
    y_va = np.array([LABEL_TO_ID[r["label"]] for _, r in by_sp["val"]])
    x_te = full_x[[i for i, _ in by_sp["test"]]]

    clf = XGBClassifier(
        n_estimators=250,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.4,
        reg_lambda=5.0,
        reg_alpha=1.0,
        eval_metric="auc",
        early_stopping_rounds=25,
        random_state=seed,
        n_jobs=4,
    )
    clf.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], verbose=False)
    p_va = clf.predict_proba(x_va)[:, 1]
    p_te = clf.predict_proba(x_te)[:, 1]

    val_m = [
        {
            "image_id": str(r["image_id"]),
            "source": str(r["source"]),
            "patient_id": str(r["patient_id"]),
            "label": LABEL_TO_ID[r["label"]],
        }
        for _, r in by_sp["val"]
    ]
    test_m = [
        {
            "image_id": str(r["image_id"]),
            "source": str(r["source"]),
            "patient_id": str(r["patient_id"]),
            "label": LABEL_TO_ID[r["label"]],
        }
        for _, r in by_sp["test"]
    ]
    names = [p.stem for p in cache_paths]
    return _save_and_evaluate_ensemble(
        run_id,
        "E5_embedding_gbdt",
        names,
        split_ref_path,
        results_root,
        val_m,
        p_va,
        test_m,
        p_te,
        {"model": "xgboost", "n_features": int(full_x.shape[1])},
        {"pairs": []},
        {"note": "Concatenated frozen embeddings XGBoost"},
        seed=seed,
    )


def run_a5_suite(
    results_root: Path,
    split_specs: list[tuple[str, Path, list[Path], list[Path]]],
    cache_paths: list[Path],
) -> list[dict[str, Any]]:
    """Run all E1-E6 ensembles on every provided split."""
    outputs: list[dict[str, Any]] = []
    for sp_name, sp_path, fam_dirs, tech_dirs in split_specs:
        for comb in (
            "E1_simple_avg",
            "E2_weighted_avg",
            "E3_rank_avg",
            "E4_stacking",
        ):
            if fam_dirs:
                outputs.append(
                    run_prediction_ensemble(
                        f"a5_{sp_name}_{comb}_s42",
                        comb,
                        fam_dirs,
                        sp_path,
                        results_root,
                    )
                )
        if cache_paths:
            outputs.append(
                run_embedding_gbdt_ensemble(
                    f"a5_{sp_name}_E5_embedding_gbdt_s42",
                    cache_paths,
                    sp_path,
                    results_root,
                )
            )
        if tech_dirs:
            outputs.append(
                run_prediction_ensemble(
                    f"a5_{sp_name}_E6_diverse_technique_s42",
                    "E2_weighted_avg",
                    tech_dirs,
                    sp_path,
                    results_root,
                )
            )
    build_a5_summary(results_root)
    return outputs


def build_a5_summary(results_root: Path) -> dict[str, Any]:
    """Build Approach 5 summary and side-by-side leaderboard."""
    a5_dir = results_root / "a5_ensemble"
    entries: list[dict[str, Any]] = []
    if a5_dir.is_dir():
        for mp in sorted(a5_dir.glob("*/metrics.json")):
            data = json.loads(mp.read_text(encoding="utf-8"))
            mw_p = mp.parent / "member_weights.json"
            mw = (
                json.loads(mw_p.read_text(encoding="utf-8"))
                if mw_p.is_file()
                else {}
            )
            entries.append(
                {
                    "run_id": data["run_id"],
                    "scheme": data["split"]["scheme"],
                    "accuracy": data["overall"]["accuracy"]["value"],
                    "roc_auc": data["overall"]["roc_auc"]["value"],
                    "ece_before": data["calibration"]["ece_before"],
                    "ece_after": data["calibration"]["ece_after"],
                    "paired_vs_best_single": mw.get("paired_vs_best_single"),
                }
            )
    summary = {"n_ensembles": len(entries), "ensembles": entries}
    a5_dir.mkdir(parents=True, exist_ok=True)
    (a5_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
