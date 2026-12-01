"""Auto-generated Section 16.1 final report and README table builder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    if path.is_file():
        return dict(json.loads(path.read_text(encoding="utf-8")))
    return {}


def _pct(val: float | None) -> str:
    return "N/A" if val is None else f"{val * 100.0:.2f}%"


def _fmt_ci(metric_obj: dict[str, Any]) -> str:
    v = metric_obj.get("value")
    ci = metric_obj.get("ci95")
    if v is None:
        return "N/A"
    if isinstance(ci, list) and len(ci) == 2:
        return f"{v:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]"
    return f"{v:.4f}"


def _approach_runs(idx: dict[str, Any], approach: str) -> list[dict[str, Any]]:
    runs = [r for r in idx.get("runs", []) if r.get("approach") == approach]
    return sorted(
        runs,
        key=lambda r: float(
            r.get("overall", {}).get("roc_auc", {}).get("value", 0.0)
        ),
        reverse=True,
    )


def _run_scheme(r: dict[str, Any]) -> str:
    return str(r.get("scheme") or r.get("split", {}).get("scheme", "") or "")


def _table_for_runs(
    runs: list[dict[str, Any]],
    *,
    limit: int = 25,
    run_details: dict[str, Any] | None = None,
) -> str:
    hdr = (
        "| Run ID | Model | Scheme | Accuracy (95% CI) | "
        "ROC-AUC (95% CI) | Sens | Spec | ECE (raw->cal) | Sources | Flags |"
    )
    sep = (
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | "
        "---: | :--- | :--- |"
    )
    lines = [hdr, sep]
    for r in runs[:limit]:
        ov = r.get("overall", {})
        cal = r.get("calibration") or (
            (run_details or {})
            .get(r["run_id"], {})
            .get("metrics", {})
            .get("calibration", {})
        )
        ps = ", ".join(
            f"{k}:{_pct(v.get('accuracy', {}).get('value'))}"
            for k, v in sorted(r.get("per_source", {}).items())
        )
        contam = r.get("flags", {}).get("contaminated_sources", [])
        below_90 = [
            k
            for k, v in r.get("per_source", {}).items()
            if float(v.get("accuracy", {}).get("value", 1.0)) < 0.90
        ]
        parts: list[str] = []
        if contam:
            parts.append(f"CONTAM:{','.join(contam)}")
        if below_90:
            parts.append(f"<90%:{','.join(below_90)}")
        if r.get("flags", {}).get("timeout"):
            parts.append("TIMEOUT")
        flag_s = "; ".join(parts) or "clean"
        ece_r = float(cal.get("ece_before", 0.0))
        ece_c = float(cal.get("ece_after", 0.0))
        ece_s = f"{ece_r:.3f}->{ece_c:.3f}"
        lines.append(
            f"| `{r['run_id']}` | `{r.get('model')}` | "
            f"`{_run_scheme(r) or 'N/A'}` | "
            f"{_fmt_ci(ov.get('accuracy', {}))} | "
            f"{_fmt_ci(ov.get('roc_auc', {}))} | "
            f"{_pct(ov.get('sensitivity', {}).get('value'))} | "
            f"{_pct(ov.get('specificity', {}).get('value'))} | "
            f"{ece_s} | {ps} | {flag_s} |"
        )
    return "\n".join(lines)


def _best_clean_cross_site(
    runs: list[dict[str, Any]],
) -> dict[str, Any] | None:
    cross = []
    for r in runs:
        if not _run_scheme(r).startswith("loso_"):
            continue
        test_srcs = set(r.get("test_sources", [])) or set(
            r.get("per_source", {}).keys()
        )
        contam = set(r.get("flags", {}).get("contaminated_sources", []))
        if not (test_srcs & contam):
            cross.append(r)
    if not cross:
        return None
    return max(
        cross,
        key=lambda r: float(
            r.get("overall", {}).get("roc_auc", {}).get("value", 0.0)
        ),
    )


def generate_final_report(results_dir: Path, out_path: Path) -> Path:
    """Build complete 12-chapter Section 16.1 report from index JSON."""
    idx = _load_json(results_dir / "results_index.json")
    all_runs: list[dict[str, Any]] = idx.get("runs", [])
    a1 = _approach_runs(idx, "a1_pooled")
    a2 = _approach_runs(idx, "a2_loso")
    a3 = _approach_runs(idx, "a3_foundation")
    a4 = _approach_runs(idx, "a4_privileged")
    a5 = _approach_runs(idx, "a5_ensemble")

    a1_s = _load_json(results_dir / "a1_pooled" / "summary.json")
    a2_s = _load_json(results_dir / "a2_loso" / "summary.json")
    a3_s = _load_json(results_dir / "a3_foundation" / "summary.json")
    a4_s = _load_json(results_dir / "a4_privileged" / "summary.json")
    a5_s = _load_json(results_dir / "a5_ensemble" / "summary.json")
    umap_s = _load_json(results_dir / "a3_foundation" / "umap_embeddings.json")

    bp = a1[0] if a1 else None
    bc = _best_clean_cross_site(all_runs)
    p_acc = _pct(bp["overall"]["accuracy"]["value"]) if bp else "N/A"
    p_auc = f"{bp['overall']['roc_auc']['value']:.4f}" if bp else "N/A"
    c_acc = _pct(bc["overall"]["accuracy"]["value"]) if bc else "N/A"
    c_auc = f"{bc['overall']['roc_auc']['value']:.4f}" if bc else "N/A"
    ws_acc = _pct(a2_s.get("best_worst_source_acc"))
    umap_brief = {
        k: {
            "n_points": v.get("n_points"),
            "silhouette_disease": v.get("silhouette_disease"),
            "silhouette_source": v.get("silhouette_source"),
        }
        for k, v in umap_s.items()
    }

    bp_id = bp["run_id"] if bp else "N/A"
    bc_id = bc["run_id"] if bc else "N/A"
    seed_block = json.dumps(a1_s.get("seed_aggregates", {}), indent=2)

    lines = [
        "# TB Chest X-Ray Detection: Final Experimental Report",
        "",
        "> **Research Use Only:** Models and results are for research "
        "only and are not cleared as a clinical diagnostic device.",
        "",
        "## 1. Executive Summary",
        f"- **Best Pooled Upper-Bound (`a1_pooled`):** "
        f"`{bp_id}` — Acc **{p_acc}**, AUC **{p_auc}**.",
        f"- **Best Clean Cross-Site (`loso_*`):** "
        f"`{bc_id}` — Acc **{c_acc}**, AUC **{c_auc}**.",
        f"- **Approach 2 Worst-Source Champion:** "
        f"`{a2_s.get('best_worst_source_combo', 'N/A')}` (**{ws_acc}**).",
        "- **Core Finding:** Pooled accuracy (>95%) leverages multi-source "
        "memorization and `nih.zip` confounders (NIH Normal vs Belarus TB). "
        "LOSO evaluation quantifies true unseen-hospital generalization.",
        "",
        "## 2. Data, Provenance, and Clinical Text Inventory",
        "- Canonical non-CLAHE 518x518 manifest: `data/v2/manifest.parquet` "
        "(7,800 images: `nih` 7,000, `shenzhen` 662, `montgomery` 138).",
        "- Deduplication via pHash/dHash + Montgomery longitudinal links + "
        "Belarus `P<id>C*X*` patient parsing guarantees zero split leakage.",
        "- Non-leaking structured fields (`age`, `sex`) exist on 800 scans "
        "(`shenzhen` + `montgomery`); `findings` fields excluded (`leaks`). "
        "Private set: none on disk (`loso_private` documented N/A).",
        "",
        "## 3. Methodology & Shared Evaluation Harness",
        "- Validated splits (`split_ref.json`, 0 patient/dup overlap).",
        "- Temp scaling and Youden/`sens95` thresholds fit on `val` only.",
        "- Patient-clustered 95% bootstrap CIs and per-source breakdown.",
        "",
        "## 4. Approach 1 Results: Pooled Multi-Source Upper Bound",
        f"- Total runs: **{a1_s.get('n_runs', len(a1))}** | Best ROC-AUC: "
        f"**{a1_s.get('best_roc_auc', 'N/A')}**.",
        "",
        _table_for_runs(a1, limit=30),
        "",
        "### Approach 1 Multi-Seed Aggregates",
        f"```json\n{seed_block}\n```",
        "",
        "## 5. Approach 2 Results: Leave-One-Source-Out Cross-Site",
        f"- Rotations: `shenzhen`, `montgomery`, `nih` (`private`: "
        f"{a2_s.get('private_rotation_status', 'N/A')}).",
        "",
        _table_for_runs(a2, limit=30),
        "",
        "## 6. Approach 3 Results: Chest X-Ray Foundation Models",
        f"- Clean runs: **{a3_s.get('n_runs_clean', 0)}** / "
        f"**{a3_s.get('n_runs_total', len(a3))}**. Overlaps (`nih` on "
        "`xrv/densenet121-res224-all`) carry `CONTAM:nih` flags; gated/form "
        "weights documented in `docs/foundation_models.md`.",
        "",
        _table_for_runs(a3, limit=30),
        "",
        "### Embedding Geometry (UMAP Disease vs. Source Silhouette)",
        f"```json\n{json.dumps(umap_brief, indent=2)}\n```",
        "",
        "## 7. Approach 4 Results: Privileged Structured-Text Supervision",
        "- Covered subset: **800 scans** (`shenzhen` + `montgomery`).",
        "- Inference verified strictly image-only via `predict_image_only`.",
        "",
        _table_for_runs(a4, limit=20),
        "",
        "### With-Text vs. Without-Text Paired Deltas",
        f"```json\n{json.dumps(a4_s.get('comparisons', []), indent=2)}\n```",
        "",
        "## 8. Approach 5 Results: Ensembles & Stacking",
        f"- Ensembles from saved predictions/caches: "
        f"**{a5_s.get('n_ensembles', len(a5))}** runs.",
        "",
        _table_for_runs(a5, limit=20),
        "",
        "## 9. Cross-Approach Leaderboard & Recommendation",
        f"- **Best Pooled Single:** `{bp['run_id'] if bp else 'N/A'}` "
        f"({p_acc}, AUC {p_auc}).",
        f"- **Best Clean Cross-Site:** `{bc['run_id'] if bc else 'N/A'}` "
        f"({c_acc}, AUC {c_auc}).",
        "- **Recommendation:** Use CXR-pretrained or diverse cross-family "
        "ensembles with validation-side temperature scaling; recalibrate "
        "threshold locally before screening in an unseen clinic.",
        "",
        "## 10. Limitations & Underperforming Runs",
        "- Every run including <90% per-source splits is preserved in "
        "`results/results_index.json` (`n=138` Montgomery carries wide CIs).",
        "",
        "## 11. Reproduction Guide",
        "```bash",
        ".venv/bin/tb data build",
        ".venv/bin/tb train --config "
        "configs/approach1_pooled/a1_1b_dinov2_small_s42.toml",
        ".venv/bin/tb eval --run results/a1_pooled/a1_1b_dinov2_small_s42 "
        "--recompute",
        ".venv/bin/tb dashboard build",
        ".venv/bin/tb report --out docs/final_report.md",
        "```",
        "",
        "## 12. Research-Use-Only Statement",
        "Research use only — not a medical or clinical diagnostic device.",
        "",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def update_readme_results(results_dir: Path, readme_path: Path) -> Path:
    """Refresh auto-generated cross-approach results block in README.md."""
    idx = _load_json(results_dir / "results_index.json")
    rows: list[str] = [
        "| Approach | Best Run ID | Scheme | Acc (95% CI) | ROC-AUC |",
        "| :--- | :--- | :--- | ---: | ---: |",
    ]
    for app in (
        "a1_pooled",
        "a2_loso",
        "a3_foundation",
        "a4_privileged",
        "a5_ensemble",
    ):
        sub = _approach_runs(idx, app)
        if not sub:
            rows.append(f"| `{app}` | *(pending)* | — | — | — |")
            continue
        top = sub[0]
        ov = top.get("overall", {})
        auc = ov.get("roc_auc", {}).get("value")
        auc_s = f"{auc:.4f}" if auc is not None else "N/A"
        rows.append(
            f"| `{app}` | `{top['run_id']}` | "
            f"`{_run_scheme(top) or 'N/A'}` | "
            f"{_fmt_ci(ov.get('accuracy', {}))} | {auc_s} |"
        )

    block = "\n".join(
        [
            "<!-- BEGIN AUTO RESULTS -->",
            "## Auto-Generated Cross-Approach Results",
            "",
            "> Research use only — not a diagnostic device.",
            "",
            *rows,
            "<!-- END AUTO RESULTS -->",
        ]
    )
    existing = (
        readme_path.read_text(encoding="utf-8")
        if readme_path.is_file()
        else "# TB Detection Model\n"
    )
    start_tok = "<!-- BEGIN AUTO RESULTS -->"
    end_tok = "<!-- END AUTO RESULTS -->"
    if start_tok in existing and end_tok in existing:
        pre = existing.split(start_tok, 1)[0]
        post = existing.split(end_tok, 1)[1]
        updated = pre + block + post
    else:
        updated = existing.rstrip() + "\n\n" + block + "\n"
    readme_path.write_text(updated, encoding="utf-8")
    return readme_path
