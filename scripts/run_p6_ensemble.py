"""Phase 6 runner: build E1-E6 ensembles from saved predictions and caches."""

from __future__ import annotations

from pathlib import Path

from tb_detection.approaches.a5_ensemble.suite import run_a5_suite
from tb_detection.core.tracking.registry import build_results_index


def _existing(candidates: list[Path]) -> list[Path]:
    return [p for p in candidates if (p / "predictions.csv").is_file()]


def _best_for_prefix(
    folder: Path, prefix_tokens: tuple[str, ...]
) -> Path | None:
    if not folder.is_dir():
        return None
    for d in sorted(folder.iterdir()):
        if (
            d.is_dir()
            and (d / "predictions.csv").is_file()
            and all(tok in d.name for tok in prefix_tokens)
        ):
            return d
    return None


def main() -> None:
    results = Path("results")
    a1 = results / "a1_pooled"
    a2 = results / "a2_loso"
    a3 = results / "a3_foundation"
    cache_dir = a3 / "_cache"

    # Clean foundation caches (no nih-contaminated xrv_all in E5!)
    caches = [
        p
        for p in (
            cache_dir / "xrv_chex.npz",
            cache_dir / "biomedclip.npz",
            cache_dir / "dinov2s.npz",
        )
        if p.is_file()
    ]

    pooled_fams = _existing(
        [
            a1 / "a1_1a_xrv_densenet121_s42",
            a1 / "a1_dinov2_small_best_s42",
            a1 / "a1_convnext_tiny_best_s42",
            a1 / "a1_1f_swin_tiny_s42",
            a3 / "a3_biomedclip_pooled_full_s42",
            a3 / "a3_xrv_chex_pooled_full_s42",
            a3 / "a3_biomedclip_pooled_linprobe_s42",
        ]
    )
    split_specs: list[tuple[str, Path, list[Path], list[Path]]] = [
        (
            "pooled",
            Path("data/v2/splits/pooled_s42/split_ref.json"),
            pooled_fams,
            [],
        )
    ]

    for rot in ("shenzhen", "montgomery", "nih"):
        sp = Path(f"data/v2/splits/loso_{rot}_s42/split_ref.json")
        fam_candidates = [
            a2 / f"a2_{rot}_dinov2s_baseline_s42",
            a2 / f"a2_{rot}_convnextt_baseline_s42",
            a3 / f"a3_xrv_chex_loso_{rot}_full_s42",
            a3 / f"a3_xrv_pc_loso_{rot}_full_s42",
            a3 / f"a3_biomedclip_loso_{rot}_full_s42",
            a3 / f"a3_xrv_chex_loso_{rot}_linprobe_s42",
            a3 / f"a3_biomedclip_loso_{rot}_linprobe_s42",
        ]
        if rot != "nih":
            fam_candidates.append(a2 / f"a2_{rot}_xrv_dn121_baseline_s42")
        tech_candidates: list[Path] = []
        base_tag = "dinov2s" if rot == "nih" else "xrv_dn121"
        for tech in (
            "baseline",
            "clahe_scanner",
            "intensity_std",
            "dann",
            "group_dro",
            "style_rand",
            "bn_adapt",
            "linear_probe",
        ):
            match = _best_for_prefix(a2, (f"a2_{rot}_{base_tag}_{tech}",))
            if match is not None:
                tech_candidates.append(match)
        split_specs.append(
            (
                f"loso_{rot}",
                sp,
                _existing(fam_candidates),
                _existing(tech_candidates),
            )
        )

    run_a5_suite(results, split_specs, caches)
    build_results_index(results)


if __name__ == "__main__":
    main()
