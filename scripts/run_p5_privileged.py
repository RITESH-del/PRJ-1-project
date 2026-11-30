"""Phase 5 runner: Approach 4 privileged demographic text supervision suite."""

from __future__ import annotations

from pathlib import Path

from tb_detection.approaches.a4_privileged.suite import (
    PrivilegedConfig,
    build_a4_summary,
    run_privileged_experiment,
)
from tb_detection.core.tracking.registry import build_results_index


def main() -> None:
    results = Path("results")
    splits = (
        ("pooled", Path("data/v2/splits_a4/pooled_s42/split_ref.json")),
        (
            "loso_shenzhen",
            Path("data/v2/splits_a4/loso_shenzhen_s42/split_ref.json"),
        ),
        (
            "loso_montgomery",
            Path("data/v2/splits_a4/loso_montgomery_s42/split_ref.json"),
        ),
    )

    jobs: list[PrivilegedConfig] = []
    for sp_name, sp_path in splits:
        jobs.append(
            PrivilegedConfig(
                run_id=f"a4_{sp_name}_notext_s42",
                split_ref_path=sp_path,
                align_weight=0.0,
            )
        )
        jobs.append(
            PrivilegedConfig(
                run_id=f"a4_{sp_name}_text_w05_s42",
                split_ref_path=sp_path,
                align_weight=0.5,
            )
        )

    # Alignment weight & field-subset / dropout ablations on loso_shenzhen
    sz_sp = splits[1][1]
    for w, tag in ((0.1, "w01"), (1.0, "w10")):
        jobs.append(
            PrivilegedConfig(
                run_id=f"a4_loso_shenzhen_text_{tag}_s42",
                split_ref_path=sz_sp,
                align_weight=w,
            )
        )
    jobs.append(
        PrivilegedConfig(
            run_id="a4_loso_shenzhen_sexonly_s42",
            split_ref_path=sz_sp,
            align_weight=0.5,
            field_subset="sex_only",
        )
    )
    jobs.append(
        PrivilegedConfig(
            run_id="a4_loso_shenzhen_dropout025_s42",
            split_ref_path=sz_sp,
            align_weight=0.5,
            text_dropout=0.25,
        )
    )
    jobs.append(
        PrivilegedConfig(
            run_id="a4_loso_shenzhen_unfreezetext_s42",
            split_ref_path=sz_sp,
            align_weight=0.5,
            freeze_text=False,
        )
    )

    for cfg in jobs:
        if (results / "a4_privileged" / cfg.run_id / "metrics.json").is_file():
            continue
        run_privileged_experiment(cfg)

    build_a4_summary(results)
    build_results_index(results)


if __name__ == "__main__":
    main()
