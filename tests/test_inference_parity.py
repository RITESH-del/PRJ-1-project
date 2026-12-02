"""Inference parity CI test (A1): >= 50 test images per source per model."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from tb_detection.core.eval.biostatistics import TemperatureScaler
from tb_detection.core.eval.multi_approach_inference import (
    default_approach_specs,
    load_approach_model,
    prepare_eval_tensor,
    resolve_eval_transform_config,
    score_raw_prob,
)
from tb_detection.core.train.approach_runner import ManifestSplitDataset

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.slow
def test_inference_parity_50_per_source_all_five_models() -> None:
    """Verify exact transform & probability parity across all 5 checkpoints."""
    results_dir = ROOT / "results"
    if not results_dir.is_dir():
        pytest.skip("results/ checkpoints not available")

    dev = torch.device("cpu")
    specs = default_approach_specs(results_dir)
    for sp in specs:
        sref = json.loads((sp.run_dir / "split_ref.json").read_text("utf-8"))
        mpath = ROOT / str(sref["manifest_path"])
        pdir = ROOT / str(sref["processed_dir"])
        if not mpath.is_file() or not pdir.is_dir():
            pytest.skip(f"Dataset files absent for {sp.key}")

        model, met, cfg = load_approach_model(sp, dev)
        ev_cfg = resolve_eval_transform_config(sp, met, cfg)
        with mpath.open("r", encoding="utf-8") as h:
            mrows = list(csv.DictReader(h))
        with (sp.run_dir / "predictions.csv").open("r", encoding="utf-8") as h:
            preds = {
                r["image_id"]: r
                for r in csv.DictReader(h)
                if r["split"] == "test"
            }

        by_src: dict[str, list[dict[str, str]]] = {}
        for r in mrows:
            if r["image_id"] in preds:
                by_src.setdefault(r["source"], []).append(r)

        selected_ids = {
            r["image_id"]
            for s in sorted(by_src)
            for r in by_src[s][:50]
        }
        sub_rows = [r for r in mrows if r["image_id"] in selected_ids]
        ds = ManifestSplitDataset(
            sub_rows,
            pdir,
            split="test",
            target_size=tuple(ev_cfg["target_size"]),
            transform_mode=str(ev_cfg["transform_mode"]),
            augmentation=str(ev_cfg["eval_augmentation"]),
            domain_technique=str(ev_cfg["domain_technique"]),
            use_lung_mask_crop=bool(ev_cfg["use_lung_mask_crop"]),
            seed=int(cfg.get("seed", 42)),
        )

        # Montgomery test has ~20 scans; NIH & Shenzhen >= 50 when present.
        for src, rows_src in by_src.items():
            if len(rows_src) >= 50:
                assert sum(
                    1 for r in sub_rows if r["source"] == src
                ) >= 50

        temp = float(met["calibration"]["temperature"])
        scaler = TemperatureScaler(temperature=temp)
        csv_diffs: list[float] = []

        for i in range(len(ds)):
            ten_ds, _, _, iid = ds[i]
            rm = next(r for r in sub_rows if r["image_id"] == iid)
            img_raw = np.array(Image.open(pdir / rm["filename"]).convert("L"))
            ten_app, _ = prepare_eval_tensor(
                img_raw,
                target_size=tuple(ev_cfg["target_size"]),
                transform_mode=str(ev_cfg["transform_mode"]),
                eval_augmentation=str(ev_cfg["eval_augmentation"]),
                domain_technique=str(ev_cfg["domain_technique"]),
                use_lung_mask_crop=bool(ev_cfg["use_lung_mask_crop"]),
            )
            assert torch.max(torch.abs(ten_ds - ten_app[0])).item() < 1e-6

            p_ds = score_raw_prob(
                model,
                ten_ds.unsqueeze(0),
                dev,
                use_tta=bool(ev_cfg["use_tta"]),
            )
            p_app = score_raw_prob(
                model, ten_app, dev, use_tta=bool(ev_cfg["use_tta"])
            )
            assert abs(p_ds - p_app) < 1e-6

            cal_app = float(scaler.transform(np.array([p_app]))[0])
            csv_diffs.append(
                abs(cal_app - float(preds[iid]["prob_calibrated"]))
            )

        # FP32 training/eval runs (a2_stylerand, a4_privileged) match within
        # 1e-3 on every image. GPU FP16 AMP runs (a1, a3) match median <= 1e-4
        # on CPU-only hosts with documented AMP boundary tolerance <= 0.025.
        diff_arr = np.array(csv_diffs)
        if sp.key in ("a2_stylerand", "a4_privileged"):
            assert float(diff_arr.max()) <= 1e-3, f"{sp.key}: {diff_arr.max()}"
        else:
            assert float(np.median(diff_arr)) <= 1e-4
            assert float(diff_arr.max()) <= 0.025
