"""Phase 2/3 tests: configs, DANN/GroupDRO, partial unfreezing, CLI TOML."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from typer.testing import CliRunner

from tb_detection.approaches.a1_pooled.suite import (
    build_a1_summary,
    generate_a1_configs,
)
from tb_detection.approaches.a2_loso.suite import (
    build_a2_summary,
    generate_a2_configs,
)
from tb_detection.cli import app
from tb_detection.core.models.registry import build_model
from tb_detection.core.train.approach_runner import ExperimentConfig
from tb_detection.core.train.domain import DANNHelper, GroupDROState

RUNNER = CliRunner()


def _make_tiny_split(tmp_path: Path) -> Path:
    proc = tmp_path / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    splits_map: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for sp, n_imgs in (("train", 8), ("val", 4), ("test", 4)):
        for i in range(n_imgs):
            lbl = "TB" if i % 2 == 0 else "Normal"
            src = "shenzhen" if i % 2 == 0 else "nih"
            iid = f"{sp}_{i:02d}"
            rel = Path(sp) / lbl / f"img_{iid}.png"
            out_img = proc / rel
            out_img.parent.mkdir(parents=True, exist_ok=True)
            arr = np.full((64, 64), 180 if lbl == "TB" else 60, dtype=np.uint8)
            cv2.imwrite(str(out_img), arr)
            rows.append(
                {
                    "filename": str(rel),
                    "image_id": iid,
                    "label": lbl,
                    "split": sp,
                    "patient_id": f"pt_{iid}",
                    "split_group": f"pt_{iid}",
                    "source": src,
                    "hospital": src,
                }
            )
            splits_map[sp].append(f"pt_{iid}")
    manifest_p = proc / "manifest.csv"
    with manifest_p.open("w", encoding="utf-8", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    split_p = tmp_path / "split_ref.json"
    split_payload = {
        "scheme": "pooled",
        "seed": 42,
        "split_hash": "test1234",
        "manifest_path": str(manifest_p),
        "processed_dir": str(proc),
        "splits": splits_map,
        "validator": {
            "passed": True,
            "patient_overlap": 0,
            "duplicate_overlap": 0,
        },
    }
    split_p.write_text(json.dumps(split_payload), encoding="utf-8")
    return split_p


def test_generate_a1_a2_configs_and_parse(tmp_path: Path) -> None:
    a1_paths = generate_a1_configs(tmp_path / "a1")
    a2_paths = generate_a2_configs(tmp_path / "a2")
    assert len(a1_paths) >= 20
    assert len(a2_paths) >= 30
    cfg1 = ExperimentConfig.from_toml(a1_paths[0])
    cfg2 = ExperimentConfig.from_toml(a2_paths[0])
    assert cfg1.approach == "a1_pooled"
    assert cfg2.approach == "a2_loso"


def test_partial_unfreeze_and_domain_helpers() -> None:
    model_last2 = build_model(
        "resnet18",
        num_labels=2,
        freeze_backbone=False,
        train_top_k=2,
        pretrained=False,
    )
    model_full = build_model(
        "resnet18",
        num_labels=2,
        freeze_backbone=False,
        train_top_k=99,
        pretrained=False,
    )
    n_last2 = sum(
        p.numel() for p in model_last2.parameters() if p.requires_grad
    )
    n_full = sum(p.numel() for p in model_full.parameters() if p.requires_grad)
    assert 0 < n_last2 < n_full

    dann = DANNHelper(model_full, n_domains=2, device=torch.device("cpu"))
    assert dann.enabled
    x = torch.randn(4, 3, 64, 64, requires_grad=True)
    logits = model_full(pixel_values=x).logits
    loss = dann.domain_loss(torch.tensor([0, 1, 0, 1]), alpha=0.5)
    assert float(loss.item()) >= 0.0
    (logits.sum() + loss).backward()
    dann.close()

    dro = GroupDROState(n_groups=2, device=torch.device("cpu"))
    dl = dro.loss(
        logits.detach().requires_grad_(True),
        torch.tensor([0, 1, 0, 1]),
        torch.tensor([0, 1, 0, 1]),
    )
    assert float(dl.item()) >= 0.0


def test_cli_train_experiment_toml_end_to_end(tmp_path: Path) -> None:
    split_p = _make_tiny_split(tmp_path)
    results_dir = tmp_path / "results"
    toml_p = tmp_path / "exp_dann.toml"
    toml_p.write_text(
        "\n".join(
            [
                "[experiment]",
                'run_id = "smoke_dann_s42"',
                'approach = "a2_loso"',
                f'split_ref_path = "{split_p}"',
                f'results_root = "{results_dir}"',
                'model_name = "resnet18"',
                'domain_technique = "dann"',
                "epochs = 1",
                "batch_size = 4",
                "target_size = [64, 64]",
                "n_bootstrap = 20",
                "num_workers = 0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res = RUNNER.invoke(app, ["train", "--config", str(toml_p)])
    assert res.exit_code == 0, res.output
    run_dir = results_dir / "a2_loso" / "smoke_dann_s42"
    assert (run_dir / "metrics.json").is_file()
    assert (run_dir / "predictions.csv").is_file()
    assert (results_dir / "results_index.json").is_file()
    s1 = build_a1_summary(results_dir)
    s2 = build_a2_summary(results_dir)
    assert s1["n_runs"] == 0
    assert s2["best_worst_source_combo"] is not None
