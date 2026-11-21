"""Tests for loading timm models, backbones, SimCLR weights, and REPL."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from typer.testing import CliRunner
import torch
import torch.nn as nn

from tb_detection_model.cli import app
from tb_detection_model.models.predict_model import load_trained_model
from tb_detection_model.models.train_model import (
    TimmClassifier,
    build_model,
    is_timm_model,
    load_flexible_backbone_state_dict,
)
from tb_detection_model.repl import (
    REPL_STYLE,
    CliCompleter,
    build_cli_completer,
    get_prompt_text,
)


def test_timm_classifier_build_and_forward() -> None:
    """Verify building and running a forward pass on a timm model."""
    assert is_timm_model("resnet18")
    assert is_timm_model("timm/resnet18")

    model = build_model(
        model_name="resnet18",
        num_labels=2,
        pretrained=False,
    )
    assert isinstance(model, TimmClassifier)
    assert model.model_name == "resnet18"

    x = torch.randn(2, 3, 224, 224)
    out_pixel = model(pixel_values=x)
    assert hasattr(out_pixel, "logits")
    assert out_pixel.logits.shape == (2, 2)

    out_images = model(images=x)
    assert out_images.logits.shape == (2, 2)


def test_timm_classifier_freeze_backbone() -> None:
    """Verify freeze_backbone freezes backbone while keeping head active."""
    model = TimmClassifier(
        model_name="resnet18",
        num_labels=2,
        pretrained=False,
        freeze_backbone=True,
    )
    clf = model.get_classifier()
    assert clf is not None
    assert isinstance(clf, nn.Module)

    for param in clf.parameters():
        assert param.requires_grad is True

    # Backbone weights should be frozen
    assert model.model.conv1.weight.requires_grad is False
    assert model.model.layer1[0].conv1.weight.requires_grad is False


def test_load_flexible_backbone_synthetic_simclr(tmp_path: Path) -> None:
    """Test loading synthetic SimCLR/SlimCLR checkpoint into classifier."""
    model = build_model("resnet18", num_labels=2, pretrained=False)
    target_dict = model.state_dict()

    target_conv1 = target_dict["model.conv1.weight"]
    target_l1 = target_dict["model.layer1.0.conv1.weight"]

    simclr_weights = {
        "encoder.conv1.weight": torch.randn_like(target_conv1),
        "module.encoder.layer1.0.conv1.weight": torch.randn_like(target_l1),
        "projection_head.0.weight": torch.randn(128, 512),
        "projection_head.0.bias": torch.randn(128),
        "projector.fc.weight": torch.randn(128, 128),
        "contrastive_head.weight": torch.randn(64, 128),
        "fc.weight": torch.randn(1000, 512),  # Shape mismatch for 2-class
    }
    ckpt_file = tmp_path / "simclr_checkpoint.pt"
    torch.save({"state_dict": simclr_weights}, ckpt_file)

    meta = load_flexible_backbone_state_dict(model, ckpt_file)

    assert meta["loaded_count"] >= 2
    assert "model.conv1.weight" in meta["loaded_keys"]
    assert "model.layer1.0.conv1.weight" in meta["loaded_keys"]

    assert any("projection_head" in k for k in meta["ignored_keys"])
    assert any("projector" in k for k in meta["ignored_keys"])
    assert any("contrastive_head" in k for k in meta["ignored_keys"])
    assert any("fc.weight" in k for k in meta["ignored_keys"])


def test_timm_save_and_load_trained_model(tmp_path: Path) -> None:
    """Test saving a TimmClassifier and loading via load_trained_model."""
    save_dir = tmp_path / "timm_model_dir"
    model = TimmClassifier(
        model_name="resnet18", num_labels=2, pretrained=False
    )
    model.save_pretrained(save_dir)

    assert (save_dir / "model.pt").is_file()
    assert (save_dir / "config.json").is_file()

    with open(save_dir / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    assert cfg["model_type"] == "timm"
    assert cfg["model_name"] == "resnet18"

    loaded = load_trained_model(save_dir)
    assert isinstance(loaded, TimmClassifier)
    dummy_input = torch.randn(1, 3, 224, 224)
    res = loaded(pixel_values=dummy_input)
    assert res.logits.shape == (1, 2)


def test_load_trained_model_from_checkpoint_file(tmp_path: Path) -> None:
    """Test loading a TimmClassifier from a standalone .pt checkpoint file."""
    model = TimmClassifier(
        model_name="resnet18", num_labels=2, pretrained=False
    )
    ckpt_path = tmp_path / "best_model.pt"
    torch.save(
        {
            "model_name": "resnet18",
            "model_state_dict": model.state_dict(),
            "epoch": 1,
            "val_loss": 0.5,
        },
        ckpt_path,
    )

    loaded = load_trained_model(ckpt_path)
    assert isinstance(loaded, TimmClassifier)
    dummy_input = torch.randn(1, 3, 224, 224)
    res = loaded(pixel_values=dummy_input)
    assert res.logits.shape == (1, 2)


def test_cli_pretrained_weights_flag(
    tmp_path: Path, monkeypatch
) -> None:
    """Test CLI train command with --pretrained-weights option."""
    weights_path = tmp_path / "backbone.pt"
    torch.save({"conv1.weight": torch.randn(64, 3, 7, 7)}, weights_path)

    mock_train = MagicMock(return_value=(MagicMock(), {"train_loss": [0.1]}))
    monkeypatch.setattr(
        "tb_detection_model.cli.train_model",
        mock_train,
    )

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "model",
            "train",
            "--pretrained-weights",
            str(weights_path),
            "--epochs",
            "1",
            "--no-evaluate-test",
        ],
    )
    assert result.exit_code == 0
    assert mock_train.called
    cfg_arg = mock_train.call_args[0][0]
    assert cfg_arg.pretrained_weights == weights_path


def test_repl_dynamic_multi_option_completer() -> None:
    """Test CliCompleter suggests options across multiple typed flags."""
    completer = build_cli_completer()
    assert isinstance(completer, CliCompleter)

    # After initial command
    doc1 = Document("train ", cursor_position=6)
    comps1 = [c.text for c in completer.get_completions(doc1, CompleteEvent())]
    assert "--epochs" in comps1
    assert "--pretrained-weights" in comps1
    assert "--init-weights" in comps1

    # After 1st option: train --epochs 5 (must continue suggesting!)
    doc2 = Document("train --epochs 5 ", cursor_position=17)
    comps2 = [c.text for c in completer.get_completions(doc2, CompleteEvent())]
    assert "--batch-size" in comps2
    assert "--pretrained-weights" in comps2
    assert "--epochs" not in comps2

    # With prefix after option
    doc3 = Document("train --epochs 5 --pre", cursor_position=22)
    comps3 = [c.text for c in completer.get_completions(doc3, CompleteEvent())]
    assert comps3 == ["--pretrained-weights"]

    # After 2nd option: train --epochs 5 --batch-size 32
    doc4 = Document(
        "train --epochs 5 --batch-size 32 ", cursor_position=33
    )
    comps4 = [c.text for c in completer.get_completions(doc4, CompleteEvent())]
    assert "--lr" in comps4
    assert "--pretrained-weights" in comps4
    assert "--epochs" not in comps4
    assert "--batch-size" not in comps4

    # Choice completion for --device
    doc5 = Document("train --device ", cursor_position=15)
    comps5 = [c.text for c in completer.get_completions(doc5, CompleteEvent())]
    assert "auto" in comps5
    assert "cuda" in comps5
    assert "cpu" in comps5


def test_repl_prompt_styling() -> None:
    """Verify prompt formatting and completion menu styling."""
    prompt_html = get_prompt_text()
    assert "tb-model" in prompt_html.value
    assert "ansibrightcyan" in prompt_html.value
    assert "ansiyellow" in prompt_html.value

    # Verify completion menu styles are defined
    rules = dict(REPL_STYLE.style_rules)
    assert any("completion-menu.completion" in k for k in rules)
    assert any("completion-menu.completion.current" in k for k in rules)
