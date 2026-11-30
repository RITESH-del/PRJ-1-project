"""Backbone registry, wrappers, and checkpoint loading utilities."""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import timm
import torch
import torch.nn as nn
import torchvision.models as tv_models
import torchxrayvision as xrv
import transformers
from transformers import AutoModelForImageClassification

LOGGER = logging.getLogger(__name__)

LABEL_TO_ID: dict[str, int] = {"Normal": 0, "TB": 1}
ID_TO_LABEL: dict[int, str] = {0: "Normal", 1: "TB"}


class DenseNet121Classifier(nn.Module):
    """DenseNet121 baseline wrapper adhering to classification contract."""

    def __init__(
        self,
        num_labels: int = 2,
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        weights = tv_models.DenseNet121_Weights.DEFAULT if pretrained else None
        self.densenet = tv_models.densenet121(weights=weights)
        in_features = self.densenet.classifier.in_features
        self.densenet.classifier = nn.Linear(in_features, num_labels)
        self.classifier = self.densenet.classifier

        if freeze_backbone:
            for param in self.densenet.features.parameters():
                param.requires_grad = False

    def forward(
        self,
        pixel_values: torch.Tensor | None = None,
        images: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> SimpleNamespace:
        x = pixel_values if pixel_values is not None else images
        if x is None:
            raise ValueError(
                "Forward pass requires pixel_values or images tensor"
            )
        logits = self.densenet(x)
        return SimpleNamespace(logits=logits)

    def save_pretrained(self, save_directory: Path | str) -> None:
        """Save model weights and configuration to directory."""
        save_path = Path(save_directory)
        save_path.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), save_path / "model.pt")
        config_data = {
            "model_type": "densenet121",
            "model_name": "densenet121",
            "num_labels": 2,
            "id2label": ID_TO_LABEL,
            "label2id": LABEL_TO_ID,
        }
        with open(save_path / "config.json", "w", encoding="utf-8") as f:
            json.dump(config_data, f, indent=2)


class TorchXRayVisionClassifier(nn.Module):
    """TorchXRayVision chest-X-ray pretrained DenseNet wrapper."""

    def __init__(
        self,
        weights_name: str = "densenet121-res224-all",
        num_labels: int = 2,
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        clean = weights_name.removeprefix("xrv/").removeprefix("xrv:")
        if clean in {"xrv", "densenet121"}:
            clean = "densenet121-res224-all"
        self.weights_name = clean
        self.num_labels = num_labels
        self.backbone = xrv.models.DenseNet(
            weights=clean if pretrained else None
        )
        self.backbone.op_threshs = None
        if hasattr(self.backbone, "apply_sigmoid"):
            self.backbone.apply_sigmoid = False
        in_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Linear(in_features, num_labels)
        self.classifier = self.backbone.classifier
        if freeze_backbone:
            self.freeze_backbone()

    def get_classifier(self) -> nn.Module:
        """Return classification head."""
        return self.classifier

    def freeze_backbone(self) -> None:
        """Freeze backbone parameters, leaving classifier head trainable."""
        for name, param in self.backbone.named_parameters():
            if not name.startswith("classifier."):
                param.requires_grad = False

    def forward(
        self,
        pixel_values: torch.Tensor | None = None,
        images: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> SimpleNamespace:
        x = pixel_values if pixel_values is not None else images
        if x is None:
            raise ValueError(
                "Forward pass requires pixel_values or images tensor"
            )
        if x.ndim == 4 and x.shape[1] == 3:
            x = x[:, :1, :, :]
        logits = self.backbone(x)
        return SimpleNamespace(logits=logits)

    def save_pretrained(self, save_directory: Path | str) -> None:
        """Save model weights and configuration to directory."""
        save_path = Path(save_directory)
        save_path.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), save_path / "model.pt")
        config_data = {
            "model_type": "xrv",
            "model_name": f"xrv/{self.weights_name}",
            "num_labels": self.num_labels,
            "id2label": ID_TO_LABEL,
            "label2id": LABEL_TO_ID,
        }
        with open(save_path / "config.json", "w", encoding="utf-8") as f:
            json.dump(config_data, f, indent=2)


class TimmClassifier(nn.Module):
    """Timm model wrapper adhering to classification contract."""

    def __init__(
        self,
        model_name: str = "resnet18",
        num_labels: int = 2,
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.model_name = model_name.removeprefix("timm/").removeprefix(
            "timm:"
        )
        self.num_labels = num_labels
        self.model = timm.create_model(
            self.model_name,
            pretrained=pretrained,
            num_classes=num_labels,
        )
        if freeze_backbone:
            self.freeze_backbone()

    def get_classifier(self) -> nn.Module | nn.Parameter | None:
        """Return classification head module or parameter if present."""
        if hasattr(self.model, "get_classifier"):
            fn = getattr(self.model, "get_classifier")
            clf: nn.Module | nn.Parameter | None = fn()
            return clf
        return getattr(self.model, "classifier", None)

    def freeze_backbone(self) -> None:
        """Freeze all parameters except classifier head."""
        classifier = self.get_classifier()
        head_params: set[nn.Parameter] = set()
        if isinstance(classifier, nn.Module):
            head_params.update(classifier.parameters())
        elif isinstance(classifier, nn.Parameter):
            head_params.add(classifier)

        for param in self.model.parameters():
            if param not in head_params:
                param.requires_grad = False

    def forward(
        self,
        pixel_values: torch.Tensor | None = None,
        images: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> SimpleNamespace:
        x = pixel_values if pixel_values is not None else images
        if x is None:
            raise ValueError(
                "Forward pass requires pixel_values or images tensor"
            )
        logits = self.model(x)
        return SimpleNamespace(logits=logits)

    def save_pretrained(self, save_directory: Path | str) -> None:
        """Save model weights and configuration to directory."""
        save_path = Path(save_directory)
        save_path.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), save_path / "model.pt")
        config_data = {
            "model_type": "timm",
            "model_name": self.model_name,
            "num_labels": self.num_labels,
            "id2label": ID_TO_LABEL,
            "label2id": LABEL_TO_ID,
        }
        with open(save_path / "config.json", "w", encoding="utf-8") as f:
            json.dump(config_data, f, indent=2)


def is_xrv_model(model_name: str) -> bool:
    """Check if model name requests a TorchXRayVision backbone."""
    lower = model_name.strip().lower()
    return (
        lower.startswith("xrv/")
        or lower.startswith("xrv:")
        or ("torchxrayvision" in lower)
    )


def is_openclip_model(model_name: str) -> bool:
    """Check if model name indicates an OpenCLIP/BiomedCLIP backbone."""
    from tb_detection.core.models.vlm import is_openclip_model as _is_oc

    return _is_oc(model_name)


def is_densenet_model(model_name: str) -> bool:
    """Check if model name indicates a DenseNet121 architecture."""
    if is_xrv_model(model_name):
        return False
    name = model_name.lower()
    return (
        "densenet121" in name or "densenet-121" in name or "densenet" in name
    )


def is_timm_model(model_name: str) -> bool:
    """Check if model name indicates a timm registry model."""
    if is_xrv_model(model_name):
        return False
    clean = model_name.removeprefix("timm/").removeprefix("timm:")
    return bool(timm.is_model(clean))


def _unwrap_state_dict(checkpoint: Any) -> dict[str, Any]:
    state_dict = checkpoint
    wrapper_keys = (
        "state_dict",
        "model_state_dict",
        "model",
        "net",
        "encoder",
    )
    while isinstance(state_dict, dict):
        unwrapped = False
        for key in wrapper_keys:
            if key in state_dict and isinstance(state_dict[key], dict):
                if any(
                    isinstance(v, torch.Tensor)
                    for v in state_dict[key].values()
                ):
                    state_dict = state_dict[key]
                    unwrapped = True
                    break
        if not unwrapped:
            break
    return state_dict if isinstance(state_dict, dict) else {}


def _clean_state_dict_key(raw_k: str) -> str:
    prefixes = (
        "module.",
        "encoder.",
        "backbone.",
        "model.",
        "online_network.",
    )
    clean_k = raw_k
    stripped = True
    while stripped:
        stripped = False
        for p in prefixes:
            if clean_k.startswith(p):
                clean_k = clean_k[len(p) :]
                stripped = True
                break
    return clean_k


def _match_target_key(
    clean_k: str, raw_k: str, target_dict: dict[str, torch.Tensor]
) -> str | None:
    candidates = (
        clean_k,
        f"model.{clean_k}",
        f"backbone.{clean_k}",
        f"densenet.{clean_k}",
        raw_k,
    )
    for cand in candidates:
        if cand in target_dict:
            return cand
    return None


def load_flexible_backbone_state_dict(
    model: nn.Module, weights_path: Path | str
) -> dict[str, Any]:
    """Load pretrained backbone weights into classification model."""
    path = Path(weights_path)
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    state_dict = _unwrap_state_dict(checkpoint)
    discard_terms = (
        "projection_head",
        "projector",
        "contrastive_head",
        "prototypes",
    )
    target_dict = model.state_dict()
    loaded: dict[str, torch.Tensor] = {}
    ignored: list[tuple[str, str]] = []

    for raw_k, tensor in state_dict.items():
        if not isinstance(tensor, torch.Tensor):
            continue
        if any(term in raw_k for term in discard_terms):
            ignored.append((raw_k, "discarded_projection_head"))
            continue

        clean_k = _clean_state_dict_key(raw_k)
        matched = _match_target_key(clean_k, raw_k, target_dict)

        if matched is None:
            ignored.append((raw_k, "not_in_target_model"))
        elif target_dict[matched].shape != tensor.shape:
            msg = (
                f"shape_mismatch: {tensor.shape} vs "
                f"{target_dict[matched].shape}"
            )
            ignored.append((raw_k, msg))
        else:
            loaded[matched] = tensor

    model.load_state_dict(loaded, strict=False)
    LOGGER.info(
        "Loaded %d backbone weights from %s into %s (%d ignored)",
        len(loaded),
        path.name,
        type(model).__name__,
        len(ignored),
    )
    return {
        "loaded_count": len(loaded),
        "loaded_keys": list(loaded.keys()),
        "ignored_count": len(ignored),
        "ignored_keys": [item[0] for item in ignored],
        "ignored_details": ignored,
        "total_target_keys": len(target_dict),
    }


def _configure_dinov2_unfreezing(
    model: nn.Module, train_top_k: int, freeze_backbone: bool
) -> None:
    if freeze_backbone or train_top_k <= 0:
        for name, param in model.named_parameters():
            param.requires_grad = "classifier" in name
        return
    if train_top_k >= 99:
        for param in model.parameters():
            param.requires_grad = True
        return

    num_layers = 12
    if hasattr(model, "dinov2") and hasattr(model.dinov2, "encoder"):
        encoder: Any = model.dinov2.encoder
        num_layers = len(encoder.layer)
    start_idx = max(0, num_layers - train_top_k)
    unfreeze_prefixes = tuple(
        f"dinov2.encoder.layer.{idx}." for idx in range(start_idx, num_layers)
    )
    for name, param in model.named_parameters():
        is_target = (
            "classifier" in name
            or "dinov2.layernorm" in name
            or any(name.startswith(p) for p in unfreeze_prefixes)
        )
        param.requires_grad = is_target


_BLOCK_PATTERNS = (
    re.compile(r"^((?:model\.)?(?:stages|layers)\.(\d+)\.blocks\.(\d+)\.)"),
    re.compile(
        r"^((?:backbone\.)?features\.denseblock(\d+)\.denselayer(\d+)\.)"
    ),
    re.compile(r"^((?:model\.)?layer(\d+)\.(\d+)\.)"),
)


def _configure_generic_unfreezing(
    model: nn.Module, train_top_k: int, freeze_backbone: bool
) -> None:
    """Freeze backbone except head and top-K blocks for CNN/Swin models."""
    if freeze_backbone or train_top_k >= 99:
        return
    if train_top_k <= 0:
        if hasattr(model, "freeze_backbone"):
            model.freeze_backbone()  # type: ignore[operator]
        return

    blocks: list[tuple[tuple[int, int], str]] = []
    seen: set[str] = set()
    for name, _ in model.named_parameters():
        for pat in _BLOCK_PATTERNS:
            match = pat.match(name)
            if match:
                prefix = match.group(1)
                if prefix not in seen:
                    seen.add(prefix)
                    blocks.append(
                        ((int(match.group(2)), int(match.group(3))), prefix)
                    )
                break

    if not blocks:
        return
    blocks.sort(key=lambda item: item[0])
    keep = tuple(p for _, p in blocks[-train_top_k:])
    head_keys = (
        "classifier.",
        "head.",
        "model.head.",
        "model.norm.",
        "norm5.",
    )
    for name, param in model.named_parameters():
        param.requires_grad = any(
            k in name for k in head_keys
        ) or name.startswith(keep)


def build_model(
    model_name: str = "facebook/dinov2-small",
    num_labels: int = 2,
    freeze_backbone: bool = False,
    train_top_k: int = 2,
    pretrained_weights: Path | str | None = None,
    pretrained: bool = True,
) -> nn.Module:
    """Build and initialize classification model from registry."""
    has_custom = pretrained_weights is not None
    use_default = pretrained and not has_custom

    if is_xrv_model(model_name):
        model: nn.Module = TorchXRayVisionClassifier(
            weights_name=model_name,
            num_labels=num_labels,
            pretrained=use_default,
            freeze_backbone=freeze_backbone,
        )
        _configure_generic_unfreezing(model, train_top_k, freeze_backbone)
    elif is_densenet_model(model_name):
        model = DenseNet121Classifier(
            num_labels=num_labels,
            pretrained=use_default,
            freeze_backbone=freeze_backbone,
        )
        _configure_generic_unfreezing(model, train_top_k, freeze_backbone)
    elif is_timm_model(model_name):
        model = TimmClassifier(
            model_name=model_name,
            num_labels=num_labels,
            pretrained=use_default,
            freeze_backbone=freeze_backbone,
        )
        _configure_generic_unfreezing(model, train_top_k, freeze_backbone)
    elif is_openclip_model(model_name):
        from tb_detection.core.models.vlm import OpenCLIPClassifier

        model = OpenCLIPClassifier(
            model_name=model_name,
            num_labels=num_labels,
            freeze_backbone=freeze_backbone,
            train_top_k=train_top_k,
        )
    else:
        model = AutoModelForImageClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            id2label=ID_TO_LABEL,
            label2id=LABEL_TO_ID,
        )
        _configure_dinov2_unfreezing(model, train_top_k, freeze_backbone)

    if pretrained_weights is not None:
        load_flexible_backbone_state_dict(model, pretrained_weights)
        if freeze_backbone and hasattr(model, "freeze_backbone"):
            model.freeze_backbone()  # type: ignore[operator]

    return model


def is_hf_identifier(identifier: str) -> bool:
    """Check whether a string matches a Hugging Face repo identifier."""
    cleaned = identifier.strip()
    if cleaned.startswith("hf:"):
        return True
    return "/" in cleaned and not Path(cleaned).exists()


def load_from_huggingface(
    repo_id: str,
    device: torch.device | None = None,
    num_labels: int = 2,
    token: str | None = None,
    revision: str | None = None,
) -> nn.Module:
    """Load an image classification model directly from Hugging Face Hub."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clean_repo = repo_id.removeprefix("hf:").strip()
    auth_token = token or os.environ.get("HF_TOKEN")
    transformers.logging.set_verbosity_error()

    try:
        model = AutoModelForImageClassification.from_pretrained(
            clean_repo,
            num_labels=num_labels,
            id2label=ID_TO_LABEL,
            label2id=LABEL_TO_ID,
            ignore_mismatched_sizes=True,
            token=auth_token,
            revision=revision,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load model from Hugging Face repository "
            f"'{clean_repo}': {exc}"
        ) from exc

    model.to(device)
    model.eval()
    return model


def pull_model_from_huggingface(
    repo_id: str,
    output_dir: Path | str,
    token: str | None = None,
    revision: str | None = None,
) -> Path:
    """Download and save a model from Hugging Face Hub to a directory."""
    clean_repo = repo_id.removeprefix("hf:").strip()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    auth_token = token or os.environ.get("HF_TOKEN")

    model = AutoModelForImageClassification.from_pretrained(
        clean_repo,
        num_labels=2,
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
        ignore_mismatched_sizes=True,
        token=auth_token,
        revision=revision,
    )
    model.save_pretrained(out_path)

    try:
        from transformers import AutoImageProcessor

        processor = AutoImageProcessor.from_pretrained(
            clean_repo,
            token=auth_token,
            revision=revision,
        )
        processor.save_pretrained(out_path)
    except Exception as exc:
        LOGGER.debug("Skipping AutoImageProcessor download: %s", exc)

    return out_path


def _inspect_directory_config(path: Path) -> tuple[str, str]:
    config_file = path / "config.json"
    if not config_file.exists():
        return "", ""
    try:
        with open(config_file, encoding="utf-8") as f:
            cfg = json.load(f)
        return str(cfg.get("model_type", "")), str(cfg.get("model_name", ""))
    except Exception as exc:
        LOGGER.warning("Could not read config.json in %s: %s", path, exc)
        return "", ""


def _load_from_file(
    path: Path,
    model_name: str,
    device: torch.device,
) -> nn.Module:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    target_name = model_name
    if isinstance(checkpoint, dict) and "model_name" in checkpoint:
        target_name = str(checkpoint["model_name"])
    else:
        _, cfg_name = _inspect_directory_config(path.parent)
        if cfg_name:
            target_name = cfg_name

    model = build_model(target_name, num_labels=2, pretrained=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict)
    model.to(device)
    return model


def _load_from_directory(
    path: Path,
    model_name: str,
    device: torch.device,
) -> nn.Module:
    model_type, cfg_name = _inspect_directory_config(path)
    target_name = cfg_name or model_name

    for ckpt_name in ("best_model.pt", "final_model.pt", "model.pt"):
        candidate = path / ckpt_name
        if candidate.is_file():
            return _load_from_file(candidate, target_name, device)

    if is_xrv_model(target_name) or model_type == "xrv":
        return build_model(target_name, num_labels=2, pretrained=False)
    if is_densenet_model(target_name) or model_type == "densenet121":
        return build_model("densenet121", num_labels=2, pretrained=False)
    if is_timm_model(target_name) or model_type == "timm":
        return build_model(target_name, num_labels=2, pretrained=False)

    return AutoModelForImageClassification.from_pretrained(
        path,
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )


def load_trained_model(
    model_path_or_dir: Path | str | None = None,
    model_name: str = "facebook/dinov2-small",
    device: torch.device | None = None,
    hf_model: str | None = None,
    hf_token: str | None = None,
    revision: str | None = None,
) -> nn.Module:
    """Load model weights from checkpoint, directory, or Hugging Face."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transformers.logging.set_verbosity_error()

    if hf_model:
        return load_from_huggingface(
            hf_model,
            device=device,
            token=hf_token,
            revision=revision,
        )

    if model_path_or_dir is None:
        if is_timm_model(model_name) or is_xrv_model(model_name):
            model = build_model(model_name, num_labels=2, pretrained=True)
            model.to(device)
            model.eval()
            return model
        raise ValueError("Either model_path or hf_model must be specified.")

    path_str = str(model_path_or_dir)
    if is_hf_identifier(path_str):
        return load_from_huggingface(
            path_str,
            device=device,
            token=hf_token,
            revision=revision,
        )

    path = Path(model_path_or_dir)
    if path.is_dir():
        model = _load_from_directory(path, model_name, device)
    elif path.is_file():
        model = _load_from_file(path, model_name, device)
    elif is_timm_model(path_str) or is_xrv_model(path_str):
        model = build_model(path_str, num_labels=2, pretrained=True)
    else:
        raise FileNotFoundError(f"Model checkpoint not found: {path}")

    model.to(device)
    model.eval()
    return model
