"""Vision-language (BiomedCLIP / OpenCLIP) wrappers for Approach 3 and 4."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F

CLIP_MEAN: tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD: tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)

OPENCLIP_SPECS: dict[str, tuple[str, str | None]] = {
    "biomedclip": (
        "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        None,
    ),
    "openclip/biomedclip": (
        "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        None,
    ),
    "clip": ("ViT-B-32", "openai"),
    "openclip/clip": ("ViT-B-32", "openai"),
    "openclip/vit-b-32": ("ViT-B-32", "openai"),
}

_CLIP_BLOCK_RE = re.compile(
    r"^(?:clip_model\.)?visual\.(?:trunk\.blocks|transformer\.resblocks)"
    r"\.(\d+)\."
)


def is_openclip_model(model_name: str) -> bool:
    """Return True if identifier selects a supported OpenCLIP/BiomedCLIP."""
    clean = model_name.strip().lower()
    return clean in OPENCLIP_SPECS or clean.startswith("hf-hub:")


def resolve_openclip_spec(model_name: str) -> tuple[str, str | None]:
    """Map alias to ``(model_id, pretrained_tag)``."""
    clean = model_name.strip()
    lower = clean.lower()
    if lower in OPENCLIP_SPECS:
        return OPENCLIP_SPECS[lower]
    return clean, None


def _infer_embed_dim(clip_model: nn.Module) -> int:
    visual = getattr(clip_model, "visual", None)
    for attr in ("output_dim", "embed_dim"):
        val = getattr(visual, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    proj = getattr(visual, "proj", None)
    if isinstance(proj, torch.Tensor) and proj.ndim == 2:
        return int(proj.shape[1])
    with torch.no_grad():
        dummy = torch.zeros(1, 3, 224, 224)
        out = clip_model.encode_image(dummy)  # type: ignore[operator]
        return int(out.shape[-1])


class OpenCLIPClassifier(nn.Module):
    """OpenCLIP/BiomedCLIP encoder with linear head and text encoding."""

    def __init__(
        self,
        model_name: str = "biomedclip",
        num_labels: int = 2,
        freeze_backbone: bool = False,
        train_top_k: int = 2,
    ) -> None:
        super().__init__()
        clip_id, pretrained = resolve_openclip_spec(model_name)
        self.model_alias = model_name
        self.clip_id = clip_id
        self.pretrained_tag = pretrained
        if pretrained is not None:
            clip_m, _, _ = open_clip.create_model_and_transforms(
                clip_id, pretrained=pretrained
            )
        else:
            clip_m, _, _ = open_clip.create_model_and_transforms(clip_id)
        self.clip_model: nn.Module = clip_m
        self.tokenizer = open_clip.get_tokenizer(clip_id)
        self.embed_dim = _infer_embed_dim(self.clip_model)
        self.classifier = nn.Linear(self.embed_dim, num_labels)

        if freeze_backbone or train_top_k <= 0:
            self.freeze_backbone()
        elif train_top_k < 99:
            self.unfreeze_top_blocks(train_top_k)

    def get_classifier(self) -> nn.Linear:
        """Return linear head module."""
        return self.classifier

    def freeze_backbone(self) -> None:
        """Freeze vision/text towers, leaving only classifier trainable."""
        for param in self.clip_model.parameters():
            param.requires_grad = False
        for param in self.classifier.parameters():
            param.requires_grad = True

    def unfreeze_top_blocks(self, top_k: int) -> None:
        """Unfreeze classifier head plus top-K visual transformer blocks."""
        self.freeze_backbone()
        indices: set[int] = set()
        for name, _ in self.clip_model.named_parameters():
            m = _CLIP_BLOCK_RE.match(name)
            if m:
                indices.add(int(m.group(1)))
        if not indices:
            return
        max_idx = max(indices)
        cutoff = max(0, max_idx + 1 - top_k)
        for name, param in self.clip_model.named_parameters():
            m = _CLIP_BLOCK_RE.match(name)
            if (m and int(m.group(1)) >= cutoff) or any(
                k in name
                for k in ("visual.head", "visual.trunk.norm", "ln_post")
            ):
                param.requires_grad = True

    def encode_image_features(
        self, pixel_values: torch.Tensor
    ) -> torch.Tensor:
        """Extract L2-normalized image features of shape ``(B, D)``."""
        enc_img = getattr(self.clip_model, "encode_image")
        feats: torch.Tensor = enc_img(pixel_values)
        return F.normalize(feats.float(), dim=-1)

    @torch.no_grad()
    def encode_text_prompts(
        self, prompts: list[str], device: torch.device | None = None
    ) -> torch.Tensor:
        """Tokenize and L2-normalize text prompt embeddings ``(P, D)``."""
        dev = device or next(self.parameters()).device
        tokens = self.tokenizer(prompts).to(dev)
        enc_txt = getattr(self.clip_model, "encode_text")
        feats: torch.Tensor = enc_txt(tokens)
        return F.normalize(feats.float(), dim=-1)

    def forward(
        self,
        pixel_values: torch.Tensor | None = None,
        images: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> SimpleNamespace:
        x = pixel_values if pixel_values is not None else images
        if x is None:
            raise ValueError("Forward pass requires pixel_values or images")
        feats = self.encode_image_features(x)
        logits = self.classifier(feats)
        return SimpleNamespace(logits=logits, features=feats)

    def save_pretrained(self, save_directory: Path | str) -> None:
        """Save OpenCLIP classifier state and config."""
        save_path = Path(save_directory)
        save_path.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), save_path / "model.pt")
        cfg = {
            "model_type": "openclip",
            "model_name": self.model_alias,
            "clip_id": self.clip_id,
            "num_labels": int(self.classifier.out_features),
        }
        (save_path / "config.json").write_text(
            json.dumps(cfg, indent=2) + "\n", encoding="utf-8"
        )
