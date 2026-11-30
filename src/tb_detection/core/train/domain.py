"""Domain-generalization training helpers (DANN and Group DRO)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = float(alpha)
        return x.view_as(x)

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None]:
        return -ctx.alpha * grad_output, None


def grad_reverse(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """Apply gradient reversal layer for Domain-Adversarial training."""
    out: torch.Tensor = _GradReverseFn.apply(x, alpha)
    return out


def find_classifier_linear(model: nn.Module) -> nn.Linear | None:
    """Locate final nn.Linear classification head on supported backbones."""
    if hasattr(model, "get_classifier"):
        clf = model.get_classifier()  # type: ignore[operator]
        if isinstance(clf, nn.Linear):
            return clf
        if hasattr(clf, "fc") and isinstance(clf.fc, nn.Linear):
            return clf.fc
    for attr in ("classifier", "head"):
        mod = getattr(model, attr, None)
        if isinstance(mod, nn.Linear):
            return mod
    backbone = getattr(model, "backbone", None)
    if backbone is not None and isinstance(
        getattr(backbone, "classifier", None), nn.Linear
    ):
        clf_b: nn.Linear = backbone.classifier
        return clf_b
    return None


class DANNHelper:
    """Domain-Adversarial Neural Network auxiliary discriminator wrapper."""

    def __init__(
        self,
        model: nn.Module,
        n_domains: int,
        device: torch.device,
        *,
        lam: float = 0.25,
    ) -> None:
        self.lam = lam
        self.enabled = False
        self._captured: torch.Tensor | None = None
        self._handle: Any = None
        self.head: nn.Module = nn.Identity().to(device)

        clf = find_classifier_linear(model)
        if clf is None or n_domains <= 1:
            return
        in_dim = int(clf.in_features)
        self.head = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, n_domains),
        ).to(device)

        def _pre_hook(
            _mod: nn.Module, inputs: tuple[torch.Tensor, ...]
        ) -> None:
            if inputs:
                self._captured = inputs[0]

        self._handle = clf.register_forward_pre_hook(_pre_hook)
        self.enabled = True

    def domain_loss(
        self, src_ids: torch.Tensor, alpha: float = 1.0
    ) -> torch.Tensor:
        """Compute adversarial domain loss on captured features."""
        if not self.enabled or self._captured is None:
            return src_ids.new_zeros((), dtype=torch.float32)
        feat = self._captured
        self._captured = None
        if feat.ndim > 2:
            feat = feat.mean(dim=tuple(range(1, feat.ndim - 1)))
        rev = grad_reverse(feat.float(), alpha=alpha)
        dom_logits = self.head(rev)
        return self.lam * F.cross_entropy(dom_logits, src_ids.long())

    def close(self) -> None:
        """Remove registered forward pre-hook."""
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


class GroupDROState:
    """Online exponential group weights for Sagawa et al. Group DRO."""

    def __init__(
        self, n_groups: int, device: torch.device, step_size: float = 0.05
    ) -> None:
        self.n_groups = max(1, n_groups)
        self.step_size = step_size
        self.q = torch.full(
            (self.n_groups,), 1.0 / self.n_groups, device=device
        )

    def loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        src_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute Group DRO weighted loss and update group weights ``q``."""
        per_sample = F.cross_entropy(logits, labels, reduction="none")
        group_losses = logits.new_zeros((self.n_groups,))
        present = logits.new_zeros((self.n_groups,), dtype=torch.bool)
        for gid in range(self.n_groups):
            mask = src_ids == gid
            if torch.any(mask):
                group_losses[gid] = per_sample[mask].mean()
                present[gid] = True
        if not torch.any(present):
            return per_sample.mean()
        with torch.no_grad():
            update = self.q.clone()
            update[present] = update[present] * torch.exp(
                self.step_size * group_losses[present].detach()
            )
            self.q = update / torch.clamp(update.sum(), min=1e-8)
        return torch.sum(self.q * group_losses)
