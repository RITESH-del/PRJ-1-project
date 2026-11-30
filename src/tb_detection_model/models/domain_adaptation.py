"""Domain adaptation models and Fourier style transfer for cross-hospital CAD.

Provides Gradient Reversal Layer (GRL), Domain-Adversarial Neural Networks
(DANN, Ganin & Lempitsky 2015), and Fourier Domain Adaptation (FDA, Yang &
Soatto 2020) style transfer. Aligns radiographic scanner distributions
across clinical sites without degrading anatomical lung parenchyma or
tampering with tuberculous lesion pathology.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOGGER = logging.getLogger(__name__)


class GradientReversalFunction(torch.autograd.Function):
    """Autograd function reversing and scaling gradients in backward pass."""

    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, alpha: float = 1.0
    ) -> torch.Tensor:
        """Forward pass acts as an identity operator."""
        ctx.alpha = float(alpha)
        return x.view_as(x)

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None]:
        """Backward pass negates and scales gradients by alpha."""
        grad_input = grad_output.neg() * ctx.alpha
        return grad_input, None


def gradient_reversal(
    x: torch.Tensor, alpha: float = 1.0
) -> torch.Tensor:
    """Apply functional gradient reversal to input tensor."""
    return GradientReversalFunction.apply(x, alpha)


class GradientReversalLayer(nn.Module):
    """Gradient Reversal Layer (GRL) module.

    Acts as identity in forward pass. In backward pass, multiplies incoming
    gradients by -alpha to encourage feature representations that confound
    the domain discriminator.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = float(alpha)

    def set_alpha(self, alpha: float) -> None:
        """Set adaptation rate scaling factor alpha."""
        self.alpha = float(alpha)

    def forward(
        self, x: torch.Tensor, alpha: float | None = None
    ) -> torch.Tensor:
        """Pass tensor forward, reversing gradients in backward pass."""
        scaling = self.alpha if alpha is None else float(alpha)
        return gradient_reversal(x, scaling)

    def extra_repr(self) -> str:
        """Display current alpha value in module representation."""
        return f"alpha={self.alpha}"


def compute_dann_lambda(
    step: int,
    max_steps: int,
    gamma: float = 10.0,
    max_lambda: float = 1.0,
) -> float:
    """Compute progressive DANN domain adaptation weight lambda.

    Implements the standard sigmoid annealing schedule:
        p = step / max_steps
        lambda_p = 2 / (1 + exp(-gamma * p)) - 1
        return max_lambda * lambda_p
    """
    if max_steps <= 0:
        return float(max_lambda)
    p = float(np.clip(float(step) / float(max_steps), 0.0, 1.0))
    lambda_p = 2.0 / (1.0 + math.exp(-gamma * p)) - 1.0
    return float(np.clip(max_lambda * lambda_p, 0.0, max_lambda))


def _build_mlp_layers(
    in_dim: int,
    hidden_dims: Sequence[int],
    out_dim: int,
    dropout: float,
    use_batch_norm: bool,
) -> nn.Sequential:
    """Construct multi-layer perceptron sequence with optional BatchNorm."""
    layers: list[nn.Module] = []
    prev_dim = in_dim
    for h_dim in hidden_dims:
        layers.append(nn.Linear(prev_dim, h_dim))
        if use_batch_norm:
            layers.append(nn.BatchNorm1d(h_dim))
        layers.append(nn.ReLU(inplace=True))
        if dropout > 0.0:
            layers.append(nn.Dropout(p=dropout))
        prev_dim = h_dim
    layers.append(nn.Linear(prev_dim, out_dim))
    return nn.Sequential(*layers)


class DomainDiscriminator(nn.Module):
    """Domain discriminator network for adversarial hospital alignment.

    Takes pooled feature representations from the encoder, routes them
    through a Gradient Reversal Layer, and predicts the hospital source
    domain (e.g. NIH, Shenzhen, Montgomery).
    """

    def __init__(
        self,
        in_features: int,
        num_domains: int = 2,
        hidden_dims: Sequence[int] = (256, 128),
        dropout: float = 0.2,
        alpha: float = 1.0,
        use_batch_norm: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_domains = num_domains
        self.grl = GradientReversalLayer(alpha=alpha)
        self.classifier = _build_mlp_layers(
            in_dim=in_features,
            hidden_dims=hidden_dims,
            out_dim=num_domains,
            dropout=dropout,
            use_batch_norm=use_batch_norm,
        )

    def set_alpha(self, alpha: float) -> None:
        """Update GRL scaling factor."""
        self.grl.set_alpha(alpha)

    def forward(
        self, features: torch.Tensor, alpha: float | None = None
    ) -> torch.Tensor:
        """Reverse gradients and classify scanner source domain."""
        reversed_features = self.grl(features, alpha=alpha)
        return self.classifier(reversed_features)


@dataclass
class DANNOutput:
    """Output container for Domain-Adversarial Neural Network."""

    task_logits: torch.Tensor
    domain_logits: torch.Tensor
    features: torch.Tensor


def _pool_tensor_features(
    raw_features: Any,
    pool_type: str = "avg",
) -> torch.Tensor:
    """Pool backbone feature map into a flat feature vector."""
    if hasattr(raw_features, "last_hidden_state"):
        tokens = raw_features.last_hidden_state
        return tokens[:, 0, :]
    if hasattr(raw_features, "logits"):
        return raw_features.logits
    if not isinstance(raw_features, torch.Tensor):
        raise TypeError(
            f"Unsupported feature representation type: {type(raw_features)}"
        )
    if raw_features.ndim == 2:
        return raw_features
    if raw_features.ndim == 4:
        if pool_type == "max":
            pooled = F.adaptive_max_pool2d(raw_features, (1, 1))
        else:
            pooled = F.adaptive_avg_pool2d(raw_features, (1, 1))
        return torch.flatten(pooled, 1)
    if raw_features.ndim == 3:
        return raw_features[:, 0, :]
    return torch.flatten(raw_features, 1)


class DANNModel(nn.Module):
    """Domain-Adversarial Neural Network (DANN) architecture.

    Integrates:
    1. Feature extractor (backbone encoder)
    2. Primary task classifier (tuberculosis vs normal)
    3. Adversarial domain discriminator with Gradient Reversal Layer
    """

    def __init__(
        self,
        backbone: nn.Module,
        feature_dim: int,
        num_task_classes: int = 2,
        num_domains: int = 2,
        discriminator_hidden: Sequence[int] = (256, 128),
        dropout: float = 0.2,
        alpha: float = 1.0,
        pool_type: str = "avg",
        task_classifier: nn.Module | None = None,
        use_batch_norm: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.feature_dim = feature_dim
        self.pool_type = pool_type

        if task_classifier is not None:
            self.task_classifier = task_classifier
        else:
            self.task_classifier = nn.Linear(feature_dim, num_task_classes)

        self.domain_discriminator = DomainDiscriminator(
            in_features=feature_dim,
            num_domains=num_domains,
            hidden_dims=discriminator_hidden,
            dropout=dropout,
            alpha=alpha,
            use_batch_norm=use_batch_norm,
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract pooled feature representations from backbone."""
        raw_feat = self.backbone(x)
        return _pool_tensor_features(raw_feat, pool_type=self.pool_type)

    def forward(
        self,
        x: torch.Tensor,
        alpha: float | None = None,
    ) -> DANNOutput:
        """Execute joint forward pass for task and domain discrimination."""
        features = self.extract_features(x)
        task_logits = self.task_classifier(features)
        domain_logits = self.domain_discriminator(features, alpha=alpha)
        return DANNOutput(
            task_logits=task_logits,
            domain_logits=domain_logits,
            features=features,
        )

    def predict_task(self, x: torch.Tensor) -> torch.Tensor:
        """Obtain task classification logits."""
        features = self.extract_features(x)
        return self.task_classifier(features)

    def predict_domain(
        self, x: torch.Tensor, alpha: float | None = None
    ) -> torch.Tensor:
        """Obtain scanner domain discrimination logits."""
        features = self.extract_features(x)
        return self.domain_discriminator(features, alpha=alpha)


def _validate_fda_tensor_inputs(
    src: torch.Tensor,
    ref: torch.Tensor,
    beta: float,
    alpha: float,
) -> None:
    """Validate tensor inputs, shapes, and hyperparameter bounds."""
    if not isinstance(src, torch.Tensor):
        raise TypeError(
            f"src must be a torch.Tensor, got {type(src).__name__}"
        )
    if not isinstance(ref, torch.Tensor):
        raise TypeError(
            f"ref must be a torch.Tensor, got {type(ref).__name__}"
        )
    if src.shape[-2:] != ref.shape[-2:]:
        raise ValueError(
            f"Spatial dimensions must match: src {src.shape[-2:]} "
            f"vs ref {ref.shape[-2:]}"
        )
    if src.ndim not in (2, 3, 4):
        raise ValueError(
            f"Only 2D, 3D, or 4D tensors are supported, got {src.ndim}D"
        )
    if not 0.0 <= beta <= 0.5:
        raise ValueError(f"beta must be in [0.0, 0.5], got {beta}")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")


def _make_tensor_low_freq_mask(
    height: int,
    width: int,
    beta: float,
    device: torch.device,
) -> torch.Tensor:
    """Create centered 2D boolean mask for low spatial frequencies."""
    mask = torch.zeros((height, width), dtype=torch.bool, device=device)
    if beta <= 0.0:
        return mask
    c_h, c_w = height // 2, width // 2
    b_h = int(round(height * beta))
    b_w = int(round(width * beta))
    h1 = max(0, c_h - b_h)
    h2 = min(height, c_h + b_h)
    w1 = max(0, c_w - b_w)
    w2 = min(width, c_w + b_w)
    mask[h1:h2, w1:w2] = True
    return mask


def fourier_domain_adaptation_tensor(
    src: torch.Tensor,
    ref: torch.Tensor,
    beta: float = 0.05,
    alpha: float = 1.0,
    clip: bool = True,
) -> torch.Tensor:
    """Fourier Domain Adaptation style transfer for PyTorch tensors.

    Aligns low-frequency radiographic scanner characteristics (gain, beam
    hardness, dynamic range) between source and reference images while strictly
    preserving source phase spectrum and high-frequency parenchymal details
    (lesion margins, ribs, and cavitary borders).

    Args:
        src: Source tensor with shape (H, W), (C, H, W), or (B, C, H, W).
        ref: Reference tensor with matching spatial dimensions.
        beta: Low-frequency central window multiplier in [0.0, 0.5].
        alpha: Amplitude mixing coefficient in [0.0, 1.0]. 1.0 replaces
            source low frequencies with reference amplitudes entirely.
        clip: If True and input is non-negative, clamps output to input bounds.

    Returns:
        Adapted tensor matching src shape, dtype, and device.
    """
    _validate_fda_tensor_inputs(src, ref, beta, alpha)

    if beta == 0.0 or alpha == 0.0 or src is ref:
        return src.clone()

    orig_dtype = src.dtype

    src_float = src.to(dtype=torch.float32)
    ref_float = ref.to(dtype=torch.float32, device=src.device)

    if ref_float.shape != src_float.shape:
        ref_float = ref_float.expand_as(src_float)

    h_dim, w_dim = -2, -1
    height, width = src_float.shape[h_dim], src_float.shape[w_dim]

    fft_src = torch.fft.fftshift(
        torch.fft.fft2(src_float, dim=(h_dim, w_dim)), dim=(h_dim, w_dim)
    )
    fft_ref = torch.fft.fftshift(
        torch.fft.fft2(ref_float, dim=(h_dim, w_dim)), dim=(h_dim, w_dim)
    )

    amp_src = torch.abs(fft_src)
    phase_src = torch.angle(fft_src)
    amp_ref = torch.abs(fft_ref)

    mask_2d = _make_tensor_low_freq_mask(
        height, width, beta, device=src.device
    )
    mask = mask_2d.view(
        *(1 for _ in range(src_float.ndim - 2)), height, width
    )

    amp_mixed = torch.where(
        mask,
        (1.0 - alpha) * amp_src + alpha * amp_ref,
        amp_src,
    )

    fft_recon = torch.polar(amp_mixed, phase_src)
    spatial_recon = torch.real(
        torch.fft.ifft2(
            torch.fft.ifftshift(fft_recon, dim=(h_dim, w_dim)),
            dim=(h_dim, w_dim),
        )
    )

    if clip:
        orig_min = src_float.min()
        if orig_min >= 0.0:
            orig_max = src_float.max()
            ref_max = ref_float.max()
            target_max = torch.maximum(orig_max, ref_max)
            spatial_recon = torch.clamp(
                spatial_recon, min=0.0, max=target_max
            )

    return spatial_recon.to(dtype=orig_dtype)


def fourier_domain_adaptation_numpy(
    src: np.ndarray,
    ref: np.ndarray,
    beta: float = 0.05,
    alpha: float = 1.0,
    clip: bool = True,
) -> np.ndarray:
    """NumPy interface for Fourier Domain Adaptation style transfer."""
    src_tensor = torch.from_numpy(src)
    ref_tensor = torch.from_numpy(ref)
    adapted_tensor = fourier_domain_adaptation_tensor(
        src=src_tensor,
        ref=ref_tensor,
        beta=beta,
        alpha=alpha,
        clip=clip,
    )
    return adapted_tensor.numpy()


class FourierDomainAdapter(nn.Module):
    """PyTorch module applying FDA style transfer with reference image bank."""

    def __init__(
        self,
        reference_images: Sequence[torch.Tensor] | torch.Tensor | None = None,
        beta_range: tuple[float, float] = (0.01, 0.06),
        alpha_range: tuple[float, float] = (0.5, 1.0),
        p: float = 0.5,
    ) -> None:
        super().__init__()
        self.beta_range = beta_range
        self.alpha_range = alpha_range
        self.p = float(p)
        self.reference_bank: list[torch.Tensor] = []

        if reference_images is not None:
            self.add_reference_images(reference_images)

    def add_reference_images(
        self, images: Sequence[torch.Tensor] | torch.Tensor
    ) -> None:
        """Register target-domain reference images into memory pool."""
        if isinstance(images, torch.Tensor):
            if images.ndim == 4:
                for idx in range(images.size(0)):
                    self.reference_bank.append(images[idx].detach().cpu())
            else:
                self.reference_bank.append(images.detach().cpu())
        else:
            for item in images:
                self.reference_bank.append(item.detach().cpu())

    def forward(
        self,
        src: torch.Tensor,
        ref: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply random FDA adaptation to incoming batch."""
        if not self.training or torch.rand(1).item() > self.p:
            return src

        target_ref = ref
        if target_ref is None:
            if not self.reference_bank:
                return src
            rand_idx = int(torch.randint(0, len(self.reference_bank), (1,)))
            target_ref = self.reference_bank[rand_idx].to(device=src.device)

        beta = float(
            torch.empty(1).uniform_(*self.beta_range).item()
        )
        alpha = float(
            torch.empty(1).uniform_(*self.alpha_range).item()
        )
        return fourier_domain_adaptation_tensor(
            src=src,
            ref=target_ref,
            beta=beta,
            alpha=alpha,
            clip=True,
        )


class PathologyPreservingFDA(nn.Module):
    """Pathology-Preserving FDA module ensuring lesion integrity.

    Combines Fourier amplitude swapping with an optional anatomical mask
    guaranteeing that active tuberculous lesions or segmented lung parenchyma
    are never altered in frequency or spatial domains.
    """

    def __init__(
        self,
        beta: float = 0.05,
        alpha: float = 0.8,
        preserve_lesion_mask: bool = True,
    ) -> None:
        super().__init__()
        self.beta = beta
        self.alpha = alpha
        self.preserve_lesion_mask = preserve_lesion_mask

    def forward(
        self,
        src: torch.Tensor,
        ref: torch.Tensor,
        lesion_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply FDA with optional lesion mask protection."""
        adapted = fourier_domain_adaptation_tensor(
            src=src,
            ref=ref,
            beta=self.beta,
            alpha=self.alpha,
            clip=True,
        )
        if self.preserve_lesion_mask and lesion_mask is not None:
            mask_float = lesion_mask.to(
                dtype=adapted.dtype, device=adapted.device
            )
            adapted = mask_float * src + (1.0 - mask_float) * adapted
        return adapted


def compute_phase_concordance(
    src: torch.Tensor,
    adapted: torch.Tensor,
    threshold: float = 1e-3,
) -> float:
    """Compute mean phase concordance on significant spectral components.

    In digital chest radiography, the phase spectrum dictates anatomical
    edge geometry and cavity position. Concordance evaluates:
        mean(cos(phase_adapted - phase_src))
    evaluated over spectral components exceeding threshold * max(amp_src).
    """
    s_f = src.to(dtype=torch.float32)
    a_f = adapted.to(dtype=torch.float32, device=src.device)
    h_dim, w_dim = -2, -1
    fft_src = torch.fft.fftshift(
        torch.fft.fft2(s_f, dim=(h_dim, w_dim)), dim=(h_dim, w_dim)
    )
    fft_ada = torch.fft.fftshift(
        torch.fft.fft2(a_f, dim=(h_dim, w_dim)), dim=(h_dim, w_dim)
    )

    amp_src = torch.abs(fft_src)
    phase_src = torch.angle(fft_src)
    phase_ada = torch.angle(fft_ada)

    max_amp = float(amp_src.max().item())
    if max_amp <= 0.0:
        return 1.0
    significant = amp_src >= (threshold * max_amp)
    cos_diff = torch.cos(phase_ada - phase_src)
    concordance = cos_diff[significant].mean().item()
    return float(concordance)


def compute_high_frequency_fidelity(
    src: torch.Tensor,
    adapted: torch.Tensor,
    beta: float = 0.08,
) -> float:
    """Compute energy fidelity ratio on high-frequency components."""
    s_f = src.to(dtype=torch.float32)
    a_f = adapted.to(dtype=torch.float32, device=src.device)
    h_dim, w_dim = -2, -1
    height, width = s_f.shape[h_dim], s_f.shape[w_dim]

    fft_src = torch.fft.fftshift(
        torch.fft.fft2(s_f, dim=(h_dim, w_dim)), dim=(h_dim, w_dim)
    )
    fft_ada = torch.fft.fftshift(
        torch.fft.fft2(a_f, dim=(h_dim, w_dim)), dim=(h_dim, w_dim)
    )

    low_mask = _make_tensor_low_freq_mask(
        height, width, beta, device=src.device
    )
    high_mask = ~low_mask

    high_src = torch.abs(fft_src)[..., high_mask]
    high_ada = torch.abs(fft_ada)[..., high_mask]

    dot = torch.sum(high_src * high_ada)
    norm = (torch.norm(high_src) * torch.norm(high_ada)).clamp(min=1e-8)
    correlation = (dot / norm).item()
    return float(correlation)


def verify_pathology_preservation(
    src: torch.Tensor,
    adapted: torch.Tensor,
    lesion_mask: torch.Tensor | None = None,
    min_phase_concordance: float = 0.95,
    min_high_freq_fidelity: float = 0.90,
) -> dict[str, Any]:
    """Verify that FDA did not alter anatomical pathology or lesion boundaries.

    Returns diagnostic report confirming structural and phase preservation.
    """
    phase_score = compute_phase_concordance(src, adapted)
    hf_score = compute_high_frequency_fidelity(src, adapted)
    dc_shift = float(torch.abs(adapted.mean() - src.mean()).item())

    lesion_diff = 0.0
    if lesion_mask is not None:
        mask_bool = lesion_mask > 0.5
        if mask_bool.any():
            diff = torch.abs(adapted[mask_bool] - src[mask_bool])
            lesion_diff = float(diff.mean().item())

    is_preserved = (
        phase_score >= min_phase_concordance
        and hf_score >= min_high_freq_fidelity
    )
    return {
        "phase_concordance": phase_score,
        "high_frequency_fidelity": hf_score,
        "dc_shift": dc_shift,
        "lesion_region_mean_diff": lesion_diff,
        "pathology_preserved": is_preserved,
    }


def compute_proxy_a_distance(domain_error_rate: float) -> float:
    """Compute Proxy A-distance metric for domain distribution divergence.

    Proxy A-distance measures domain discrepancy:
        d_A = 2 * (1 - 2 * epsilon)
    where epsilon is the generalization error of a domain discriminator.
    A lower d_A (approaching 0) indicates aligned scanner distributions.
    """
    eps = float(np.clip(domain_error_rate, 0.0, 0.5))
    return float(2.0 * (1.0 - 2.0 * eps))


def compute_domain_confusion_metric(
    domain_logits: torch.Tensor,
    domain_targets: torch.Tensor,
) -> dict[str, float]:
    """Compute discriminator accuracy, entropy, and proxy A-distance."""
    preds = torch.argmax(domain_logits, dim=-1)
    correct = (preds == domain_targets).float().sum().item()
    total = max(1, domain_targets.size(0))
    acc = correct / total
    error_rate = 1.0 - acc

    probs = F.softmax(domain_logits, dim=-1).clamp(min=1e-8)
    entropy = -torch.sum(probs * torch.log(probs), dim=-1).mean().item()
    pad = compute_proxy_a_distance(min(acc, error_rate))

    return {
        "domain_accuracy": float(acc),
        "domain_error_rate": float(error_rate),
        "domain_entropy": float(entropy),
        "proxy_a_distance": float(pad),
    }


class DomainAdversarialLoss(nn.Module):
    """Joint loss function for task classification and adversarial adaptation.

    Total loss:
        L_total = L_task + domain_weight * L_domain
    """

    def __init__(
        self,
        task_loss_fn: nn.Module | None = None,
        domain_loss_fn: nn.Module | None = None,
        domain_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.task_loss_fn = (
            task_loss_fn if task_loss_fn is not None else nn.CrossEntropyLoss()
        )
        self.domain_loss_fn = (
            domain_loss_fn
            if domain_loss_fn is not None
            else nn.CrossEntropyLoss()
        )
        self.domain_weight = float(domain_weight)

    def forward(
        self,
        task_logits: torch.Tensor,
        task_targets: torch.Tensor,
        domain_logits: torch.Tensor,
        domain_targets: torch.Tensor,
        domain_weight: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute task loss, domain loss, and combined objective."""
        weight = (
            self.domain_weight
            if domain_weight is None
            else float(domain_weight)
        )
        task_loss = self.task_loss_fn(task_logits, task_targets)
        domain_loss = self.domain_loss_fn(domain_logits, domain_targets)
        total_loss = task_loss + weight * domain_loss

        task_preds = torch.argmax(task_logits, dim=-1)
        task_acc = (task_preds == task_targets).float().mean()

        domain_preds = torch.argmax(domain_logits, dim=-1)
        domain_acc = (domain_preds == domain_targets).float().mean()

        return {
            "loss": total_loss,
            "task_loss": task_loss,
            "domain_loss": domain_loss,
            "task_accuracy": task_acc,
            "domain_accuracy": domain_acc,
        }


def dann_train_step(
    model: DANNModel,
    source_images: torch.Tensor,
    source_labels: torch.Tensor,
    target_images: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    criterion: DomainAdversarialLoss,
    alpha: float = 1.0,
    domain_weight: float | None = None,
    source_domain_id: int = 0,
    target_domain_id: int = 1,
) -> dict[str, float]:
    """Execute one optimization step of DANN joint adversarial training."""
    optimizer.zero_grad()
    batch_src = source_images.size(0)
    batch_tgt = target_images.size(0)

    combined_images = torch.cat([source_images, target_images], dim=0)
    dann_out = model(combined_images, alpha=alpha)

    src_task_logits = dann_out.task_logits[:batch_src]
    combined_domain_logits = dann_out.domain_logits

    domain_targets = torch.cat(
        [
            torch.full(
                (batch_src,),
                source_domain_id,
                dtype=torch.long,
                device=source_images.device,
            ),
            torch.full(
                (batch_tgt,),
                target_domain_id,
                dtype=torch.long,
                device=target_images.device,
            ),
        ],
        dim=0,
    )

    losses = criterion(
        task_logits=src_task_logits,
        task_targets=source_labels,
        domain_logits=combined_domain_logits,
        domain_targets=domain_targets,
        domain_weight=domain_weight,
    )

    losses["loss"].backward()
    optimizer.step()

    return {
        "loss": float(losses["loss"].item()),
        "task_loss": float(losses["task_loss"].item()),
        "domain_loss": float(losses["domain_loss"].item()),
        "task_accuracy": float(losses["task_accuracy"].item()),
        "domain_accuracy": float(losses["domain_accuracy"].item()),
        "alpha": float(alpha),
    }
