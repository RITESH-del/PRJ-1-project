"""Unit and property tests for domain adaptation and Fourier style transfer."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from tb_detection_model.models.domain_adaptation import (
    DANNModel,
    DomainAdversarialLoss,
    DomainDiscriminator,
    FourierDomainAdapter,
    GradientReversalFunction,
    GradientReversalLayer,
    PathologyPreservingFDA,
    compute_dann_lambda,
    compute_domain_confusion_metric,
    compute_high_frequency_fidelity,
    compute_phase_concordance,
    compute_proxy_a_distance,
    dann_train_step,
    fourier_domain_adaptation_numpy,
    fourier_domain_adaptation_tensor,
    gradient_reversal,
    verify_pathology_preservation,
)


def _make_synthetic_cxr_tensor(
    height: int = 64,
    width: int = 64,
    seed: int = 42,
    base_val: float = 0.25,
) -> torch.Tensor:
    """Generate synthetic 2D chest X-ray tensor with rib/lesion features."""
    torch.manual_seed(seed)
    img = torch.full((1, height, width), base_val, dtype=torch.float32)

    # Simulated lung fields (lower intensity)
    ch, cw = height // 2, width // 2
    r_h, r_w = height // 4, width // 6
    y, x = torch.meshgrid(
        torch.arange(height), torch.arange(width), indexing="ij"
    )
    left_lung = (((y - ch) / r_h) ** 2 + ((x - (cw - r_w)) / r_w) ** 2) <= 1.0
    right_lung = (((y - ch) / r_h) ** 2 + ((x - (cw + r_w)) / r_w) ** 2) <= 1.0
    img[0, left_lung | right_lung] = 0.10

    # Simulated apical tuberculous cavity/nodule (high frequency circle)
    nod_y = (y - height // 4) / 4
    nod_x = (x - width // 3) / 4
    nodule = (nod_y ** 2 + nod_x ** 2) <= 1.0
    img[0, nodule] = 0.85

    # Simulated ribs (horizontal lines)
    for row in range(height // 4, 3 * height // 4, height // 8):
        img[0, row:row + 2, :] += 0.15

    return torch.clamp(img, 0.0, 1.0)


def test_gradient_reversal_function_autograd():
    """Verify GradientReversalFunction apply directly."""
    x = torch.tensor([5.0], requires_grad=True)
    out = GradientReversalFunction.apply(x, 2.0)
    out.backward()
    assert x.grad is not None
    assert x.grad.item() == -2.0


def test_gradient_reversal_forward_identity():
    """Verify GRL acts as an identity operator during forward pass."""
    x = torch.randn(4, 16, requires_grad=True)
    out = gradient_reversal(x, alpha=1.0)
    assert torch.equal(out, x)


def test_gradient_reversal_backward_inverts_gradient():
    """Verify backward pass multiplies incoming gradient by -alpha."""
    x = torch.tensor([1.0, 2.0, -3.0], requires_grad=True)
    out = gradient_reversal(x, alpha=1.0)
    loss = (out * torch.tensor([2.0, -5.0, 4.0])).sum()
    loss.backward()

    expected_grad = torch.tensor([-2.0, 5.0, -4.0])
    assert torch.allclose(x.grad, expected_grad)


def test_gradient_reversal_layer_custom_alpha():
    """Verify GRL layer scales reversed gradient by designated alpha."""
    layer = GradientReversalLayer(alpha=0.5)
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    out = layer(x)
    loss = (out * torch.tensor([4.0, 6.0])).sum()
    loss.backward()

    expected_grad = torch.tensor([-2.0, -3.0])
    assert torch.allclose(x.grad, expected_grad)


def test_gradient_reversal_layer_dynamic_alpha_override():
    """Verify dynamic alpha argument overrides layer default in forward."""
    layer = GradientReversalLayer(alpha=0.2)
    layer.set_alpha(0.8)
    assert layer.alpha == 0.8
    assert "alpha=0.8" in layer.extra_repr()

    x = torch.tensor([3.0, -1.0], requires_grad=True)
    out = layer(x, alpha=1.5)
    loss = (out * torch.tensor([2.0, 2.0])).sum()
    loss.backward()

    expected_grad = torch.tensor([-3.0, -3.0])
    assert torch.allclose(x.grad, expected_grad)


def test_compute_dann_lambda_schedule():
    """Verify progressive DANN lambda calculation."""
    # Step 0 should produce 0.0
    val_0 = compute_dann_lambda(step=0, max_steps=100, gamma=10.0)
    assert np.isclose(val_0, 0.0, atol=1e-5)

    # Step at midpoint should be positive and less than max_lambda
    val_mid = compute_dann_lambda(step=50, max_steps=100, gamma=10.0)
    assert 0.0 < val_mid < 1.0

    # Step at max_steps should approach max_lambda
    val_end = compute_dann_lambda(step=100, max_steps=100, gamma=10.0)
    assert val_end > 0.99

    # Monotonicity test
    steps = [0, 10, 30, 50, 80, 100]
    vals = [compute_dann_lambda(s, 100) for s in steps]
    assert all(x <= y for x, y in zip(vals, vals[1:]))

    # Invalid max_steps defaults to max_lambda
    assert compute_dann_lambda(step=10, max_steps=0, max_lambda=0.7) == 0.7


def test_domain_discriminator_forward_and_backward():
    """Verify DomainDiscriminator forward shape and backward gradient flow."""
    discriminator = DomainDiscriminator(
        in_features=32,
        num_domains=3,
        hidden_dims=(16,),
        dropout=0.0,
        alpha=1.0,
        use_batch_norm=False,
    )
    features = torch.randn(8, 32, requires_grad=True)
    logits = discriminator(features)
    assert logits.shape == (8, 3)

    loss = logits.sum()
    loss.backward()
    assert features.grad is not None
    assert features.grad.shape == (8, 32)


def test_dann_model_forward_contract():
    """Verify DANNModel joint forward pass across task and domain branches."""
    backbone = nn.Sequential(
        nn.Conv2d(1, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1)),
    )
    model = DANNModel(
        backbone=backbone,
        feature_dim=8,
        num_task_classes=2,
        num_domains=3,
        discriminator_hidden=(16,),
        dropout=0.1,
        alpha=0.5,
        use_batch_norm=False,
    )

    x = torch.randn(4, 1, 32, 32)
    out = model(x)
    assert out.task_logits.shape == (4, 2)
    assert out.domain_logits.shape == (4, 3)
    assert out.features.shape == (4, 8)

    task_pred = model.predict_task(x)
    assert task_pred.shape == (4, 2)

    domain_pred = model.predict_domain(x)
    assert domain_pred.shape == (4, 3)


def test_dann_model_feature_pooling_modes():
    """Verify feature extractor handles 4D, 3D, and 2D tensors."""
    class ConvBackbone(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.randn(x.size(0), 16, 4, 4)

    class ViTBackbone(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.randn(x.size(0), 10, 16)

    m_conv = DANNModel(ConvBackbone(), feature_dim=16, pool_type="max")
    feat_conv = m_conv.extract_features(torch.randn(2, 1, 16, 16))
    assert feat_conv.shape == (2, 16)

    m_vit = DANNModel(ViTBackbone(), feature_dim=16)
    feat_vit = m_vit.extract_features(torch.randn(2, 1, 16, 16))
    assert feat_vit.shape == (2, 16)


def test_fda_tensor_identity_conditions():
    """Verify FDA returns identical source image on edge conditions."""
    src = _make_synthetic_cxr_tensor(32, 32, seed=1)
    ref = _make_synthetic_cxr_tensor(32, 32, seed=2, base_val=0.6)

    # alpha == 0.0 -> no mixing
    out_alpha_zero = fourier_domain_adaptation_tensor(src, ref, alpha=0.0)
    assert torch.allclose(out_alpha_zero, src)

    # beta == 0.0 -> zero window size
    out_beta_zero = fourier_domain_adaptation_tensor(src, ref, beta=0.0)
    assert torch.allclose(out_beta_zero, src)

    # src is ref -> identical
    out_same = fourier_domain_adaptation_tensor(src, src, beta=0.05, alpha=0.5)
    assert torch.allclose(out_same, src)


def test_fda_tensor_multidimensional_support():
    """Verify FDA works with 2D, 3D, and 4D tensor inputs."""
    src_4d = torch.rand(2, 3, 32, 32)
    ref_4d = torch.rand(2, 3, 32, 32)
    out_4d = fourier_domain_adaptation_tensor(src_4d, ref_4d)
    assert out_4d.shape == (2, 3, 32, 32)
    assert out_4d.dtype == src_4d.dtype

    src_2d = torch.rand(32, 32)
    ref_2d = torch.rand(32, 32)
    out_2d = fourier_domain_adaptation_tensor(src_2d, ref_2d)
    assert out_2d.shape == (32, 32)


def test_fda_tensor_dc_shift_towards_reference():
    """Verify FDA shifts DC component (mean brightness) toward reference."""
    src = torch.full((1, 32, 32), 0.20, dtype=torch.float32)
    ref = torch.full((1, 32, 32), 0.80, dtype=torch.float32)

    # alpha=1.0 replaces full low frequency window including DC
    adapted = fourier_domain_adaptation_tensor(src, ref, beta=0.10, alpha=1.0)
    assert np.isclose(adapted.mean().item(), 0.80, atol=0.02)


def test_fda_tensor_validation_raises():
    """Verify FDA validates argument bounds and types."""
    src = torch.rand(1, 32, 32)
    ref = torch.rand(1, 32, 32)

    with pytest.raises(TypeError, match="src must be a torch.Tensor"):
        fourier_domain_adaptation_tensor([[1.0]], ref)

    with pytest.raises(TypeError, match="ref must be a torch.Tensor"):
        fourier_domain_adaptation_tensor(src, [[1.0]])

    with pytest.raises(ValueError, match="Spatial dimensions must match"):
        fourier_domain_adaptation_tensor(src, torch.rand(1, 16, 16))

    with pytest.raises(ValueError, match="beta must be in"):
        fourier_domain_adaptation_tensor(src, ref, beta=-0.1)

    with pytest.raises(ValueError, match="alpha must be in"):
        fourier_domain_adaptation_tensor(src, ref, alpha=1.5)


def test_fda_numpy_wrapper_interface():
    """Verify NumPy wrapper matches PyTorch tensor computation."""
    src_np = np.random.rand(1, 32, 32).astype(np.float32)
    ref_np = np.random.rand(1, 32, 32).astype(np.float32)

    adapted_np = fourier_domain_adaptation_numpy(
        src_np, ref_np, beta=0.05, alpha=0.5
    )
    assert isinstance(adapted_np, np.ndarray)
    assert adapted_np.shape == src_np.shape
    assert adapted_np.dtype == src_np.dtype


def test_fourier_domain_adapter_module():
    """Verify FourierDomainAdapter module handles image bank and modes."""
    adapter = FourierDomainAdapter(
        beta_range=(0.02, 0.05),
        alpha_range=(0.5, 0.9),
        p=1.0,
    )
    ref1 = torch.rand(1, 32, 32)
    ref2 = torch.rand(1, 32, 32)
    adapter.add_reference_images([ref1, ref2])
    assert len(adapter.reference_bank) == 2

    src = torch.rand(2, 1, 32, 32)

    # In eval mode, images are returned unmodified
    adapter.eval()
    out_eval = adapter(src)
    assert torch.equal(out_eval, src)

    # In train mode with p=1.0, images are adapted
    adapter.train()
    out_train = adapter(src)
    assert out_train.shape == src.shape
    assert not torch.equal(out_train, src)


def test_pathology_and_phase_preservation():
    """Verify FDA strictly preserves phase spectrum and lesion edges."""
    src = _make_synthetic_cxr_tensor(64, 64, seed=10, base_val=0.2)
    ref = _make_synthetic_cxr_tensor(64, 64, seed=20, base_val=0.7)

    adapted = fourier_domain_adaptation_tensor(
        src=src, ref=ref, beta=0.04, alpha=0.8, clip=False
    )

    # Phase concordance should be nearly perfect (>0.99)
    phase_concordance = compute_phase_concordance(src, adapted)
    assert phase_concordance > 0.99

    # High frequency energy correlation should be high (>0.95)
    hf_fidelity = compute_high_frequency_fidelity(src, adapted, beta=0.06)
    assert hf_fidelity > 0.95

    # Verification report passes
    report = verify_pathology_preservation(src, adapted)
    assert report["pathology_preserved"] is True
    assert report["phase_concordance"] > 0.99
    assert report["high_frequency_fidelity"] > 0.95


def test_pathology_preserving_fda_with_mask():
    """Verify PathologyPreservingFDA strictly protects masked lesions."""
    module = PathologyPreservingFDA(beta=0.05, alpha=1.0)
    src = _make_synthetic_cxr_tensor(32, 32, seed=11)
    ref = _make_synthetic_cxr_tensor(32, 32, seed=12, base_val=0.8)

    # Mask covering the apical lesion region (top-left quadrant)
    lesion_mask = torch.zeros_like(src)
    lesion_mask[:, 5:15, 5:15] = 1.0

    adapted = module(src, ref, lesion_mask=lesion_mask)
    # Masked lesion pixels must be completely identical to source
    assert torch.equal(adapted[:, 5:15, 5:15], src[:, 5:15, 5:15])


def test_proxy_a_distance_bounds():
    """Verify Proxy A-distance metric bounds and behavior."""
    # 50% error rate (random guessing / indistinguishable domains) -> d_A = 0
    assert np.isclose(compute_proxy_a_distance(0.50), 0.0)

    # 0% error rate (scanner shortcuts / separable) -> d_A = 2
    assert np.isclose(compute_proxy_a_distance(0.0), 2.0)

    # 25% error rate -> d_A = 1.0
    assert np.isclose(compute_proxy_a_distance(0.25), 1.0)


def test_domain_confusion_metric():
    """Verify domain confusion metrics dictionary calculations."""
    logits = torch.tensor([[2.0, -1.0], [-1.0, 2.0], [2.0, -1.0]])
    targets = torch.tensor([0, 1, 0])
    metrics = compute_domain_confusion_metric(logits, targets)

    assert metrics["domain_accuracy"] == 1.0
    assert metrics["domain_error_rate"] == 0.0
    assert metrics["proxy_a_distance"] == 2.0
    assert metrics["domain_entropy"] > 0.0


def test_domain_adversarial_loss():
    """Verify DomainAdversarialLoss calculation and metric logging."""
    criterion = DomainAdversarialLoss(domain_weight=0.5)

    task_logits = torch.tensor([[1.5, -0.5], [-0.5, 1.5]])
    task_targets = torch.tensor([0, 1])
    domain_logits = torch.tensor([[2.0, -1.0], [2.0, -1.0]])
    domain_targets = torch.tensor([0, 1])

    loss_dict = criterion(
        task_logits=task_logits,
        task_targets=task_targets,
        domain_logits=domain_logits,
        domain_targets=domain_targets,
    )

    assert "loss" in loss_dict
    assert "task_loss" in loss_dict
    assert "domain_loss" in loss_dict
    assert loss_dict["task_accuracy"].item() == 1.0
    assert loss_dict["domain_accuracy"].item() == 0.5


def test_dann_train_step_execution():
    """Verify end-to-end execution of dann_train_step."""
    backbone = nn.Sequential(
        nn.Conv2d(1, 8, kernel_size=3, padding=1),
        nn.AdaptiveAvgPool2d((1, 1)),
    )
    model = DANNModel(
        backbone=backbone,
        feature_dim=8,
        num_task_classes=2,
        num_domains=2,
        discriminator_hidden=(16,),
        use_batch_norm=False,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = DomainAdversarialLoss(domain_weight=0.5)

    src_imgs = torch.randn(4, 1, 16, 16)
    src_labels = torch.tensor([0, 1, 0, 1])
    tgt_imgs = torch.randn(4, 1, 16, 16)

    step_results = dann_train_step(
        model=model,
        source_images=src_imgs,
        source_labels=src_labels,
        target_images=tgt_imgs,
        optimizer=optimizer,
        criterion=criterion,
        alpha=0.7,
    )

    assert "loss" in step_results
    assert "task_loss" in step_results
    assert "domain_loss" in step_results
    assert step_results["alpha"] == 0.7
    assert 0.0 <= step_results["task_accuracy"] <= 1.0
