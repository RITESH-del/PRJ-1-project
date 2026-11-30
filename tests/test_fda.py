"""Unit and property tests for Fourier Domain Adaptation (FDA)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from tb_detection_model.data.fda import (
    FDAAugmentor,
    extract_amplitude_and_phase,
    fourier_amplitude_mix,
    reconstruct_from_amplitude_and_phase,
)


def _make_synthetic_chest_xray(
    height: int = 128,
    width: int = 128,
    seed: int = 42,
    base_intensity: int = 60,
) -> np.ndarray:
    """Generate synthetic 2D chest-X-ray-like pattern with ribs and lungs."""
    rng = np.random.default_rng(seed)
    img = np.full((height, width), base_intensity, dtype=np.uint8)

    # Simulated lung fields (darker)
    ch, cw = height // 2, width // 2
    cv2.ellipse(
        img,
        (cw - width // 4, ch),
        (width // 6, height // 3),
        0,
        0,
        360,
        30,
        -1,
    )
    cv2.ellipse(
        img,
        (cw + width // 4, ch),
        (width // 6, height // 3),
        0,
        0,
        360,
        30,
        -1,
    )

    # Simulated ribs (horizontal high-frequency bars)
    for y in range(height // 4, 3 * height // 4, height // 12):
        cv2.line(
            img,
            (width // 8, y),
            (7 * width // 8, y + height // 24),
            180,
            2,
        )

    noise = rng.integers(-5, 5, size=(height, width), dtype=np.int16)
    noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return noisy


def test_fourier_amplitude_mix_identity_when_alpha_zero():
    """Verify output equals source when alpha=0 (no mixing)."""
    src = _make_synthetic_chest_xray(64, 64, seed=1, base_intensity=50)
    ref = _make_synthetic_chest_xray(64, 64, seed=2, base_intensity=120)

    mixed = fourier_amplitude_mix(src, ref, beta=0.08, alpha=0.0)
    assert mixed.shape == src.shape
    assert mixed.dtype == src.dtype
    np.testing.assert_array_equal(mixed, src)


def test_fourier_amplitude_mix_identity_when_beta_zero():
    """Verify output equals source when beta=0 (zero window size)."""
    src = _make_synthetic_chest_xray(64, 64, seed=1, base_intensity=50)
    ref = _make_synthetic_chest_xray(64, 64, seed=2, base_intensity=120)

    mixed = fourier_amplitude_mix(src, ref, beta=0.0, alpha=0.5)
    assert mixed.shape == src.shape
    assert mixed.dtype == src.dtype
    np.testing.assert_array_equal(mixed, src)


def test_fourier_amplitude_mix_identity_when_src_is_ref():
    """Verify output equals source when source and reference are identical."""
    src = _make_synthetic_chest_xray(64, 64, seed=10)

    mixed = fourier_amplitude_mix(src, src, beta=0.05, alpha=0.5)
    assert mixed.shape == src.shape
    assert mixed.dtype == src.dtype
    np.testing.assert_array_equal(mixed, src)


def test_fourier_amplitude_mix_uint8_preserves_range_and_dtype():
    """Verify uint8 input yields uint8 output in [0, 255]."""
    src = _make_synthetic_chest_xray(80, 80, seed=11, base_intensity=40)
    ref = _make_synthetic_chest_xray(80, 80, seed=12, base_intensity=160)

    mixed = fourier_amplitude_mix(src, ref, beta=0.05, alpha=0.5)
    assert mixed.dtype == np.uint8
    assert mixed.shape == (80, 80)
    assert int(mixed.min()) >= 0
    assert int(mixed.max()) <= 255


def test_fourier_amplitude_mix_float32_preserves_dtype():
    """Verify float32 input preserves float32 dtype and range."""
    src = (
        _make_synthetic_chest_xray(64, 64, seed=21).astype(np.float32) / 255.0
    )
    ref = (
        _make_synthetic_chest_xray(64, 64, seed=22).astype(np.float32) / 255.0
    )

    mixed = fourier_amplitude_mix(src, ref, beta=0.05, alpha=0.6)
    assert mixed.dtype == np.float32
    assert mixed.shape == (64, 64)
    assert float(mixed.min()) >= 0.0
    assert float(mixed.max()) <= 1.0


def test_phase_preservation():
    """Verify phase spectrum is strictly preserved from source."""
    src = _make_synthetic_chest_xray(64, 64, seed=31).astype(np.float64)
    ref = _make_synthetic_chest_xray(64, 64, seed=32).astype(np.float64)

    mixed = fourier_amplitude_mix(
        src,
        ref,
        beta=0.05,
        alpha=0.5,
        clip=False,
    )

    f_src = np.fft.fftshift(np.fft.fft2(src))
    f_mixed = np.fft.fftshift(np.fft.fft2(mixed))

    phase_src = np.angle(f_src)
    phase_mixed = np.angle(f_mixed)
    amp_src = np.abs(f_src)

    # Significant spectral components should have identical phase
    significant = amp_src > (1e-3 * float(np.max(amp_src)))
    phase_diff = np.abs(np.angle(np.exp(1j * (phase_mixed - phase_src))))
    assert float(np.mean(phase_diff[significant])) < 1e-4


def test_high_frequency_edge_preservation():
    """Verify high-frequency edges are preserved after FDA."""
    src = _make_synthetic_chest_xray(128, 128, seed=41, base_intensity=40)
    ref = _make_synthetic_chest_xray(128, 128, seed=42, base_intensity=150)

    mixed = fourier_amplitude_mix(src, ref, beta=0.03, alpha=0.7)

    # Sobel edge filter on source and mixed images
    sobel_src = cv2.Sobel(src.astype(np.float32), cv2.CV_32F, 1, 1, ksize=3)
    sobel_mixed = cv2.Sobel(
        mixed.astype(np.float32), cv2.CV_32F, 1, 1, ksize=3
    )

    # Relative difference on high-frequency edges should be small (< 10%)
    edge_diff = np.abs(sobel_src - sobel_mixed)
    max_edge = float(np.max(np.abs(sobel_src)))
    assert float(np.mean(edge_diff)) / max_edge < 0.10


def test_low_frequency_amplitude_shifts_towards_reference():
    """Verify DC/low-frequency component shifts toward reference."""
    src = np.full((64, 64), 50.0, dtype=np.float32)
    ref = np.full((64, 64), 150.0, dtype=np.float32)

    mixed = fourier_amplitude_mix(src, ref, beta=0.05, alpha=0.5)

    # Mean intensity is the DC component (freq 0,0)
    assert np.isclose(float(np.mean(mixed)), 100.0, atol=1.0)


def test_full_swap_when_alpha_one():
    """Verify full low-frequency swap when alpha=1.0."""
    src = np.full((64, 64), 40.0, dtype=np.float32)
    ref = np.full((64, 64), 140.0, dtype=np.float32)

    mixed = fourier_amplitude_mix(src, ref, beta=0.05, alpha=1.0)
    assert np.isclose(float(np.mean(mixed)), 140.0, atol=1.0)


def test_fourier_amplitude_mix_3d_hwc():
    """Verify 3D HWC (e.g. RGB) image processing."""
    src = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    ref = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)

    mixed = fourier_amplitude_mix(src, ref, beta=0.05, alpha=0.5)
    assert mixed.shape == (64, 64, 3)
    assert mixed.dtype == np.uint8


def test_fourier_amplitude_mix_3d_chw():
    """Verify 3D CHW (e.g. PyTorch format) image processing."""
    src = np.random.rand(3, 64, 64).astype(np.float32)
    ref = np.random.rand(3, 64, 64).astype(np.float32)

    mixed = fourier_amplitude_mix(src, ref, beta=0.05, alpha=0.5)
    assert mixed.shape == (3, 64, 64)
    assert mixed.dtype == np.float32


def test_validation_errors():
    """Verify error checking for invalid arguments."""
    src = np.zeros((32, 32), dtype=np.uint8)
    ref = np.zeros((32, 32), dtype=np.uint8)

    # Non-numpy input
    with pytest.raises(TypeError, match="img_src must be a numpy.ndarray"):
        fourier_amplitude_mix([[1, 2]], ref)

    with pytest.raises(TypeError, match="img_ref must be a numpy.ndarray"):
        fourier_amplitude_mix(src, [[1, 2]])

    # Shape mismatch
    with pytest.raises(ValueError, match="does not match"):
        fourier_amplitude_mix(src, np.zeros((64, 64), dtype=np.uint8))

    # Unsupported dimensions (1D or 4D)
    with pytest.raises(ValueError, match="Only 2D or 3D"):
        fourier_amplitude_mix(np.zeros(10), np.zeros(10))

    # Invalid beta range
    with pytest.raises(ValueError, match="beta must be within"):
        fourier_amplitude_mix(src, ref, beta=-0.1)

    with pytest.raises(ValueError, match="beta must be within"):
        fourier_amplitude_mix(src, ref, beta=0.6)

    # Invalid alpha range
    with pytest.raises(ValueError, match="alpha must be within"):
        fourier_amplitude_mix(src, ref, alpha=-0.1)

    with pytest.raises(ValueError, match="alpha must be within"):
        fourier_amplitude_mix(src, ref, alpha=1.2)


def test_extract_and_reconstruct_amplitude_phase():
    """Verify decomposition and exact reconstruction."""
    img = _make_synthetic_chest_xray(64, 64, seed=51).astype(np.float64)
    amp, phase = extract_amplitude_and_phase(img)

    reconstructed = reconstruct_from_amplitude_and_phase(
        amp, phase, orig_dtype=np.float64
    )
    np.testing.assert_allclose(img, reconstructed, atol=1e-10)


def test_fda_augmentor():
    """Verify FDAAugmentor pipeline with pool of references."""
    pool = [
        _make_synthetic_chest_xray(64, 64, seed=100, base_intensity=40),
        _make_synthetic_chest_xray(64, 64, seed=101, base_intensity=120),
        _make_synthetic_chest_xray(64, 64, seed=102, base_intensity=180),
    ]

    augmentor = FDAAugmentor(
        reference_images=pool,
        beta_range=(0.02, 0.06),
        alpha_range=(0.3, 0.7),
        p=1.0,
        seed=42,
    )

    query = _make_synthetic_chest_xray(64, 64, seed=200, base_intensity=60)
    augmented = augmentor(query)

    assert augmented.shape == query.shape
    assert augmented.dtype == query.dtype
    # Augmented image should differ from original query
    assert not np.array_equal(augmented, query)


def test_fda_augmentor_empty_pool_raises():
    """Verify empty reference pool raises ValueError."""
    with pytest.raises(ValueError, match="cannot be empty"):
        FDAAugmentor(reference_images=[])


def test_fda_augmentor_resizes_mismatched_reference():
    """Verify mismatched spatial dimensions for reference are resized."""
    pool = [np.ones((96, 96), dtype=np.uint8) * 150]
    augmentor = FDAAugmentor(reference_images=pool, p=1.0, seed=7)

    query = np.ones((64, 64), dtype=np.uint8) * 50
    augmented = augmentor(query)

    assert augmented.shape == (64, 64)
    assert augmented.dtype == np.uint8
