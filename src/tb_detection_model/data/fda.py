"""Fourier Domain Adaptation (FDA) for cross-cohort chest X-ray adaptation.

FDA (Yang & Soatto, CVPR 2020) adapts the style and radiometric distribution
of source images toward a reference distribution without requiring task
labels or adversarial optimization.

In digital radiography, low spatial frequencies in the 2D Fourier amplitude
spectrum capture sensor gain, detector contrast, global illumination, and
cohort-specific radiometric signatures. The phase spectrum and high spatial
frequencies encode anatomical morphology, rib cage boundaries, parenchymal
texture, and pathological lesion borders.

By linearly interpolating low-frequency amplitude spectra while preserving
the source image's phase spectrum, FDA aligns domain characteristics across
hospital cohorts with zero degradation of anatomical or diagnostic detail.
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np


def _validate_inputs(
    img_src: np.ndarray,
    img_ref: np.ndarray,
    beta: float,
    alpha: float,
) -> None:
    """Validate image types, shapes, and hyperparameter ranges."""
    if not isinstance(img_src, np.ndarray):
        raise TypeError(
            f"img_src must be a numpy.ndarray, got {type(img_src).__name__}"
        )
    if not isinstance(img_ref, np.ndarray):
        raise TypeError(
            f"img_ref must be a numpy.ndarray, got {type(img_ref).__name__}"
        )
    if img_src.shape != img_ref.shape:
        raise ValueError(
            f"img_src shape {img_src.shape} does not match "
            f"img_ref shape {img_ref.shape}"
        )
    if img_src.ndim not in (2, 3):
        raise ValueError(
            f"Only 2D or 3D images are supported, got {img_src.ndim}D array"
        )
    if not 0.0 <= beta <= 0.5:
        raise ValueError(
            f"beta must be within [0.0, 0.5], got {beta}"
        )
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(
            f"alpha must be within [0.0, 1.0], got {alpha}"
        )


def _determine_spatial_axes(
    ndim: int,
    shape: tuple[int, ...],
) -> tuple[int, int]:
    """Determine spatial (height, width) axes for 2D or 3D arrays."""
    if ndim == 2:
        return (0, 1)
    if shape[0] in (1, 3, 4) and shape[0] < min(shape[1], shape[2]):
        return (1, 2)
    return (0, 1)


def _create_low_frequency_mask(
    shape: tuple[int, ...],
    axes: tuple[int, int],
    beta: float,
) -> np.ndarray:
    """Create a centered boolean mask covering the low-frequency window."""
    h_dim, w_dim = axes
    height, width = shape[h_dim], shape[w_dim]
    mask_2d = np.zeros((height, width), dtype=bool)

    if beta <= 0.0:
        if len(shape) == 3:
            expand_axis = 0 if axes == (1, 2) else 2
            return np.broadcast_to(
                np.expand_dims(mask_2d, axis=expand_axis), shape
            )
        return mask_2d

    c_h, c_w = height // 2, width // 2
    b_h = int(round(height * beta))
    b_w = int(round(width * beta))
    h1 = max(0, c_h - b_h)
    h2 = min(height, c_h + b_h)
    w1 = max(0, c_w - b_w)
    w2 = min(width, c_w + b_w)
    mask_2d[h1:h2, w1:w2] = True

    if len(shape) == 3:
        expand_axis = 0 if axes == (1, 2) else 2
        return np.broadcast_to(
            np.expand_dims(mask_2d, axis=expand_axis), shape
        )
    return mask_2d


def _postprocess_mixed_image(
    reconstructed: np.ndarray,
    orig_dtype: np.dtype,
    orig_min: float,
    orig_max: float,
    clip: bool = True,
) -> np.ndarray:
    """Format and optionally clip reconstructed spatial image."""
    if np.issubdtype(orig_dtype, np.integer):
        info = np.iinfo(orig_dtype)
        rounded = np.round(reconstructed)
        return np.clip(rounded, info.min, info.max).astype(orig_dtype)

    if clip and orig_min >= 0.0 and orig_max <= 1.0:
        return np.clip(reconstructed, 0.0, 1.0).astype(orig_dtype)

    return reconstructed.astype(orig_dtype)


def fourier_amplitude_mix(
    img_src: np.ndarray,
    img_ref: np.ndarray,
    beta: float = 0.05,
    alpha: float = 0.5,
    clip: bool = True,
) -> np.ndarray:
    """Swap low-frequency amplitude spectrum of source image with reference.

    Preserves high-frequency spatial details and anatomical phase spectrum
    of the source image while adapting low-frequency style, illumination,
    and radiometric contrast toward the reference image.

    Args:
        img_src: Source image as 2D (H, W) or 3D numpy array.
        img_ref: Reference image with identical shape to img_src.
        beta: Central frequency window size multiplier in [0.0, 0.5].
        alpha: Amplitude interpolation factor in [0.0, 1.0]. 1.0 replaces
            the low frequencies completely with reference amplitudes;
            0.5 blends source and reference equally.
        clip: If True, clips integer arrays to valid range and floats
            in [0, 1] to [0.0, 1.0].

    Returns:
        Adapted image matching the source shape and data type.
    """
    _validate_inputs(img_src, img_ref, beta, alpha)

    if beta == 0.0 or alpha == 0.0 or img_src is img_ref:
        return img_src.copy()

    orig_dtype = img_src.dtype
    orig_min = float(np.min(img_src))
    orig_max = float(np.max(img_src))

    axes = _determine_spatial_axes(img_src.ndim, img_src.shape)
    fft_src = np.fft.fftshift(np.fft.fft2(img_src, axes=axes), axes=axes)
    fft_ref = np.fft.fftshift(np.fft.fft2(img_ref, axes=axes), axes=axes)

    amp_src = np.abs(fft_src)
    phase_src = np.angle(fft_src)
    amp_ref = np.abs(fft_ref)

    mask = _create_low_frequency_mask(img_src.shape, axes, beta)
    amp_mixed = np.where(
        mask,
        (1.0 - alpha) * amp_src + alpha * amp_ref,
        amp_src,
    )

    fft_reconstructed = amp_mixed * np.exp(1j * phase_src)
    spatial_reconstructed = np.real(
        np.fft.ifft2(
            np.fft.ifftshift(fft_reconstructed, axes=axes),
            axes=axes,
        )
    )

    return _postprocess_mixed_image(
        spatial_reconstructed,
        orig_dtype,
        orig_min,
        orig_max,
        clip=clip,
    )


def extract_amplitude_and_phase(
    image: np.ndarray,
    axes: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Decompose image into centered Fourier amplitude and phase spectra."""
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a numpy.ndarray")
    if axes is None:
        axes = _determine_spatial_axes(image.ndim, image.shape)
    shifted = np.fft.fftshift(np.fft.fft2(image, axes=axes), axes=axes)
    return np.abs(shifted), np.angle(shifted)


def reconstruct_from_amplitude_and_phase(
    amplitude: np.ndarray,
    phase: np.ndarray,
    axes: tuple[int, int] | None = None,
    orig_dtype: np.dtype = np.float32,
) -> np.ndarray:
    """Reconstruct spatial image from centered Fourier amplitude and phase."""
    if amplitude.shape != phase.shape:
        raise ValueError("amplitude and phase shapes must match")
    if axes is None:
        axes = _determine_spatial_axes(amplitude.ndim, amplitude.shape)
    fft_complex = amplitude * np.exp(1j * phase)
    spatial = np.real(
        np.fft.ifft2(
            np.fft.ifftshift(fft_complex, axes=axes),
            axes=axes,
        )
    )
    return spatial.astype(orig_dtype)


class FDAAugmentor:
    """Fourier Domain Adaptation augmentor with reference image pool."""

    def __init__(
        self,
        reference_images: Sequence[np.ndarray],
        beta_range: tuple[float, float] = (0.01, 0.08),
        alpha_range: tuple[float, float] = (0.2, 0.8),
        p: float = 0.5,
        seed: int | None = None,
    ) -> None:
        if not reference_images:
            raise ValueError("reference_images pool cannot be empty")
        self.reference_images = list(reference_images)
        self.beta_range = beta_range
        self.alpha_range = alpha_range
        self.p = p
        self._rng = np.random.default_rng(seed)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Apply random FDA with probability p."""
        if self._rng.random() > self.p:
            return image
        idx = int(self._rng.integers(0, len(self.reference_images)))
        ref = self.reference_images[idx]
        if ref.shape[:2] != image.shape[:2]:
            ref = cv2.resize(
                ref,
                (image.shape[1], image.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        beta = float(self._rng.uniform(*self.beta_range))
        alpha = float(self._rng.uniform(*self.alpha_range))
        return fourier_amplitude_mix(image, ref, beta=beta, alpha=alpha)
