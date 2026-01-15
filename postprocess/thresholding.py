from __future__ import annotations

import numpy as np

try:
    import cv2  # type: ignore
except Exception as exc:  # pragma: no cover
    raise ImportError(
        "OpenCV (cv2) is required for Sauvola thresholding in this project. "
        "Install it with: pip install opencv-python"
    ) from exc


_DEFAULT_K = 0.5
_DEFAULT_R = 128.0


def _resolve_param(value: float, default: float) -> float:
    """Match the requested 'ImageJ-like' parameter behavior.

    The user-facing spec is:
    - If the parameter is 0, keep the default.
    - If the parameter is any other number, override the default.
    """

    return default if value == 0 else float(value)


def sauvola_threshold(
    image: np.ndarray,
    *,
    radius: int = 15,
    k: float = 0.0,
    r: float = 0.0,
    border_type: int = cv2.BORDER_REPLICATE,
) -> np.ndarray:
    r"""Compute the per-pixel Sauvola threshold.

    Sauvola's method (a variation of Niblack's) computes a local threshold $T$:

    $$T = m \cdot \left(1 + k \cdot \left(\frac{s}{R} - 1\right)\right)$$

    Where $m$ and $s$ are the local mean and standard deviation over a
    (2*radius+1) x (2*radius+1) window.

    Parameter behavior (per your spec):
    - k defaults to 0.5, but passing k=0 keeps the default.
    - r defaults to 128, but passing r=0 keeps the default.

    Args:
        image: 2D grayscale image (uint8/uint16/float).
        radius: Window radius (window size = 2*radius+1). Must be >= 1.
        k: Sauvola k parameter (0 -> default 0.5).
        r: Sauvola R parameter (0 -> default 128).
        border_type: OpenCV border mode for local statistics.

    Returns:
        A float32 array of thresholds with the same HxW shape as image.
    """

    if image.ndim != 2:
        raise ValueError(f"sauvola_threshold expects a 2D grayscale image, got shape={image.shape}")

    if radius < 1:
        raise ValueError(f"radius must be >= 1, got {radius}")

    k_eff = _resolve_param(k, _DEFAULT_K)
    r_eff = _resolve_param(r, _DEFAULT_R)

    win = 2 * int(radius) + 1

    img = image.astype(np.float32, copy=False)

    mean = cv2.boxFilter(
        img,
        ddepth=-1,
        ksize=(win, win),
        normalize=True,
        borderType=border_type,
    )
    mean_sq = cv2.boxFilter(
        img * img,
        ddepth=-1,
        ksize=(win, win),
        normalize=True,
        borderType=border_type,
    )

    var = mean_sq - mean * mean
    var = np.maximum(var, 0.0)
    std = np.sqrt(var)

    thresh = mean * (1.0 + k_eff * ((std / r_eff) - 1.0))
    return thresh.astype(np.float32, copy=False)


def sauvola_binarize(
    image: np.ndarray,
    *,
    radius: int = 15,
    k: float = 0.0,
    r: float = 0.0,
    object_value: int = 255,
    background_value: int = 0,
    border_type: int = cv2.BORDER_REPLICATE,
) -> np.ndarray:
    """Binarize an image using Sauvola thresholding.

    Implements:
        pixel = ( pixel > mean * ( 1 + k * ( standard_deviation / r - 1 ) ) )
                ? object : background

    Args:
        image: 2D grayscale image.
        radius: Window radius.
        k: Parameter 1 (0 -> default 0.5).
        r: Parameter 2 (0 -> default 128).
        object_value: Output value for foreground/object pixels.
        background_value: Output value for background pixels.
        border_type: OpenCV border mode.

    Returns:
        uint8 binary image.
    """

    thresh = sauvola_threshold(image, radius=radius, k=k, r=r, border_type=border_type)
    img = image.astype(np.float32, copy=False)

    out = np.where(img > thresh, object_value, background_value)
    return out.astype(np.uint8, copy=False)
