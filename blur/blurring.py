"""Apply irreversible blur to face regions. Pure OpenCV/NumPy, ML-free."""

from __future__ import annotations

import cv2
import numpy as np

from .types import BBox

# Margin added around each face box before blurring, as a fraction of box size.
# Generous on purpose: detector boxes are tight and we'd rather over-blur.
DEFAULT_MARGIN = 0.35


def blur_region(
    frame: np.ndarray,
    bbox: BBox,
    margin_frac: float = DEFAULT_MARGIN,
    pixelate_blocks: int = 12,
) -> np.ndarray:
    """Pixelate bbox (expanded by margin) in-place; returns the frame.

    Pixelation (mosaic) rather than Gaussian: Gaussian blur is partially
    invertible by deconvolution; heavy downsampling destroys the information.
    """
    h, w = frame.shape[:2]
    box = bbox.expanded(margin_frac, w, h)
    if box.width <= 0 or box.height <= 0:
        return frame

    region = frame[box.y1 : box.y2, box.x1 : box.x2]
    blocks_w = max(1, min(pixelate_blocks, box.width))
    blocks_h = max(1, min(pixelate_blocks, box.height))
    small = cv2.resize(region, (blocks_w, blocks_h), interpolation=cv2.INTER_LINEAR)
    frame[box.y1 : box.y2, box.x1 : box.x2] = cv2.resize(
        small, (box.width, box.height), interpolation=cv2.INTER_NEAREST
    )
    return frame


def is_region_blurred(
    original: np.ndarray, processed: np.ndarray, bbox: BBox, margin_frac: float = 0.0
) -> bool:
    """Test helper / privacy verifier: did the region lose high-frequency detail?

    Compares Laplacian variance (sharpness) of the region in original vs
    processed. Used by the end-to-end privacy metric.
    """
    h, w = original.shape[:2]
    box = bbox.expanded(margin_frac, w, h)
    if box.area == 0:
        return True

    def sharpness(img: np.ndarray) -> float:
        region = img[box.y1 : box.y2, box.x1 : box.x2]
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY) if region.ndim == 3 else region
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    orig_sharp = sharpness(original)
    proc_sharp = sharpness(processed)
    if orig_sharp < 1e-6:  # flat region in the original; nothing to leak
        return True
    return proc_sharp < orig_sharp * 0.5
