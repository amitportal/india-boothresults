"""Fast Pillow + NumPy projection-variance table deskewing for tilted Form 20 scans."""

from __future__ import annotations

import numpy as np
from PIL import Image


def estimate_skew_angle(img: Image.Image, max_angle: float = 7.0) -> float:
    """Estimate dominant horizontal table-line skew angle in degrees via projection variance."""
    gray = img.convert("L")
    w, h = gray.size
    scale = min(1.0, 900.0 / max(1, max(w, h)))
    if scale < 1.0:
        gray = gray.resize((max(32, int(w * scale)), max(32, int(h * scale))), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32)
    # Emphasize dark horizontal table lines and text rows against white page background
    thresh = float(np.percentile(arr, 25))
    ink = (arr < min(210.0, thresh + 25.0)).astype(np.float32)
    if float(ink.mean()) < 0.005:
        return 0.0

    def _score(angle: float) -> float:
        rot = Image.fromarray((ink * 255).astype(np.uint8)).rotate(
            angle, resample=Image.Resampling.BILINEAR, fillcolor=0
        )
        proj = np.asarray(rot, dtype=np.float32).sum(axis=1)
        return float(np.var(proj))

    coarse_angles = np.arange(-max_angle, max_angle + 0.01, 0.5)
    best_a = float(max(coarse_angles, key=_score))
    fine_angles = np.arange(best_a - 0.5, best_a + 0.51, 0.1)
    best_fine = float(max(fine_angles, key=_score))
    return round(best_fine, 2)


def deskew_pil_image(
    img: Image.Image, *, max_angle: float = 7.0, min_abs_angle: float = 0.4
) -> tuple[Image.Image, float]:
    """Rotate skewed Form 20 page/crop upright when estimated skew exceeds `min_abs_angle`."""
    angle = estimate_skew_angle(img, max_angle=max_angle)
    if abs(angle) < min_abs_angle:
        return img, 0.0
    rotated = img.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=True,
        fillcolor="white" if img.mode == "RGB" else 255,
    )
    return rotated, angle
