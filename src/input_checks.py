"""Out-of-scope input checks (hazard H5).

These checks do not decide anything clinically. They raise warnings the UI
must show so the user knows the result falls outside what was validated.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

MIN_SHORT_SIDE_PX = 256
MAX_MEAN_SATURATION = 0.10  # radiographs are (near) grayscale

# Regions with >= 30 annotated lesions in the test split (docs/acceptance_criteria.md).
IN_SCOPE_REGIONS = {"hand": "Tangan", "leg": "Tungkai"}
OUT_OF_SCOPE_REGIONS = {
    "hip": "Panggul",
    "shoulder": "Bahu",
    "other": "Lainnya / tidak diketahui",
}


@dataclass
class InputWarning:
    code: str
    message: str


def mean_saturation(rgb: np.ndarray) -> float:
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        return 0.0
    hsv = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2HSV)
    return float(hsv[..., 1].mean() / 255.0)


def check_input(rgb: np.ndarray, region_key: str) -> list[InputWarning]:
    warnings: list[InputWarning] = []
    h, w = rgb.shape[:2]
    if min(h, w) < MIN_SHORT_SIDE_PX:
        warnings.append(
            InputWarning(
                "low_resolution",
                f"Resolusi rendah ({w}×{h} px). Sisi terpendek di bawah {MIN_SHORT_SIDE_PX} px; "
                "garis fraktur halus kemungkinan tidak terlihat oleh model.",
            )
        )
    sat = mean_saturation(rgb)
    if sat > MAX_MEAN_SATURATION:
        warnings.append(
            InputWarning(
                "not_radiograph",
                f"Citra berwarna (saturasi rata-rata {sat:.2f}). Model hanya divalidasi pada radiograf grayscale; "
                "hasil untuk foto atau citra non-X-ray tidak bermakna.",
            )
        )
    if region_key not in IN_SCOPE_REGIONS:
        label = OUT_OF_SCOPE_REGIONS.get(region_key, region_key)
        warnings.append(
            InputWarning(
                "out_of_scope_region",
                f"Region '{label}' berada di luar cakupan validasi. Data uji untuk region ini terlalu sedikit "
                "(< 30 lesi) sehingga performa model tidak diketahui.",
            )
        )
    return warnings
