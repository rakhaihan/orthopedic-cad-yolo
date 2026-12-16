from __future__ import annotations

import os
import argparse
from pathlib import Path
import cv2
from src.utils import ensure_dir
from typing import Tuple

def apply_clahe_gray(img, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)):
    """Apply CLAHE on grayscale image for better local contrast."""
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(img)

def process_image(
    in_path: Path,
    out_path: Path,
    size: Tuple[int, int] = (640, 640),
    gaussian_kernel: int = 5,
    use_clahe: bool = True,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid_size: Tuple[int, int] = (8, 8),
):
    """Read, optionally denoise/normalize contrast, resize, and save image.

    gaussian_kernel <= 1 disables blur (important ablation: blur can erase
    hairline-fracture high-frequency detail).
    """
    img = cv2.imread(str(in_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Cannot read {in_path}")
    if use_clahe:
        img = apply_clahe_gray(img, clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid_size)
    elif len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if gaussian_kernel > 1:
        img = cv2.GaussianBlur(img, (gaussian_kernel, gaussian_kernel), 0)
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    # Keep detector input channel-compatible with RGB backbones.
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.imwrite(str(out_path), img)

def batch_process(
    input_dir: str,
    output_dir: str,
    size: Tuple[int, int] = (640, 640),
    gaussian_kernel: int = 5,
    exts=(".jpg", ".png", ".jpeg"),
    use_clahe: bool = True,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid_size: Tuple[int, int] = (8, 8),
):
    ensure_dir(output_dir)
    for root, _, files in os.walk(input_dir):
        for fn in files:
            if fn.lower().endswith(exts):
                in_path = Path(root) / fn
                rel = in_path.relative_to(input_dir)
                out_path = Path(output_dir) / rel
                out_path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    process_image(
                        in_path,
                        out_path,
                        size,
                        gaussian_kernel=gaussian_kernel,
                        use_clahe=use_clahe,
                        clahe_clip_limit=clahe_clip_limit,
                        clahe_tile_grid_size=clahe_tile_grid_size,
                    )
                except Exception as e:
                    print("Error processing", in_path, e)

def load_preprocessing_config(config_path: str | None) -> dict:
    """Read the `preprocessing` block of config.yaml (empty dict if absent)."""
    if not config_path or not Path(config_path).exists():
        return {}
    import yaml

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg.get("preprocessing", {}) or {}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess X-ray images. Defaults come from config.yaml; CLI flags override them."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default="config.yaml", help="Project config providing preprocessing defaults.")
    parser.add_argument("--size", type=int, nargs=2, default=None)
    parser.add_argument(
        "--gaussian-kernel",
        type=int,
        default=None,
        help="Odd kernel size for Gaussian denoising. Use 0 to disable blur (ablation).",
    )
    parser.add_argument("--no-clahe", action="store_true", help="Disable CLAHE contrast normalization (ablation).")
    parser.add_argument("--clahe-clip", type=float, default=None, help="CLAHE clip limit.")
    args = parser.parse_args()

    pcfg = load_preprocessing_config(args.config)
    size = tuple(args.size or pcfg.get("target_size", [640, 640]))
    kernel = args.gaussian_kernel if args.gaussian_kernel is not None else int(pcfg.get("gaussian_kernel_size", 5))
    if kernel > 1 and kernel % 2 == 0:
        kernel += 1
    use_clahe = not args.no_clahe and bool(pcfg.get("use_clahe", True))
    clip = args.clahe_clip if args.clahe_clip is not None else float(pcfg.get("clahe_clip_limit", 2.0))
    tile = tuple(pcfg.get("clahe_tile_grid_size", [8, 8]))
    print(f"Preprocessing: size={size} clahe={use_clahe} clip={clip} tile={tile} blur_k={kernel}")
    batch_process(
        args.input,
        args.output,
        size,
        gaussian_kernel=kernel,
        use_clahe=use_clahe,
        clahe_clip_limit=clip,
        clahe_tile_grid_size=tile,
    )
