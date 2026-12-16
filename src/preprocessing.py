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

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--size", type=int, nargs=2, default=[640, 640])
    parser.add_argument(
        "--gaussian-kernel",
        type=int,
        default=5,
        help="Odd kernel size for Gaussian denoising. Use 0 to disable blur (ablation).",
    )
    parser.add_argument("--no-clahe", action="store_true", help="Disable CLAHE contrast normalization (ablation).")
    parser.add_argument("--clahe-clip", type=float, default=2.0, help="CLAHE clip limit.")
    args = parser.parse_args()
    if args.gaussian_kernel > 1 and args.gaussian_kernel % 2 == 0:
        args.gaussian_kernel += 1
    batch_process(
        args.input,
        args.output,
        tuple(args.size),
        gaussian_kernel=args.gaussian_kernel,
        use_clahe=not args.no_clahe,
        clahe_clip_limit=args.clahe_clip,
    )
