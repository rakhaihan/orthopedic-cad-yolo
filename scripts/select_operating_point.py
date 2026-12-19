#!/usr/bin/env python3
"""Validation-split model comparison and operating-threshold selection.

For every candidate detector (weights + the validation images preprocessed the
same way it was trained), compute Sens@1FPPI on the VALIDATION split and the
score threshold that maximises lesion sensitivity at <= --max-fppi. The test
split is never touched here (see docs/acceptance_criteria.md).

Writes experiments/model_selection/val_comparison.json and .md.

Example:
  python scripts/select_operating_point.py \
    --candidate train-23 runs/detect/train-23/weights/best.pt data/yolo \
    --candidate ft_no_blur_640 runs/detect/ft_no_blur_640/weights/best.pt experiments/ablation/no_blur/yolo
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidate", nargs=3, action="append", metavar=("NAME", "WEIGHTS", "YOLO_ROOT"), required=True)
    p.add_argument("--csv", default="data/raw/annotations/dataset.csv")
    p.add_argument("--max-fppi", type=float, default=1.0)
    p.add_argument("--imgsz", type=int, nargs="*", default=None, help="Optional per-candidate inference size")
    p.add_argument("--tta", type=int, nargs="*", default=None, help="Optional per-candidate test-time augmentation (0/1)")
    p.add_argument("--device", default="")
    p.add_argument("--out", default="experiments/model_selection")
    args = p.parse_args()

    from src.evaluate_detection import (
        average_precision,
        collect_images,
        froc_curve,
        load_region_map,
        operating_point,
        select_threshold_at_fppi,
        sensitivity_at_fppi,
    )

    region_map = load_region_map(Path(args.csv))
    rows = []
    for i, (name, weights, root) in enumerate(args.candidate):
        imgsz = args.imgsz[i] if args.imgsz and i < len(args.imgsz) else None
        tta = bool(args.tta[i]) if args.tta and i < len(args.tta) else False
        print(f"[{name}] validating {weights} on {root}/images/val (imgsz={imgsz or 'model default'}, tta={tta}) ...")
        images = collect_images(
            weights,
            Path(root) / "images" / "val",
            Path(root) / "labels" / "val",
            region_map,
            conf=0.01,
            device=args.device,
            iou_thresh=0.5,
            imgsz=imgsz,
            augment=tta,
        )
        _, sens, fppi = froc_curve(images)
        thr = select_threshold_at_fppi(images, args.max_fppi)
        rows.append(
            {
                "name": name,
                "weights": weights,
                "data_root": root,
                "imgsz": imgsz,
                "tta": tta,
                "val_ap50": average_precision(images),
                "val_sens_at_fppi": sensitivity_at_fppi(sens, fppi),
                "operating_threshold": thr,
                "val_at_operating_threshold": operating_point(images, thr),
            }
        )

    best = max(rows, key=lambda r: r["val_sens_at_fppi"].get(str(args.max_fppi), 0.0))
    result = {"max_fppi": args.max_fppi, "selected": best["name"], "candidates": rows}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "val_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    key = str(args.max_fppi)
    lines = [
        "# Perbandingan model pada split validasi",
        "",
        f"Kriteria pemilihan: sensitivitas lesi pada {args.max_fppi} FPPI (validasi). Test set tidak dipakai.",
        "",
        "| Model | imgsz | TTA | AP@0.5 val | Sens@0.5FPPI | Sens@1FPPI | Sens@2FPPI | Ambang operasi | Sens / FPPI pada ambang |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        s = r["val_sens_at_fppi"]
        op = r["val_at_operating_threshold"]
        lines.append(
            f"| {r['name']}{' **(terpilih)**' if r is best else ''} | {r['imgsz'] or 640} | {'ya' if r['tta'] else 'tidak'} | {r['val_ap50']:.3f} | "
            f"{s.get('0.5', np.nan):.3f} | {s.get(key, np.nan):.3f} | {s.get('2.0', np.nan):.3f} | "
            f"{r['operating_threshold']:.3f} | {op['lesion_sensitivity']:.3f} / {op['fppi']:.3f} |"
        )
    (out / "val_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
