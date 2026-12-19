#!/usr/bin/env python3
"""Preprocessing ablation runner to lift detector recall.

Hypotheses tested (each variant re-preprocesses images, rebuilds the YOLO
dataset from the existing splits, and trains a short YOLO run):

  baseline      : CLAHE + Gaussian blur k=5, 640px  (current pipeline)
  no_blur       : CLAHE, NO blur, 640px             (blur may erase hairline fractures)
  no_blur_1024  : CLAHE, NO blur, 1024px            (median bbox is ~40x40px at 640 -> small-object gain)
  raw_1024      : no CLAHE, no blur, 1024px         (let the network learn contrast itself)

Each variant produces runs/detect/ablation_<name>/ with Ultralytics metrics
(results.csv). Compare metrics/recall(B) and mAP50 across variants.

Usage:
  python scripts/run_ablation.py --epochs 30                # run all variants
  python scripts/run_ablation.py --variants no_blur         # run one variant
  python scripts/run_ablation.py --dry-run                  # print plan only

Notes:
  - Splits are reused from data/splits/*.txt (relative image names are kept),
    so all variants train/validate on identical image sets: a fair ablation.
  - Short schedule (default 30 epochs) is for ranking variants, not final
    training. Re-train the winner with the full schedule afterwards.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import shutil

import yaml

VARIANTS = {
    "baseline": {"use_clahe": True, "gaussian_kernel": 5, "size": 640},
    "no_blur": {"use_clahe": True, "gaussian_kernel": 0, "size": 640},
    "no_blur_1024": {"use_clahe": True, "gaussian_kernel": 0, "size": 1024},
    "baseline_1024": {"use_clahe": True, "gaussian_kernel": 5, "size": 1024},
    "raw_1024": {"use_clahe": False, "gaussian_kernel": 0, "size": 1024},
}


def build_variant_dataset(name: str, spec: dict, args) -> Path:
    """Preprocess images and assemble a YOLO dataset folder for one variant."""
    from src.preprocessing import batch_process

    size = spec["size"]
    variant_root = Path(args.work_dir) / name
    images_dir = variant_root / f"images_{size}"
    print(f"[{name}] preprocessing -> {images_dir} (clahe={spec['use_clahe']}, blur_k={spec['gaussian_kernel']}, size={size})")
    batch_process(
        args.raw_images,
        str(images_dir),
        size=(size, size),
        gaussian_kernel=spec["gaussian_kernel"],
        use_clahe=spec["use_clahe"],
    )

    # Assemble images/labels per split, reusing existing split membership.
    labels_src = Path(args.labels_src)
    dataset_root = variant_root / "yolo"
    for split in ("train", "val", "test"):
        split_file = Path(args.splits_dir) / f"{split}.txt"
        img_out = dataset_root / "images" / split
        lbl_out = dataset_root / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        kept = missing = 0
        for line in split_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rel = Path(line)
            # split txts store paths under the original processed dir; keep only
            # the relative part (e.g. Fractured/IMG0000019.jpg) for this variant.
            for parent in (args.original_prefix, args.original_prefix.replace("\\", "/")):
                as_posix = rel.as_posix()
                if as_posix.startswith(parent.rstrip("/") + "/"):
                    rel = Path(as_posix[len(parent.rstrip("/")) + 1 :])
                    break
            src_img = images_dir / rel
            if not src_img.exists():
                missing += 1
                continue
            shutil.copy2(src_img, img_out / src_img.name)
            kept += 1
            src_lbl = labels_src / f"{src_img.stem}.txt"
            if src_lbl.exists():
                shutil.copy2(src_lbl, lbl_out / src_lbl.name)
        print(f"[{name}] {split}: images={kept} missing={missing}")

    data_yaml = {
        "path": str(dataset_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "fractured"},
    }
    yaml_path = variant_root / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    return yaml_path


def train_variant(name: str, spec: dict, data_yaml: Path, args) -> None:
    from ultralytics import YOLO

    model = YOLO(args.model)
    print(f"[{name}] training {args.model} for {args.epochs} epochs @ imgsz={spec['size']}")
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=spec["size"],
        batch=args.batch,
        device=args.device,
        degrees=15,
        fliplr=0.5,
        hsv_v=0.2,
        mosaic=1.0,
        project="runs/detect",
        name=f"ablation_{name}",
        exist_ok=True,
        seed=42,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=list(VARIANTS), help="Subset of variants to run.")
    p.add_argument("--raw-images", default="data/raw/images")
    p.add_argument("--labels-src", default="data/processed/labels_yolo")
    p.add_argument("--splits-dir", default="data/splits")
    p.add_argument("--original-prefix", default="data/processed/images_640", help="Path prefix used inside split txt files.")
    p.add_argument("--work-dir", default="experiments/ablation")
    p.add_argument("--model", default="yolov8m.pt")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dry-run", action="store_true", help="Print the plan without preprocessing/training.")
    p.add_argument("--skip-train", action="store_true", help="Only build datasets, skip YOLO training.")
    args = p.parse_args()

    print("Ablation plan:")
    for name in args.variants:
        spec = VARIANTS[name]
        print(f"  - {name}: clahe={spec['use_clahe']} blur_k={spec['gaussian_kernel']} imgsz={spec['size']}")
    if args.dry_run:
        return

    for name in args.variants:
        spec = VARIANTS[name]
        data_yaml = build_variant_dataset(name, spec, args)
        if not args.skip_train:
            train_variant(name, spec, data_yaml, args)

    print("\nDone. Compare runs/detect/ablation_*/results.csv (metrics/recall(B), mAP50).")


if __name__ == "__main__":
    main()
