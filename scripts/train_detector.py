#!/usr/bin/env python3
"""Fine-tune the YOLO fracture detector on a prepared (variant) dataset.

Used for the final-assignment retrain: starts from an existing checkpoint
(e.g. runs/detect/train-23/weights/best.pt) and trains a single-class
(nc=1) detector. Ultralytics transfers every shape-compatible weight and
re-initialises only the class-dependent head layers.

Example:
  python scripts/train_detector.py \
      --data experiments/ablation/no_blur/dataset.yaml \
      --weights runs/detect/train-23/weights/best.pt \
      --epochs 40 --imgsz 640 --batch 16 --name ft_no_blur_640

Resume an interrupted run (laptop shut down, crash) from its last epoch;
weights, optimizer, LR schedule and epoch counter come from last.pt:
  python scripts/train_detector.py --resume --name ft_no_blur_640
"""
import argparse
import json
import time
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", help="Ultralytics dataset yaml (required unless --resume)")
    p.add_argument("--weights", default="runs/detect/train-23/weights/best.pt")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="0")
    p.add_argument("--name", required=True)
    p.add_argument("--project", default="runs/detect")
    p.add_argument("--resume", action="store_true", help="Continue <project>/<name>/weights/last.pt")
    args = p.parse_args()
    if not args.resume and not args.data:
        p.error("--data is required unless --resume is given")

    from ultralytics import YOLO

    # Ultralytics 8.4 nests a *relative* project under its own runs/detect
    # (-> runs/detect/runs/detect/<name>), so always pass an absolute path.
    project_dir = Path(args.project).resolve()
    started = time.time()
    if args.resume:
        last = project_dir / args.name / "weights" / "last.pt"
        if not last.is_file():
            raise SystemExit(f"Tidak ada checkpoint untuk dilanjutkan: {last}")
        YOLO(str(last)).train(resume=True)
        print(f"Resumed {last}; wall clock this session {round((time.time() - started) / 3600, 2)} h")
        return
    model = YOLO(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        workers=args.workers,
        device=args.device,
        project=str(project_dir),
        name=args.name,
        exist_ok=True,
        seed=42,
        # Same augmentation policy as config.yaml (training.yolo.augmentation)
        degrees=15,
        fliplr=0.5,
        hsv_v=0.2,
        mosaic=1.0,
    )
    meta = {
        "name": args.name,
        "init_weights": args.weights,
        "data": args.data,
        "epochs_requested": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "patience": args.patience,
        "wall_clock_hours": round((time.time() - started) / 3600, 2),
    }
    out = project_dir / args.name / "run_meta.json"
    out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
