#!/usr/bin/env python3
"""How often does the whole-image Grad-CAM++ heatmap point at the annotated fracture?

Measures the explanation the UI shows when the detector reports no finding
("seluruh citra" mode): ResNet50 classifier, Grad-CAM++ on layer4, target =
fracture class, input = the raw radiograph as uploaded (no CLAHE). The
box-guided mode is not measured here because it is restricted to detector
boxes by construction, so its localisation is the detector's.

Metrics on every test image that has at least one fracture box:
  * pointing game: the heatmap maximum lies inside an annotated box;
  * energy in box: share of heatmap mass inside the annotated boxes;
  * chance level: annotated box area / image area (what a uniformly random
    point or a flat heatmap would score).
95 % CIs: percentile bootstrap over images (1000 resamples, seed 0).
Defined before the numbers were looked at; the result is reported whatever it is.

  python scripts/eval_heatmap_localization.py --device 0
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json

import cv2
import numpy as np
import pandas  # noqa: F401  (import order: pandas before torch avoids a Windows crash)
import torch
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.classification_labels import load_label_map
from src.classifier_preprocess import preprocess_rgb_tensor
from src.evaluate_detection import load_region_map
from src.explainability import cam_for_model
from src.model import ResNetClassifier
from src.model_provenance import file_fingerprint, load_classifier_state_dict

CAM_SIZE = 224


def boxes_mask(label_path: Path, size: int) -> np.ndarray:
    mask = np.zeros((size, size), bool)
    for line in label_path.read_text(encoding="utf-8").split("\n"):
        parts = line.split()
        if len(parts) < 5:
            continue
        _, xc, yc, w, h = map(float, parts[:5])
        x1, x2 = int(np.floor((xc - w / 2) * size)), int(np.ceil((xc + w / 2) * size))
        y1, y2 = int(np.floor((yc - h / 2) * size)), int(np.ceil((yc + h / 2) * size))
        mask[max(0, y1):min(size, y2), max(0, x1):min(size, x2)] = True
    return mask


def boot_ci(values: np.ndarray, n: int = 1000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    stats = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n)]
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def summarise(rows: list[dict]) -> dict:
    hit = np.array([r["hit"] for r in rows], float)
    energy = np.array([r["energy_in_box"] for r in rows])
    area = np.array([r["box_area_fraction"] for r in rows])
    return {
        "n_images": len(rows),
        "pointing_game": {"value": float(hit.mean()), "ci95": boot_ci(hit)},
        "energy_in_box": {"value": float(energy.mean()), "ci95": boot_ci(energy)},
        "chance_level": float(area.mean()),
        "pointing_game_above_chance": bool(boot_ci(hit)[0] > area.mean()),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-images", default="data/yolo/images/test")
    p.add_argument("--labels", default="data/yolo/labels/test")
    p.add_argument("--raw", default="data/raw/images/Fractured")
    p.add_argument("--csv", default="data/raw/annotations/dataset.csv")
    p.add_argument("--weights", default="runs/classification_resnet50.pt")
    p.add_argument("--label-map", default="runs/classification_label_map.yaml")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="experiments/eval_heatmap")
    args = p.parse_args()

    device = torch.device(f"cuda:{args.device}" if args.device not in {"cpu", ""} and torch.cuda.is_available() else "cpu")
    model = ResNetClassifier(backbone="resnet50", num_classes=2, pretrained=False)
    model.load_state_dict(load_classifier_state_dict(args.weights))
    model = model.to(device).eval()
    labels = load_label_map(Path(args.label_map))
    frac_idx = labels[1] if labels else 0
    target_layer = model.net.layer4[-1]
    region_map = load_region_map(Path(args.csv))

    rows = []
    for img_path in sorted(Path(args.split_images).iterdir()):
        lab = Path(args.labels) / f"{img_path.stem}.txt"
        raw = Path(args.raw) / img_path.name
        if not lab.is_file() or not lab.read_text().strip() or not raw.is_file():
            continue
        bgr = cv2.imread(str(raw), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        tensor = preprocess_rgb_tensor(rgb, CAM_SIZE, device=device)
        cam = cam_for_model(model, tensor, target_layer, method="gradcam++", targets=[ClassifierOutputTarget(frac_idx)])
        mask = boxes_mask(lab, cam.shape[0])
        y, x = np.unravel_index(int(np.argmax(cam)), cam.shape)
        total = float(cam.sum())
        rows.append({
            "image": img_path.name,
            "region": region_map.get(img_path.name, "unknown"),
            "hit": bool(mask[y, x]),
            "energy_in_box": float(cam[mask].sum() / total) if total > 0 else 0.0,
            "box_area_fraction": float(mask.mean()),
        })

    result = {
        "method": "Grad-CAM++ (ResNet50 layer4, target fraktur), citra mentah, mode 'seluruh citra'",
        "classifier": file_fingerprint(Path(args.weights)),
        "overall": summarise(rows),
        "per_region": {r: summarise([x for x in rows if x["region"] == r])
                       for r in sorted({x["region"] for x in rows})},
        "per_image": rows,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    o = result["overall"]
    print(json.dumps({k: v for k, v in result.items() if k in ("overall",)}, indent=2))
    for r, s in result["per_region"].items():
        print(r, s["n_images"], round(s["pointing_game"]["value"], 3), round(s["chance_level"], 3))


if __name__ == "__main__":
    main()
