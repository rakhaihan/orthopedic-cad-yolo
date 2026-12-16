"""Evaluate the image-level fracture classifier (ResNet50) with bootstrap CIs.

The classifier is not the detector: it is used only to compute Grad-CAM
heatmaps on detector crops. Its discrimination is still evidence for the
claim that the explanation source is a competent model.

Usage:
  python -m src.evaluate_classifier --weights runs/classification_resnet50.pt \
      --split data/splits/test.txt --out experiments/eval_classifier --device cpu
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np


def bootstrap(stat_fn, y_true, y_score, n_boot=1000, seed=42):
    rng = random.Random(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        yt, ys = y_true[idx], y_score[idx]
        if len(set(yt.tolist())) < 2:
            continue
        vals.append(stat_fn(yt, ys))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default="runs/classification_resnet50.pt")
    p.add_argument("--label-map", default="runs/classification_label_map.yaml")
    p.add_argument("--split", default="data/splits/test.txt")
    p.add_argument("--out", default="experiments/eval_classifier")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--threshold", type=float, default=0.5, help="P(fracture) threshold for sens/spec")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    # pandas/sklearn before torch: see tests/conftest.py (Windows segfault).
    from sklearn.metrics import roc_auc_score
    import cv2
    import torch

    from src.classification_labels import load_label_map
    from src.classifier_preprocess import preprocess_rgb_tensor
    from src.model import ResNetClassifier
    from src.model_provenance import file_fingerprint, load_classifier_state_dict

    class_to_idx, fracture_idx = load_label_map(Path(args.label_map))
    device = torch.device(args.device)
    model = ResNetClassifier(backbone="resnet50", num_classes=2, pretrained=False)
    model.load_state_dict(load_classifier_state_dict(args.weights))
    model.eval().to(device)

    lines = [ln.strip() for ln in Path(args.split).read_text(encoding="utf-8").splitlines() if ln.strip()]
    y_true, y_score = [], []
    with torch.no_grad():
        for line in lines:
            path = Path(line)
            label_name = path.parent.name
            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
            x = preprocess_rgb_tensor(rgb, args.img_size, device=device)
            prob = torch.softmax(model(x)[0], dim=0)[fracture_idx].item()
            y_true.append(1 if class_to_idx[label_name] == fracture_idx else 0)
            y_score.append(prob)

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    auc = float(roc_auc_score(y_true, y_score))
    auc_ci = bootstrap(roc_auc_score, y_true, y_score, n_boot=args.n_boot)

    pred = (y_score >= args.threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    sens_fn = lambda yt, ys: float(((ys >= args.threshold) & (yt == 1)).sum() / max(1, (yt == 1).sum()))
    spec_fn = lambda yt, ys: float(((ys < args.threshold) & (yt == 0)).sum() / max(1, (yt == 0).sum()))

    result = {
        "weights": file_fingerprint(args.weights),
        "split": args.split,
        "n_images": int(len(y_true)),
        "n_fractured": int(y_true.sum()),
        "auc": {"value": auc, "ci95": list(auc_ci)},
        "threshold": args.threshold,
        "confusion": {"tp": tp, "fn": fn, "tn": tn, "fp": fp},
        "sensitivity": {"value": tp / max(1, tp + fn), "ci95": list(bootstrap(sens_fn, y_true, y_score, args.n_boot))},
        "specificity": {"value": tn / max(1, tn + fp), "ci95": list(bootstrap(spec_fn, y_true, y_score, args.n_boot))},
        "note": "Image-level classifier used only as Grad-CAM source on detector crops; not a diagnostic output.",
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("n_images", "auc", "sensitivity", "specificity")}, indent=2))


if __name__ == "__main__":
    main()
