"""Proper detection evaluation for the fracture CAD system.

Computes, on a YOLO-format split (default: test):
  - AP@0.5 (all-point interpolation) with bootstrap 95% CI over images
  - FROC curve: sensitivity vs. false positives per image (FPPI)
  - Sensitivity at clinical FPPI operating points (0.125..8) + CI
  - Image-level sensitivity/specificity (any-detection vs. any-GT) + CI
  - All of the above stratified per anatomy region (from dataset.csv)

This is the technical prerequisite for the reader study in
docs/protocol_reader_study.md: FROC / sensitivity-at-FPPI are the standard
reporting metrics for CAD systems (cf. LUNA16, CAD literature), and bootstrap
CIs are required to claim any difference between configurations.

Usage:
  python -m src.evaluate_detection \
      --weights runs/detect/train-23/weights/best.pt \
      --images data/yolo/images/test --labels data/yolo/labels/test \
      --csv data/raw/annotations/dataset.csv \
      --out experiments/eval_detection

Outputs in --out: metrics.json, report.md, froc.png
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
REGION_COLUMNS = ("hand", "leg", "hip", "shoulder", "mixed")
FPPI_POINTS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------
@dataclass
class ImageEval:
    """Per-image ground truth and predictions (xyxy absolute pixels)."""

    name: str
    gt: np.ndarray  # (G, 4)
    pred: np.ndarray  # (P, 4)
    scores: np.ndarray  # (P,)
    region: str = "unknown"
    # filled by matching:
    tp_flags: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    gt_matched_score: np.ndarray = field(default_factory=lambda: np.zeros(0))


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------
def load_region_map(csv_path: Path | None) -> dict[str, str]:
    region_map: dict[str, str] = {}
    if not csv_path or not csv_path.exists():
        return region_map
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = Path(row.get("image_id") or row.get("file_name") or "").name
            region = "unknown"
            for col in REGION_COLUMNS:
                if row.get(col, "0").strip() == "1":
                    region = col
                    break
            region_map[name] = region
            region_map[Path(name).stem] = region
    return region_map


def load_yolo_labels(label_path: Path, img_w: int, img_h: int) -> np.ndarray:
    """Read YOLO txt -> (N,4) xyxy pixels. Missing/empty file -> (0,4)."""
    boxes = []
    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            _, xc, yc, w, h = (float(v) for v in parts[:5])
            boxes.append(
                [
                    (xc - w / 2) * img_w,
                    (yc - h / 2) * img_h,
                    (xc + w / 2) * img_w,
                    (yc + h / 2) * img_h,
                ]
            )
    return np.array(boxes, dtype=np.float64).reshape(-1, 4)


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between (N,4) and (M,4) xyxy boxes -> (N,M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def match_image(im: ImageEval, iou_thresh: float) -> None:
    """Greedy score-descending matching. Fills tp_flags and gt_matched_score."""
    order = np.argsort(-im.scores)
    im.pred = im.pred[order]
    im.scores = im.scores[order]
    im.tp_flags = np.zeros(len(im.pred), dtype=bool)
    im.gt_matched_score = np.full(len(im.gt), -1.0)
    if len(im.gt) == 0 or len(im.pred) == 0:
        return
    ious = iou_matrix(im.pred, im.gt)
    gt_taken = np.zeros(len(im.gt), dtype=bool)
    for pi in range(len(im.pred)):
        gi = int(np.argmax(np.where(gt_taken, -1.0, ious[pi])))
        if not gt_taken[gi] and ious[pi, gi] >= iou_thresh:
            gt_taken[gi] = True
            im.tp_flags[pi] = True
            im.gt_matched_score[gi] = im.scores[pi]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def average_precision(images: list[ImageEval]) -> float:
    """AP@IoU with all-point interpolation over the pooled detections."""
    n_gt = sum(len(im.gt) for im in images)
    scores, tps = [], []
    for im in images:
        scores.extend(im.scores.tolist())
        tps.extend(im.tp_flags.tolist())
    if n_gt == 0 or not scores:
        return float("nan")
    order = np.argsort(-np.asarray(scores))
    tp = np.asarray(tps, dtype=np.float64)[order]
    fp = 1.0 - tp
    tp_cum, fp_cum = np.cumsum(tp), np.cumsum(fp)
    recall = tp_cum / n_gt
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    # all-point interpolation
    mrec = np.concatenate([[0.0], recall, [recall[-1]]])
    mpre = np.concatenate([[1.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def froc_curve(images: list[ImageEval]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (thresholds, sensitivity, fppi) swept over all prediction scores."""
    n_images = len(images)
    n_gt = sum(len(im.gt) for im in images)
    all_scores = np.concatenate([im.scores for im in images]) if images else np.zeros(0)
    if n_gt == 0 or len(all_scores) == 0 or n_images == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    thresholds = np.unique(all_scores)[::-1]
    sens = np.zeros(len(thresholds))
    fppi = np.zeros(len(thresholds))
    gt_scores = np.concatenate([im.gt_matched_score for im in images])
    fp_scores = np.concatenate([im.scores[~im.tp_flags] for im in images])
    for i, t in enumerate(thresholds):
        sens[i] = float(np.sum(gt_scores >= t)) / n_gt
        fppi[i] = float(np.sum(fp_scores >= t)) / n_images
    return thresholds, sens, fppi


def sensitivity_at_fppi(sens: np.ndarray, fppi: np.ndarray, points=FPPI_POINTS) -> dict[str, float]:
    out = {}
    for p in points:
        mask = fppi <= p
        out[str(p)] = float(np.max(sens[mask])) if np.any(mask) else 0.0
    return out


def operating_point(images: list[ImageEval], score_thresh: float) -> dict[str, float]:
    """Lesion-level sensitivity and FPPI at one fixed score threshold."""
    n_gt = sum(len(im.gt) for im in images)
    tp = sum(int(np.sum(im.gt_matched_score >= score_thresh)) for im in images)
    fp = sum(int(np.sum(im.scores[~im.tp_flags] >= score_thresh)) for im in images)
    return {
        "threshold": float(score_thresh),
        "lesion_sensitivity": tp / n_gt if n_gt else float("nan"),
        "fppi": fp / len(images) if images else float("nan"),
        "tp_lesions": tp,
        "fp_boxes": fp,
    }


def select_threshold_at_fppi(images: list[ImageEval], max_fppi: float = 1.0) -> float:
    """Lowest score threshold whose FPPI stays <= max_fppi (max sensitivity)."""
    thresholds, sens, fppi = froc_curve(images)
    ok = np.where(fppi <= max_fppi)[0]
    if len(ok) == 0:
        return float(thresholds[0]) if len(thresholds) else 0.5
    best = ok[np.argmax(sens[ok])]
    # among equal-sensitivity points prefer the highest threshold (fewest FP)
    same = ok[sens[ok] == sens[best]]
    return float(np.max(thresholds[same]))


def image_level_confusion(images: list[ImageEval], score_thresh: float) -> dict[str, float]:
    """Any-detection vs any-GT at a fixed score threshold."""
    tp = fp = fn = tn = 0
    for im in images:
        has_gt = len(im.gt) > 0
        has_det = bool(np.any(im.scores >= score_thresh))
        if has_gt and has_det:
            tp += 1
        elif has_gt:
            fn += 1
        elif has_det:
            fp += 1
        else:
            tn += 1
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "sensitivity": sens, "specificity": spec}


def bootstrap_ci(
    images: list[ImageEval],
    stat_fn,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Percentile bootstrap over images. Returns (point, lo, hi)."""
    point = stat_fn(images)
    rng = random.Random(seed)
    n = len(images)
    vals = []
    for _ in range(n_boot):
        sample = [images[rng.randrange(n)] for _ in range(n)]
        v = stat_fn(sample)
        if v == v:  # skip NaN resamples (e.g. no GT drawn)
            vals.append(v)
    if not vals:
        return point, float("nan"), float("nan")
    lo = float(np.percentile(vals, 100 * alpha / 2))
    hi = float(np.percentile(vals, 100 * (1 - alpha / 2)))
    return point, lo, hi


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def collect_images(
    weights: str,
    images_dir: Path,
    labels_dir: Path,
    region_map: dict[str, str],
    conf: float,
    device: str,
    iou_thresh: float,
    imgsz: int | None = None,
    augment: bool = False,
) -> list[ImageEval]:
    from ultralytics import YOLO

    model = YOLO(weights)
    image_paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not image_paths:
        raise FileNotFoundError(f"No images found in {images_dir}")

    evals: list[ImageEval] = []
    for img_path in image_paths:
        kwargs = {"imgsz": imgsz} if imgsz else {}
        if augment:
            kwargs["augment"] = True  # Ultralytics test-time augmentation (flip + scales)
        res = model.predict(source=str(img_path), conf=conf, device=device, verbose=False, **kwargs)[0]
        h, w = res.orig_shape
        gt = load_yolo_labels(labels_dir / f"{img_path.stem}.txt", w, h)
        if res.boxes is not None and len(res.boxes) > 0:
            pred = res.boxes.xyxy.cpu().numpy().astype(np.float64)
            scores = res.boxes.conf.cpu().numpy().astype(np.float64)
        else:
            pred = np.zeros((0, 4))
            scores = np.zeros(0)
        im = ImageEval(
            name=img_path.name,
            gt=gt,
            pred=pred,
            scores=scores,
            region=region_map.get(img_path.name, region_map.get(img_path.stem, "unknown")),
        )
        match_image(im, iou_thresh)
        evals.append(im)
    return evals


def evaluate_group(images: list[ImageEval], score_thresh: float, n_boot: int) -> dict:
    n_gt = sum(len(im.gt) for im in images)
    _, sens, fppi = froc_curve(images)

    def ap_fn(ims):
        return average_precision(ims)

    def sens_at_1fppi_fn(ims):
        _, s, f = froc_curve(ims)
        if len(s) == 0:
            return float("nan")
        mask = f <= 1.0
        return float(np.max(s[mask])) if np.any(mask) else 0.0

    def img_sens_fn(ims):
        return image_level_confusion(ims, score_thresh)["sensitivity"]

    ap, ap_lo, ap_hi = bootstrap_ci(images, ap_fn, n_boot=n_boot)
    s1, s1_lo, s1_hi = bootstrap_ci(images, sens_at_1fppi_fn, n_boot=n_boot)
    isens, isens_lo, isens_hi = bootstrap_ci(images, img_sens_fn, n_boot=n_boot)

    return {
        "n_images": len(images),
        "n_gt_boxes": n_gt,
        "ap50": {"value": ap, "ci95": [ap_lo, ap_hi]},
        "sensitivity_at_1_fppi": {"value": s1, "ci95": [s1_lo, s1_hi]},
        "image_level": {
            **image_level_confusion(images, score_thresh),
            "sensitivity_ci95": [isens_lo, isens_hi],
        },
        "sensitivity_at_fppi": sensitivity_at_fppi(sens, fppi) if len(sens) else {},
        "at_score_threshold": operating_point(images, score_thresh),
    }


def plot_froc(groups: dict[str, list[ImageEval]], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, images in groups.items():
        _, sens, fppi = froc_curve(images)
        if len(sens) == 0:
            continue
        order = np.argsort(fppi)
        ax.plot(fppi[order], sens[order], marker="", label=f"{name} (n={len(images)})")
    ax.set_xscale("log")
    ax.set_xlabel("False positives per image (FPPI)")
    ax.set_ylabel("Sensitivity (lesion-level)")
    ax.set_title("FROC — fracture detection")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_report(results: dict, out_md: Path, args) -> None:
    lines = [
        "# Detection Evaluation Report",
        "",
        f"- Weights: `{args.weights}`",
        f"- Images: `{args.images}` | Labels: `{args.labels}`",
        f"- IoU threshold: {args.iou} | Image-level score threshold: {args.score_thresh}",
        f"- Bootstrap resamples: {args.n_boot} (95% percentile CI over images)",
        "",
        "| Group | N imgs | N GT | AP@0.5 [95% CI] | Sens@1FPPI [95% CI] | Img-level Sens [95% CI] | Img-level Spec |",
        "|---|---|---|---|---|---|---|",
    ]

    def fmt(entry):
        v, (lo, hi) = entry["value"], entry["ci95"]
        if v != v:
            return "n/a"
        return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"

    for name, g in results.items():
        il = g["image_level"]
        il_sens = (
            f"{il['sensitivity']:.3f} [{il['sensitivity_ci95'][0]:.3f}, {il['sensitivity_ci95'][1]:.3f}]"
            if il["sensitivity"] == il["sensitivity"]
            else "n/a"
        )
        il_spec = f"{il['specificity']:.3f}" if il["specificity"] == il["specificity"] else "n/a"
        lines.append(
            f"| {name} | {g['n_images']} | {g['n_gt_boxes']} | {fmt(g['ap50'])} | "
            f"{fmt(g['sensitivity_at_1_fppi'])} | {il_sens} | {il_spec} |"
        )

    lines += [
        "",
        "## Sensitivity at FPPI operating points (overall)",
        "",
        "| FPPI | " + " | ".join(str(p) for p in FPPI_POINTS) + " |",
        "|---|" + "---|" * len(FPPI_POINTS),
    ]
    overall = results.get("overall", {}).get("sensitivity_at_fppi", {})
    lines.append("| Sens | " + " | ".join(f"{overall.get(str(p), float('nan')):.3f}" for p in FPPI_POINTS) + " |")
    lines += [
        "",
        "![FROC](froc.png)",
        "",
        "_Notes: lesion-level sensitivity uses greedy IoU matching at the stated threshold. "
        "Groups with very few images (e.g. hip/shoulder) have wide CIs — interpret with caution. "
        "These metrics are the technical gate before the reader study in docs/protocol_reader_study.md._",
    ]
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, help="Path to YOLO weights (.pt)")
    p.add_argument("--images", default="data/yolo/images/test")
    p.add_argument("--labels", default="data/yolo/labels/test")
    p.add_argument("--csv", default="data/raw/annotations/dataset.csv", help="dataset.csv for anatomy regions")
    p.add_argument("--out", default="experiments/eval_detection")
    p.add_argument("--iou", type=float, default=0.5, help="IoU threshold for TP matching")
    p.add_argument("--conf", type=float, default=0.01, help="Low inference conf so FROC covers the full curve")
    p.add_argument("--score-thresh", type=float, default=0.25, help="Threshold for image-level sens/spec")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--device", default="")
    p.add_argument("--imgsz", type=int, default=None, help="Inference size (default: the model's training size)")
    p.add_argument("--tta", action="store_true", help="Test-time augmentation (must match the selected configuration)")
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    region_map = load_region_map(Path(args.csv))
    print("Running inference & matching ...")
    images = collect_images(
        args.weights, Path(args.images), Path(args.labels), region_map, args.conf, args.device, args.iou,
        imgsz=args.imgsz, augment=args.tta,
    )

    groups: dict[str, list[ImageEval]] = {"overall": images}
    by_region: dict[str, list[ImageEval]] = defaultdict(list)
    for im in images:
        by_region[im.region].append(im)
    for region in sorted(by_region):
        groups[f"region:{region}"] = by_region[region]

    results = {}
    for name, group in groups.items():
        print(f"Evaluating {name} (n={len(group)}) ...")
        results[name] = evaluate_group(group, args.score_thresh, args.n_boot)

    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_froc(groups, out_dir / "froc.png")
    write_report(results, out_dir / "report.md", args)

    o = results["overall"]
    print("\n=== Overall ===")
    print(f"AP@0.5              : {o['ap50']['value']:.3f}  CI95 {o['ap50']['ci95']}")
    print(f"Sens @ 1 FPPI       : {o['sensitivity_at_1_fppi']['value']:.3f}  CI95 {o['sensitivity_at_1_fppi']['ci95']}")
    il = o["image_level"]
    print(f"Image-level sens/spec @conf>={args.score_thresh}: {il['sensitivity']:.3f} / {il['specificity']:.3f}")
    print(f"\nSaved: {out_dir / 'metrics.json'}, {out_dir / 'report.md'}, {out_dir / 'froc.png'}")


if __name__ == "__main__":
    main()
