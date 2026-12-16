#!/usr/bin/env python3
"""Audit COCO annotations & YOLO dataset consistency for the fracture detector.

Checks performed:
  1. Invalid bboxes: zero/negative width-height, out-of-image-bounds coords.
  2. Tiny bboxes that likely vanish at 640px training resolution.
  3. Duplicate/near-duplicate boxes on the same image (IoU >= 0.9).
  4. Images referenced by annotations but missing from `images` (and vice versa).
  5. COCO category ids vs data/yolo_dataset.yaml `names` mismatch.
  6. Per anatomy-region distribution of images/annotations (join with dataset.csv).
  7. Bbox size distribution (relative area) summary.

Usage:
  python scripts/audit_annotations.py \
      --coco data/raw/annotations/COCO_fracture_masks.json \
      --csv data/raw/annotations/dataset.csv \
      --data-yaml data/yolo_dataset.yaml \
      --out experiments/annotation_audit.json
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
from collections import Counter, defaultdict

import yaml

REGION_COLUMNS = ("hand", "leg", "hip", "shoulder", "mixed")


def bbox_iou(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def load_region_map(csv_path: Path) -> dict:
    """Map image file name -> anatomy region derived from dataset.csv one-hot columns."""
    import csv as csv_mod

    region_map = {}
    if not csv_path.exists():
        return region_map
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv_mod.DictReader(f):
            name = row.get("image_id") or row.get("file_name") or ""
            region = "unknown"
            for col in REGION_COLUMNS:
                if row.get(col, "0").strip() == "1":
                    region = col
                    break
            region_map[Path(name).name] = region
    return region_map


def audit(coco_path: Path, csv_path: Path, data_yaml_path: Path, tiny_rel_thresh: float = 0.001):
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    images = {img["id"]: img for img in coco["images"]}
    anns = coco["annotations"]
    categories = coco.get("categories", [])

    report = {
        "totals": {
            "images": len(images),
            "annotations": len(anns),
            "categories": categories,
        },
        "invalid_bboxes": [],
        "tiny_bboxes": [],
        "duplicate_boxes": [],
        "orphan_annotations": [],
        "images_without_annotations": [],
        "class_map_mismatch": [],
        "per_region": {},
        "bbox_size_summary": {},
    }

    anns_by_image = defaultdict(list)
    for ann in anns:
        if ann["image_id"] not in images:
            report["orphan_annotations"].append({"ann_id": ann.get("id"), "image_id": ann["image_id"]})
            continue
        anns_by_image[ann["image_id"]].append(ann)

    rel_areas = []
    for img_id, img_anns in anns_by_image.items():
        img = images[img_id]
        w, h = img["width"], img["height"]
        fname = img["file_name"]
        for ann in img_anns:
            x, y, bw, bh = ann["bbox"]
            problems = []
            if bw <= 0 or bh <= 0:
                problems.append("non-positive size")
            if x < 0 or y < 0 or x + bw > w + 1e-6 or y + bh > h + 1e-6:
                problems.append("out of image bounds")
            if problems:
                report["invalid_bboxes"].append(
                    {"ann_id": ann.get("id"), "file": fname, "bbox": ann["bbox"], "issues": problems}
                )
                continue
            rel_area = (bw * bh) / (w * h)
            rel_areas.append(rel_area)
            if rel_area < tiny_rel_thresh:
                report["tiny_bboxes"].append(
                    {
                        "ann_id": ann.get("id"),
                        "file": fname,
                        "rel_area": round(rel_area, 6),
                        "px_at_640": [round(bw / w * 640, 1), round(bh / h * 640, 1)],
                    }
                )
        # near-duplicates
        for i in range(len(img_anns)):
            for j in range(i + 1, len(img_anns)):
                iou = bbox_iou(img_anns[i]["bbox"], img_anns[j]["bbox"])
                if iou >= 0.9:
                    report["duplicate_boxes"].append(
                        {"file": fname, "ann_ids": [img_anns[i].get("id"), img_anns[j].get("id")], "iou": round(iou, 3)}
                    )

    for img_id, img in images.items():
        if img_id not in anns_by_image:
            report["images_without_annotations"].append(img["file_name"])

    # class-map consistency vs YOLO data yaml
    if data_yaml_path.exists():
        data_yaml = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
        names = data_yaml.get("names", {})
        if isinstance(names, list):
            names = dict(enumerate(names))
        coco_ids = {c["id"]: c["name"] for c in categories}
        for cid, cname in coco_ids.items():
            yolo_name = names.get(cid)
            if yolo_name is None:
                report["class_map_mismatch"].append(
                    f"COCO category {cid} ('{cname}') has no entry in {data_yaml_path.name} names."
                )
            elif str(yolo_name).lower() != str(cname).lower():
                report["class_map_mismatch"].append(
                    f"COCO category {cid} is '{cname}' but {data_yaml_path.name} names[{cid}] is '{yolo_name}'. "
                    "Labels written by coco2yolo use the COCO id directly — the semantic names MUST match."
                )
        for yid, yname in names.items():
            if yid not in coco_ids:
                report["class_map_mismatch"].append(
                    f"{data_yaml_path.name} declares class {yid} ('{yname}') that never occurs in COCO annotations "
                    "(zero training instances for this class)."
                )

    # per-region distribution
    region_map = load_region_map(csv_path)
    if region_map:
        region_imgs = Counter()
        region_anns = Counter()
        for img_id, img in images.items():
            region = region_map.get(Path(img["file_name"]).name, "unknown")
            region_imgs[region] += 1
            region_anns[region] += len(anns_by_image.get(img_id, []))
        report["per_region"] = {
            r: {"images": region_imgs[r], "annotations": region_anns[r]} for r in sorted(region_imgs)
        }

    if rel_areas:
        rel_areas.sort()
        n = len(rel_areas)
        pick = lambda q: rel_areas[min(n - 1, int(q * n))]
        report["bbox_size_summary"] = {
            "count": n,
            "rel_area_min": round(rel_areas[0], 6),
            "rel_area_p25": round(pick(0.25), 6),
            "rel_area_median": round(pick(0.5), 6),
            "rel_area_p75": round(pick(0.75), 6),
            "rel_area_max": round(rel_areas[-1], 6),
            "note": "rel_area = bbox_area / image_area. p50 * 640^2 gives typical pixel area at training size.",
        }

    return report


def print_summary(report: dict) -> None:
    t = report["totals"]
    print(f"Images: {t['images']} | Annotations: {t['annotations']} | Categories: {t['categories']}")
    print(f"Invalid bboxes         : {len(report['invalid_bboxes'])}")
    print(f"Tiny bboxes (<0.1% img): {len(report['tiny_bboxes'])}")
    print(f"Near-duplicate boxes   : {len(report['duplicate_boxes'])}")
    print(f"Orphan annotations     : {len(report['orphan_annotations'])}")
    print(f"Images w/o annotations : {len(report['images_without_annotations'])}")
    if report["class_map_mismatch"]:
        print("\n[!] CLASS MAP MISMATCH:")
        for msg in report["class_map_mismatch"]:
            print("   -", msg)
    if report["per_region"]:
        print("\nPer-region distribution:")
        for region, stats in report["per_region"].items():
            print(f"   {region:>10}: images={stats['images']:>4} annotations={stats['annotations']:>4}")
    if report["bbox_size_summary"]:
        s = report["bbox_size_summary"]
        print(
            f"\nBbox rel-area: min={s['rel_area_min']} p25={s['rel_area_p25']} "
            f"median={s['rel_area_median']} p75={s['rel_area_p75']} max={s['rel_area_max']}"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coco", default="data/raw/annotations/COCO_fracture_masks.json")
    p.add_argument("--csv", default="data/raw/annotations/dataset.csv")
    p.add_argument("--data-yaml", default="data/yolo_dataset.yaml")
    p.add_argument("--out", default="experiments/annotation_audit.json")
    p.add_argument("--tiny-rel-thresh", type=float, default=0.001)
    args = p.parse_args()

    report = audit(Path(args.coco), Path(args.csv), Path(args.data_yaml), args.tiny_rel_thresh)
    print_summary(report)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nFull report saved to {out_path}")
