"""Unit tests for COCO -> YOLO bbox conversion (src/convert.py).

Coordinate bugs here silently destroy detector training, so the math is
tested exactly against hand-computed values.
"""
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.convert import coco_to_yolo


def make_coco(tmp_path: Path, images, annotations, categories=None) -> Path:
    coco = {
        "images": images,
        "annotations": annotations,
        "categories": categories or [{"id": 0, "name": "fractured"}],
    }
    path = tmp_path / "coco.json"
    path.write_text(json.dumps(coco), encoding="utf-8")
    return path


def read_label(out_dir: Path, stem: str):
    lines = (out_dir / f"{stem}.txt").read_text().splitlines()
    return [list(map(float, ln.split()[1:])) + [int(ln.split()[0])] for ln in lines if ln.strip()]


def test_bbox_center_normalization(tmp_path):
    """COCO [x,y,w,h] absolute -> YOLO [xc,yc,w,h] normalized."""
    coco = make_coco(
        tmp_path,
        images=[{"id": 1, "file_name": "a.jpg", "width": 200, "height": 100}],
        annotations=[{"id": 10, "image_id": 1, "category_id": 0, "bbox": [50, 20, 100, 40]}],
    )
    out = tmp_path / "labels"
    coco_to_yolo(str(coco), str(tmp_path), str(out))

    (vals,) = read_label(out, "a")
    xc, yc, w, h, cls = vals
    # xc = (50 + 100/2) / 200 = 0.5 ; yc = (20 + 40/2) / 100 = 0.4
    assert xc == pytest.approx(0.5, abs=1e-6)
    assert yc == pytest.approx(0.4, abs=1e-6)
    assert w == pytest.approx(0.5, abs=1e-6)  # 100/200
    assert h == pytest.approx(0.4, abs=1e-6)  # 40/100
    assert cls == 0


def test_coordinates_stay_normalized_in_unit_range(tmp_path):
    """Boxes fully inside the image must produce values in [0, 1]."""
    coco = make_coco(
        tmp_path,
        images=[{"id": 1, "file_name": "b.jpg", "width": 2304, "height": 2880}],
        annotations=[
            {"id": 1, "image_id": 1, "category_id": 0, "bbox": [1242.3, 929.1, 273.2, 147.3]},
            {"id": 2, "image_id": 1, "category_id": 0, "bbox": [0, 0, 2304, 2880]},  # full-image box
        ],
    )
    out = tmp_path / "labels"
    coco_to_yolo(str(coco), str(tmp_path), str(out))
    for vals in read_label(out, "b"):
        for v in vals[:4]:
            assert 0.0 <= v <= 1.0


def test_multiple_images_and_negative_images(tmp_path):
    """Every image gets a label file; images without annotations get an empty one
    (YOLO treats empty label files as valid negatives)."""
    coco = make_coco(
        tmp_path,
        images=[
            {"id": 1, "file_name": "pos.jpg", "width": 100, "height": 100},
            {"id": 2, "file_name": "neg.jpg", "width": 100, "height": 100},
        ],
        annotations=[{"id": 1, "image_id": 1, "category_id": 0, "bbox": [10, 10, 20, 20]}],
    )
    out = tmp_path / "labels"
    coco_to_yolo(str(coco), str(tmp_path), str(out))

    assert (out / "pos.txt").exists()
    assert (out / "neg.txt").exists()
    assert (out / "neg.txt").read_text().strip() == ""
    assert len(read_label(out, "pos")) == 1


def test_class_map_remapping(tmp_path):
    """Custom class_map must remap COCO category ids to YOLO indices."""
    coco = make_coco(
        tmp_path,
        images=[{"id": 1, "file_name": "c.jpg", "width": 100, "height": 100}],
        annotations=[{"id": 1, "image_id": 1, "category_id": 7, "bbox": [10, 10, 20, 20]}],
        categories=[{"id": 7, "name": "fractured"}],
    )
    out = tmp_path / "labels"
    coco_to_yolo(str(coco), str(tmp_path), str(out), class_map={7: 0})

    (vals,) = read_label(out, "c")
    assert vals[-1] == 0


def test_roundtrip_back_to_absolute(tmp_path):
    """YOLO label converted back to absolute pixels must reproduce COCO bbox."""
    img_w, img_h = 640, 480
    bbox = [123.0, 45.0, 210.0, 300.0]  # x, y, w, h
    coco = make_coco(
        tmp_path,
        images=[{"id": 1, "file_name": "d.jpg", "width": img_w, "height": img_h}],
        annotations=[{"id": 1, "image_id": 1, "category_id": 0, "bbox": bbox}],
    )
    out = tmp_path / "labels"
    coco_to_yolo(str(coco), str(tmp_path), str(out))

    (vals,) = read_label(out, "d")
    xc, yc, w, h, _ = vals
    x_back = (xc - w / 2) * img_w
    y_back = (yc - h / 2) * img_h
    assert x_back == pytest.approx(bbox[0], abs=0.01)
    assert y_back == pytest.approx(bbox[1], abs=0.01)
    assert w * img_w == pytest.approx(bbox[2], abs=0.01)
    assert h * img_h == pytest.approx(bbox[3], abs=0.01)
