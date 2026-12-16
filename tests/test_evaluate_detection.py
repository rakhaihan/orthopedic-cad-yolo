"""Tests for the detection evaluator on synthetic cases with known answers."""
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate_detection import (
    ImageEval,
    average_precision,
    froc_curve,
    image_level_confusion,
    iou_matrix,
    load_yolo_labels,
    match_image,
    operating_point,
    select_threshold_at_fppi,
    sensitivity_at_fppi,
)


def make_image(gt, pred, scores, name="img"):
    im = ImageEval(
        name=name,
        gt=np.array(gt, dtype=float).reshape(-1, 4),
        pred=np.array(pred, dtype=float).reshape(-1, 4),
        scores=np.array(scores, dtype=float),
    )
    match_image(im, iou_thresh=0.5)
    return im


def test_iou_identical_and_disjoint():
    a = np.array([[0, 0, 10, 10]], dtype=float)
    b = np.array([[0, 0, 10, 10], [20, 20, 30, 30], [5, 0, 15, 10]], dtype=float)
    ious = iou_matrix(a, b)[0]
    assert ious[0] == pytest.approx(1.0)
    assert ious[1] == pytest.approx(0.0)
    assert ious[2] == pytest.approx(50 / 150)


def test_perfect_detector_has_ap_one():
    ims = [make_image([[0, 0, 10, 10]], [[0, 0, 10, 10]], [0.9]) for _ in range(3)]
    assert average_precision(ims) == pytest.approx(1.0)


def test_duplicate_detection_counts_as_false_positive():
    im = make_image([[0, 0, 10, 10]], [[0, 0, 10, 10], [1, 1, 10, 10]], [0.9, 0.8])
    assert im.tp_flags.tolist() == [True, False]


def test_low_iou_prediction_is_not_a_match():
    im = make_image([[0, 0, 10, 10]], [[8, 8, 20, 20]], [0.9])
    assert im.tp_flags.tolist() == [False]
    assert im.gt_matched_score.tolist() == [-1.0]


def test_ap_with_ranked_false_positive():
    # FP ranked first, then TP: precision at full recall = 0.5 -> AP = 0.5
    ims = [
        make_image([], [[0, 0, 10, 10]], [0.9], name="neg"),
        make_image([[0, 0, 10, 10]], [[0, 0, 10, 10]], [0.8], name="pos"),
    ]
    assert average_precision(ims) == pytest.approx(0.5)


def test_froc_and_sensitivity_at_fppi():
    # 2 images, 2 lesions. One TP at 0.9, one FP at 0.7, one TP at 0.5.
    ims = [
        make_image([[0, 0, 10, 10]], [[0, 0, 10, 10], [50, 50, 60, 60]], [0.9, 0.7], name="a"),
        make_image([[0, 0, 10, 10]], [[0, 0, 10, 10]], [0.5], name="b"),
    ]
    thr, sens, fppi = froc_curve(ims)
    assert thr.tolist() == [0.9, 0.7, 0.5]
    assert sens.tolist() == pytest.approx([0.5, 0.5, 1.0])
    assert fppi.tolist() == pytest.approx([0.0, 0.5, 0.5])
    at = sensitivity_at_fppi(sens, fppi, points=(0.0, 0.5))
    assert at["0.0"] == pytest.approx(0.5)
    assert at["0.5"] == pytest.approx(1.0)


def test_image_level_confusion():
    ims = [
        make_image([[0, 0, 10, 10]], [[0, 0, 10, 10]], [0.9], name="tp"),
        make_image([[0, 0, 10, 10]], [], [], name="fn"),
        make_image([], [[0, 0, 5, 5]], [0.6], name="fp"),
        make_image([], [], [], name="tn"),
    ]
    c = image_level_confusion(ims, score_thresh=0.5)
    assert (c["tp"], c["fn"], c["fp"], c["tn"]) == (1, 1, 1, 1)
    assert c["sensitivity"] == pytest.approx(0.5)
    assert c["specificity"] == pytest.approx(0.5)


def test_load_yolo_labels_to_pixels(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    boxes = load_yolo_labels(f, img_w=100, img_h=200)
    assert boxes[0].tolist() == pytest.approx([40, 60, 60, 140])
    assert load_yolo_labels(tmp_path / "missing.txt", 100, 100).shape == (0, 4)


def test_operating_point_and_threshold_selection():
    # Same scenario as the FROC test: TP@0.9, FP@0.7 (img a), TP@0.5 (img b)
    ims = [
        make_image([[0, 0, 10, 10]], [[0, 0, 10, 10], [50, 50, 60, 60]], [0.9, 0.7], name="a"),
        make_image([[0, 0, 10, 10]], [[0, 0, 10, 10]], [0.5], name="b"),
    ]
    op = operating_point(ims, 0.6)
    assert op["lesion_sensitivity"] == pytest.approx(0.5)
    assert op["fppi"] == pytest.approx(0.5)
    # With a budget of 0.5 FPPI the best point is threshold 0.5 (sens 1.0)
    assert select_threshold_at_fppi(ims, max_fppi=0.5) == pytest.approx(0.5)
    # With zero FP allowed only the 0.9 detection survives
    assert select_threshold_at_fppi(ims, max_fppi=0.0) == pytest.approx(0.9)
