"""Tests for the inference service: geometry, parity and privacy (H1, H5, H6, H7)."""
import os
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.inference_service import (
    build_findings,
    preprocess_for_detector,
    run_detection,
    scale_boxes_to_image,
)
from src.input_checks import check_input
from src.preprocessing import apply_clahe_gray


class FakeBoxes:
    """Mimics ultralytics.engine.results.Boxes (xyxy, conf, len)."""

    def __init__(self, xyxy, conf):
        self.xyxy, self.conf = xyxy, conf

    def __len__(self):
        return len(self.conf)


class FakeYOLO:
    """Records what it receives and returns one box in model-input pixels."""

    def __init__(self, boxes, scores):
        self.boxes = torch.tensor(boxes, dtype=torch.float32)
        self.scores = torch.tensor(scores, dtype=torch.float32)
        self.calls = []

    def predict(self, source, imgsz, conf, verbose, **kwargs):
        self.calls.append({"source": source, "imgsz": imgsz, "conf": conf, **kwargs})
        return [SimpleNamespace(boxes=FakeBoxes(self.boxes, self.scores))]


RECORD = {
    "imgsz": 640,
    "operating_threshold": 0.4,
    "preprocessing": {"use_clahe": True, "clahe_clip_limit": 2.0, "clahe_tile_grid_size": [8, 8], "gaussian_kernel": 0},
}


def test_boxes_are_mapped_back_to_original_geometry():
    # 320x320 box centred in a 640 square input -> centre half of a 1000x2000 image
    out = scale_boxes_to_image(np.array([[160, 160, 480, 480]]), 640, image_w=1000, image_h=2000)
    assert out[0].tolist() == pytest.approx([250, 500, 750, 1500])


def test_preprocessing_matches_training_pipeline():
    rng = np.random.default_rng(0)
    gray = (rng.random((300, 200)) * 255).astype(np.uint8)
    rgb = np.stack([gray] * 3, axis=-1)
    out = preprocess_for_detector(rgb, RECORD["preprocessing"], 640)
    import cv2

    expected = cv2.resize(apply_clahe_gray(gray), (640, 640), interpolation=cv2.INTER_AREA)
    assert out.shape == (640, 640, 3)
    assert np.array_equal(out[..., 0], expected)


def test_run_detection_splits_by_operating_threshold_and_scales():
    model = FakeYOLO([[0, 0, 64, 64], [320, 320, 640, 640]], [0.9, 0.2])
    rgb = np.zeros((1280, 640, 3), dtype=np.uint8)
    out = run_detection(model, rgb, RECORD)
    assert [f.finding_id for f in out.findings] == ["T1"]
    assert [f.finding_id for f in out.below_threshold] == ["K1"]
    assert out.findings[0].y2 == pytest.approx(128)  # 64 * (1280 / 640)
    assert model.calls[0]["imgsz"] == 640
    assert isinstance(model.calls[0]["source"], np.ndarray)


def test_inference_never_writes_upload_to_disk():
    tmp = tempfile.gettempdir()
    before = set(os.listdir(tmp))
    model = FakeYOLO([[0, 0, 10, 10]], [0.9])
    run_detection(model, np.zeros((400, 400, 3), dtype=np.uint8), RECORD)
    after = set(os.listdir(tmp))
    assert not any(isinstance(c["source"], (str, os.PathLike)) for c in model.calls)
    assert {f for f in after - before if f.lower().endswith((".jpg", ".png", ".jpeg"))} == set()


def test_findings_are_ranked_by_score():
    above, below = build_findings(np.array([[0, 0, 1, 1], [0, 0, 2, 2], [0, 0, 3, 3]]), [0.5, 0.9, 0.1], 0.3)
    assert [f.score for f in above] == [0.9, 0.5]
    assert [f.finding_id for f in above] == ["T1", "T2"]
    assert [f.finding_id for f in below] == ["K1"]


def test_input_checks_flag_out_of_scope_and_colour_and_low_res():
    colour = np.zeros((100, 100, 3), dtype=np.uint8)
    colour[..., 0] = 255  # pure red
    codes = {w.code for w in check_input(colour, "hip")}
    assert codes == {"low_resolution", "not_radiograph", "out_of_scope_region"}


def test_input_checks_pass_for_in_scope_radiograph():
    gray = np.full((800, 600, 3), 128, dtype=np.uint8)
    assert check_input(gray, "hand") == []


def test_tta_flag_follows_deployment_record():
    model = FakeYOLO(np.zeros((0, 4)), np.zeros(0))
    rgb = np.full((300, 400, 3), 120, np.uint8)
    run_detection(model, rgb, {**RECORD, "tta": True})
    assert model.calls[-1].get("augment") is True
    run_detection(model, rgb, dict(RECORD))
    assert "augment" not in model.calls[-1]
