import json
from pathlib import Path

import pytest

COCO_PATH = Path("data/raw/annotations/COCO_fracture_masks.json")


@pytest.mark.skipif(not COCO_PATH.exists(), reason="local dataset not available (CI environment)")
def test_coco_exists():
    coco = json.loads(COCO_PATH.read_text(encoding="utf-8"))
    assert "images" in coco and "annotations" in coco
