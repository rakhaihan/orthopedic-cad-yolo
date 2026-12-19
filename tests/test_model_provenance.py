"""Tests for safe weight loading (hazard H4 mitigation)."""
import hashlib
import pickle
import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.model_provenance import (
    WeightValidationError,
    load_classifier_state_dict,
    sha256_file,
    validate_classifier_state_dict,
)


def test_valid_classifier_state_dict_is_accepted(tmp_path):
    path = tmp_path / "cls.pt"
    torch.save({"net.fc.weight": torch.zeros(2, 4), "net.fc.bias": torch.zeros(2)}, path)
    state = load_classifier_state_dict(path)
    assert set(state) == {"net.fc.weight", "net.fc.bias"}


def test_nested_state_dict_is_unwrapped():
    state = validate_classifier_state_dict({"state_dict": {"net.a": torch.zeros(1)}})
    assert list(state) == ["net.a"]


def test_foreign_keys_are_rejected(tmp_path):
    path = tmp_path / "yolo_like.pt"
    torch.save({"model.0.conv.weight": torch.zeros(1)}, path)
    with pytest.raises(WeightValidationError, match="ResNetClassifier"):
        load_classifier_state_dict(path)


class _Evil:
    def __reduce__(self):  # pragma: no cover - must never execute
        return (print, ("pwned",))


def test_pickled_objects_are_refused(tmp_path):
    path = tmp_path / "evil.pt"
    with open(path, "wb") as f:
        pickle.dump({"net.x": _Evil()}, f)
    with pytest.raises(WeightValidationError, match="weights_only"):
        load_classifier_state_dict(path)


def test_empty_state_is_rejected():
    with pytest.raises(WeightValidationError):
        validate_classifier_state_dict({})


def test_sha256_matches_hashlib(tmp_path):
    path = tmp_path / "f.bin"
    path.write_bytes(b"abc" * 1000)
    assert sha256_file(path) == hashlib.sha256(b"abc" * 1000).hexdigest()
