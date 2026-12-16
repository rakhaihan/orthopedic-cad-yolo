"""Unit tests for stratified split creation (scripts/create_splits.py)."""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.create_splits import create_splits, normalize_filename


@pytest.fixture
def dataset(tmp_path):
    """Synthetic dataset: 200 images, 2 regions x 2 labels, flat image dir."""
    rows = []
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    idx = 0
    for region, label, count in [
        ("hand", 0, 80),
        ("hand", 1, 40),
        ("leg", 0, 60),
        ("leg", 1, 20),
    ]:
        for _ in range(count):
            name = f"IMG{idx:07d}.jpg"
            (images_dir / name).write_bytes(b"fake")
            rows.append({"image_id": name, "anatomy_region": region, "label": label})
            idx += 1
    csv_path = tmp_path / "dataset.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path, images_dir, tmp_path


def run_splits(dataset, seed=42):
    csv_path, images_dir, tmp_path = dataset
    out_dir = tmp_path / f"splits_{seed}"
    create_splits(
        str(csv_path),
        str(out_dir),
        seed=seed,
        image_prefix=str(images_dir),
        images_dir=str(images_dir),
    )
    return json.loads((out_dir / "splits.json").read_text())


def test_split_proportions(dataset):
    splits = run_splits(dataset)
    total = sum(len(v) for v in splits.values())
    assert total == 200
    assert len(splits["train"]) / total == pytest.approx(0.70, abs=0.03)
    assert len(splits["val"]) / total == pytest.approx(0.15, abs=0.03)
    assert len(splits["test"]) / total == pytest.approx(0.15, abs=0.03)


def test_no_leakage_between_splits(dataset):
    """The same image must never appear in more than one split."""
    splits = run_splits(dataset)
    train, val, test = (set(splits[k]) for k in ("train", "val", "test"))
    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)


def test_stratification_preserved(dataset):
    """Each (region, label) stratum keeps roughly the global 70/15/15 ratio."""
    csv_path, _, _ = dataset
    df = pd.read_csv(csv_path)
    strata_of = dict(zip(df["image_id"], df["anatomy_region"] + "_" + df["label"].astype(str)))

    splits = run_splits(dataset)
    for split_name, expected in [("train", 0.70), ("val", 0.15), ("test", 0.15)]:
        counts = Counter(strata_of[Path(p).name] for p in splits[split_name])
        for stratum, total_count in Counter(strata_of.values()).items():
            frac = counts.get(stratum, 0) / total_count
            # allow slack for small strata rounding
            assert frac == pytest.approx(expected, abs=0.08), (
                f"{split_name}: stratum {stratum} has fraction {frac:.2f}, expected ~{expected}"
            )


def test_deterministic_given_seed(dataset):
    a = run_splits(dataset, seed=123)
    b = run_splits(dataset, seed=123)
    assert a == b


def test_different_seed_changes_assignment(dataset):
    a = run_splits(dataset, seed=1)
    b = run_splits(dataset, seed=2)
    assert set(a["train"]) != set(b["train"])


def test_normalize_filename():
    assert normalize_filename("IMG001.jpg.jpg") == "IMG001.jpg"
    assert normalize_filename("IMG002") == "IMG002.jpg"
    assert normalize_filename("IMG003.png") == "IMG003.png"
    assert normalize_filename("sub\\IMG004.jpg") == "sub/IMG004.jpg"
