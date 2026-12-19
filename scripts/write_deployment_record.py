#!/usr/bin/env python3
"""Write runs/deployment.json: the single record the UI and the reports read.

The detector is the candidate selected on the VALIDATION split by
scripts/select_operating_point.py; its operating threshold comes from that
selection. Test metrics are attached only after the one-off final test
evaluation (src/evaluate_detection.py --out experiments/eval_detection_final).

Usage:
  python scripts/write_deployment_record.py \
      [--selection experiments/model_selection/val_comparison.json] \
      [--test-metrics experiments/eval_detection_final/metrics.json]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.model_provenance import file_fingerprint  # noqa: E402

# Preprocessing recipes, keyed by the dataset root each detector was trained on.
BASELINE = {"use_clahe": True, "clahe_clip_limit": 2.0, "clahe_tile_grid_size": [8, 8], "gaussian_kernel": 5}


def preprocessing_for(data_root: str) -> tuple[dict, int]:
    parts = Path(data_root).as_posix().split("/")
    if "ablation" in parts:
        sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
        from run_ablation import VARIANTS  # type: ignore

        spec = VARIANTS[parts[parts.index("ablation") + 1]]
        prep = {
            "use_clahe": spec["use_clahe"],
            "clahe_clip_limit": 2.0,
            "clahe_tile_grid_size": [8, 8],
            "gaussian_kernel": spec["gaussian_kernel"],
        }
        return prep, int(spec["size"])
    return dict(BASELINE), 640


def rel(p: str | Path) -> str:
    try:
        return Path(p).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selection", default="experiments/model_selection/val_comparison.json")
    ap.add_argument("--test-metrics", default="experiments/eval_detection_final/metrics.json")
    ap.add_argument("--classifier", default="runs/classification_resnet50.pt")
    ap.add_argument("--classifier-metrics", default="experiments/eval_classifier/metrics.json")
    ap.add_argument("--out", default="runs/deployment.json")
    args = ap.parse_args()

    sel = json.loads((PROJECT_ROOT / args.selection).read_text(encoding="utf-8"))
    cand = next(c for c in sel["candidates"] if c["name"] == sel["selected"])
    prep, size = preprocessing_for(cand["data_root"])
    imgsz = int(cand.get("imgsz") or size)
    weights = PROJECT_ROOT / cand["weights"]
    fp = file_fingerprint(weights)
    key = str(sel["max_fppi"])

    detector = {
        "name": cand["name"],
        "weights": rel(weights),
        "sha256": fp["sha256"],
        "imgsz": imgsz,
        "tta": bool(cand.get("tta", False)),
        "preprocessing": prep,
        "operating_threshold": round(float(cand["operating_threshold"]), 4),
        "threshold_source": f"FROC split validasi: sensitivitas maksimum pada FPPI <= {sel['max_fppi']}",
        "val_metrics": {
            "ap50": cand["val_ap50"],
            f"sensitivity_at_{key}_fppi": cand["val_sens_at_fppi"].get(key),
            "at_operating_threshold": cand["val_at_operating_threshold"],
        },
    }

    test_path = PROJECT_ROOT / args.test_metrics
    if test_path.is_file():
        tm = json.loads(test_path.read_text(encoding="utf-8"))
        o = tm["overall"]
        op = o.get("at_score_threshold", {})
        if op and abs(op.get("threshold", -1) - detector["operating_threshold"]) > 1e-3:
            raise SystemExit(
                f"Ambang evaluasi test ({op.get('threshold')}) != ambang validasi ({detector['operating_threshold']}). "
                "Jalankan evaluasi final dengan --score-thresh sesuai ambang validasi."
            )
        detector["test_metrics"] = {
            "source": rel(test_path),
            "ap50": o["ap50"],
            "sensitivity_at_1_fppi": o["sensitivity_at_1_fppi"],
            "fppi_at_threshold": op.get("fppi"),
            "lesion_sensitivity_at_threshold": op.get("lesion_sensitivity"),
            "image_level": o["image_level"],
            "per_region": {
                k.split(":", 1)[1]: {"n_lesions": v.get("n_gt_boxes"), "sensitivity_at_1_fppi": v["sensitivity_at_1_fppi"]}
                for k, v in tm.items() if k.startswith("region:")
            },
        }

    record = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "detector": detector,
    }
    cls = PROJECT_ROOT / args.classifier
    if cls.is_file():
        cfp = file_fingerprint(cls)
        record["classifier"] = {"weights": rel(cls), "sha256": cfp["sha256"], "metrics": rel(PROJECT_ROOT / args.classifier_metrics)}

    out = PROJECT_ROOT / args.out
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Wrote {rel(out)}: {detector['name']} thr={detector['operating_threshold']} "
          f"test={'yes' if 'test_metrics' in detector else 'not yet'}")


if __name__ == "__main__":
    main()
