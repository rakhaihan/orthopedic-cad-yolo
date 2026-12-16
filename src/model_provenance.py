"""Safe model loading and provenance metadata.

Mitigates hazard H4 (wrong / untrusted weights loaded):
  - classifier weights are loaded with ``torch.load(weights_only=True)`` so a
    pickled payload cannot execute code;
  - the state_dict is validated against ``ResNetClassifier`` key layout so a
    YOLO checkpoint (or anything else) is rejected with a clear message;
  - every weight file is fingerprinted (SHA-256) so the UI and the assurance
    case can show exactly which model produced a result.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path
from typing import Any

PROVENANCE_FILENAME = "deployment.json"


class WeightValidationError(ValueError):
    """Raised when a weight file is not a valid ResNetClassifier state_dict."""


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def file_fingerprint(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    stat = p.stat()
    return {
        "path": p.as_posix(),
        "sha256": sha256_file(p),
        "size_bytes": stat.st_size,
        "modified": _dt.datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
    }


def validate_classifier_state_dict(state: Any, source: str = "<memory>") -> dict:
    """Return a clean state_dict or raise WeightValidationError."""
    if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
        state = state["state_dict"]
    if not isinstance(state, dict) or not state:
        raise WeightValidationError(f"File '{source}' bukan state_dict PyTorch yang valid.")
    if not all(str(k).startswith("net.") for k in state.keys()):
        raise WeightValidationError(
            f"File '{source}' bukan bobot ResNetClassifier (key tidak berprefix 'net.'). "
            "Kemungkinan file ini bobot YOLO/model lain — periksa path model klasifikasi."
        )
    return state


def load_classifier_state_dict(path: str | Path) -> dict:
    """Load classifier weights safely (weights_only) and validate their layout."""
    import torch

    try:
        state = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception as exc:  # pickled objects, corrupt files, YOLO checkpoints
        raise WeightValidationError(
            f"File '{path}' tidak dapat dimuat sebagai bobot murni (weights_only). "
            "File berisi objek pickled (mis. bobot YOLO/checkpoint tak dikenal) dan ditolak demi keamanan."
        ) from exc
    return validate_classifier_state_dict(state, str(path))


def load_deployment_record(path: str | Path = "runs/" + PROVENANCE_FILENAME) -> dict | None:
    """Read the deployment record (chosen weights, operating threshold, metrics)."""
    p = Path(path)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))
