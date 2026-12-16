"""Shared pytest setup.

On this Windows environment (torch 2.6 cu124 + pandas 3 / scikit-learn 1.8)
importing torch *before* pandas/scikit-learn makes the interpreter segfault
as soon as a stratified split runs (conflicting native runtimes). Importing
pandas and scikit-learn first is stable, so we pin that order for the suite.
"""
import sys
from pathlib import Path

import pandas  # noqa: F401  (must be imported before torch, see docstring)
import sklearn.model_selection  # noqa: F401
import cv2  # noqa: F401
import torch  # noqa: F401

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
