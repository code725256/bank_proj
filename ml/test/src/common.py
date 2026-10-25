"""Shared paths and CSV validation; paths do not depend on the working directory."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/raw/creditcard.csv"
MODEL_PATH = ROOT / "models/logistic_regression.joblib"
FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]


def load_data(path=DATA_PATH):
    if not path.is_file():
        raise ValueError(f"Dataset not found: {path}\nRun first: python src/download_data.py")
    try:
        data = pd.read_csv(path)
    except (OSError, ValueError, UnicodeError, pd.errors.ParserError) as exc:
        raise ValueError(f"Cannot read CSV: {exc}") from exc
    missing = [name for name in [*FEATURES, "Class"] if name not in data.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    extra = set(data.columns) - set([*FEATURES, "Class"])
    if extra:
        raise ValueError("Unexpected columns: " + ", ".join(sorted(extra)))
    if data.empty:
        raise ValueError("CSV is empty.")
    try:
        data = data.apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError("CSV must contain numeric values only.") from exc
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError("CSV contains missing or infinite values.")
    if not data["Class"].isin([0, 1]).all():
        raise ValueError("Class must be 0 (Normal) or 1 (Fraud).")
    data["Class"] = data["Class"].astype(int)
    return data[[*FEATURES, "Class"]]


def run_cli(main):
    try:
        main()
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
