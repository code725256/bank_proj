"""Load synthetic transfer scenarios and adapt their numeric features to the legacy model."""
from pathlib import Path

import numpy as np
import pandas as pd

ML_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ML_ROOT.parent
SCENARIO_DIR = ML_ROOT / "data" / "scenarios"
FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
BANK_FIELDS = ["transaction_id", "client_id", "sender_account", "recipient_account",
               "timestamp", "amount", "transaction_type", "device_id", "city",
               "is_new_recipient", "is_new_device", "Class", "scenario", "ground_truth",
               "is_legal_outlier", "is_coordinated_pattern", "sequence_id"]
SOURCE_CANDIDATES = [PROJECT_ROOT / "base" / "creditcard.csv",
                     ML_ROOT / "test" / "data" / "raw" / "creditcard.csv"]
MODEL_CANDIDATES = [ML_ROOT / "test" / "models" / "logistic_regression.joblib",
                    PROJECT_ROOT / "base" / "models" / "logistic_regression.joblib"]


def find_source(explicit=None):
    if explicit is not None:
        path = Path(explicit).resolve()
        if not path.is_file():
            raise ValueError(f"Source CSV not found: {path}")
        return path
    return next((path for path in SOURCE_CANDIDATES if path.is_file()), None)


def find_model(explicit=None):
    if explicit is not None:
        path = Path(explicit).resolve()
        if not path.is_file():
            raise ValueError(f"Model not found: {path}")
        return path
    return next((path for path in MODEL_CANDIDATES if path.is_file()), None)


def normal_reference(source, max_rows=20000):
    """Read only normal numeric rows, without modifying the original CSV."""
    if source is None:
        raise ValueError("Source CSV missing. Expected base/creditcard.csv or ml/test/data/raw/creditcard.csv; "
                         "pass --source PATH if it is elsewhere.")
    rows = []
    count = 0
    for chunk in pd.read_csv(source, chunksize=10000):
        missing = set([*FEATURES, "Class"]) - set(chunk.columns)
        if missing:
            raise ValueError(f"Source CSV missing columns: {', '.join(sorted(missing))}")
        normal = chunk.loc[chunk["Class"] == 0, FEATURES]
        numeric = normal.apply(pd.to_numeric, errors="coerce")
        numeric = numeric.loc[np.isfinite(numeric.to_numpy()).all(axis=1)]
        take = min(max_rows - count, len(numeric))
        rows.append(numeric.iloc[:take])
        count += take
        if count >= max_rows:
            break
    if count < 100:
        raise ValueError("Source needs at least 100 valid normal rows.")
    return pd.concat(rows, ignore_index=True)


def load_scenario(number):
    path = SCENARIO_DIR / {1: "scenario_1_normal.csv", 2: "scenario_2_legal_outliers.csv",
                           3: "scenario_3_coordinated_pattern.csv"}[number]
    data = pd.read_csv(path, dtype={"transaction_id": str, "sequence_id": str})
    missing = set([*BANK_FIELDS, *FEATURES]) - set(data.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns: {', '.join(sorted(missing))}")
    if len(data) != 100 or data["transaction_id"].duplicated().any():
        raise ValueError(f"{path.name}: expected 100 unique transactions")
    if data[BANK_FIELDS].isna().any().any() or (data["amount"] <= 0).any():
        raise ValueError(f"{path.name}: empty required field or invalid amount")
    text_fields = ["transaction_id", "client_id", "sender_account", "recipient_account",
                   "timestamp", "transaction_type", "device_id", "city", "ground_truth", "sequence_id"]
    if data[text_fields].apply(lambda column: column.astype(str).str.strip().eq("")).any().any():
        raise ValueError(f"{path.name}: blank required field")
    times = pd.to_datetime(data["timestamp"], utc=True, errors="raise")
    if not times.is_monotonic_increasing:
        raise ValueError(f"{path.name}: timestamps must be sorted")
    numeric = data[FEATURES].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError(f"{path.name}: non-finite model features")
    if not np.allclose(data["amount"], data["Amount"]):
        raise ValueError(f"{path.name}: amount and Amount differ")
    if not data["Class"].eq(0).all():
        raise ValueError(f"{path.name}: Class must be 0; suspicious is a behavior label")
    return data


def model_input(data):
    """Only the legacy numeric columns; scenario labels cannot leak into the model."""
    return data.loc[:, FEATURES].apply(pd.to_numeric, errors="raise")
