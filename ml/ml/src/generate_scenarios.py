"""Generate three reproducible synthetic transfer scenarios from normal source statistics."""
import argparse
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from scenario_loader import SCENARIO_DIR, FEATURES, find_source, normal_reference

SEED = 42
START = datetime(2026, 1, 12, 9, 0, tzinfo=timezone.utc)
NAMES = {1: "scenario_1_normal.csv", 2: "scenario_2_legal_outliers.csv",
         3: "scenario_3_coordinated_pattern.csv"}


def make_scenario(number, reference):
    rng = np.random.default_rng(SEED + number)
    v_columns = [f"V{i}" for i in range(1, 29)]
    sample = reference[v_columns].to_numpy(dtype=float)
    mean = sample.mean(axis=0)
    covariance = np.cov(sample, rowvar=False)
    covariance = .95 * covariance + .05 * np.diag(np.diag(covariance))
    synthetic_v = rng.multivariate_normal(mean, covariance, size=100, method="svd")
    outlier_positions = set()
    if number == 2:
        count = int(rng.integers(1, 3))
        outlier_positions = set(map(int, rng.choice(np.arange(12, 90), count, replace=False)))
    records = []
    seen = {}
    for i in range(100):
        burst = number == 3 and i >= 88
        client_number = 1 if burst else (i % 20) + 1
        client = f"SYN-C{client_number:03d}"
        if burst:
            stamp = START + timedelta(days=2, hours=1, seconds=(i - 88) * 20)
            recipient = "SYN-ACC-HUB"
            amount = round(480 + float(rng.uniform(-8, 8)), 2)
        else:
            per_day = 44 if number == 3 else 50
            stamp = START + timedelta(days=i // per_day, minutes=(i % per_day) * (13 if number == 3 else 12))
            recipient = f"SYN-ACC-R{client_number:03d}"
            amount = round(float(rng.uniform(25, 180)), 2)
        outlier = i in outlier_positions
        if outlier:
            recipient = f"SYN-ACC-NEW-{i:03d}"
            amount = round(float(rng.uniform(1400, 2200)), 2)
        known = seen.setdefault(client, set())
        is_new = int(recipient not in known)
        known.add(recipient)
        record = {
            "transaction_id": f"S{number}-{i+1:03d}", "client_id": client,
            "sender_account": f"SYN-ACC-C{client_number:03d}",
            "recipient_account": recipient, "timestamp": stamp.isoformat(),
            "amount": amount, "transaction_type": "TRANSFER", "device_id": f"SYN-DEV-{client_number:03d}",
            "city": "SYNTHETIC", "is_new_recipient": is_new, "is_new_device": 0,
            "Class": 0, "scenario": number,
            "ground_truth": "SUSPICIOUS_PATTERN" if burst else "LEGAL_OUTLIER" if outlier else "LEGAL",
            "is_legal_outlier": int(outlier), "is_coordinated_pattern": int(burst),
            "sequence_id": "SYN-SEQ-1" if burst else "NONE",
            "Time": float((stamp - START).total_seconds() % 172800),
            "Amount": amount,
        }
        record.update(zip(v_columns, synthetic_v[i]))
        records.append(record)
    return pd.DataFrame(records, columns=[
        "transaction_id", "client_id", "sender_account", "recipient_account", "timestamp",
        "amount", "transaction_type", "device_id", "city", "is_new_recipient",
        "is_new_device", "Class", "scenario", "ground_truth", "is_legal_outlier",
        "is_coordinated_pattern", "sequence_id", *FEATURES])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="Existing creditcard.csv; auto-detected in base/ or ml/test/data/raw/")
    args = parser.parse_args()
    source = find_source(args.source)
    reference = normal_reference(source)
    SCENARIO_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Source: {source} ({len(reference)} normal rows used for numeric statistics)")
    for number, name in NAMES.items():
        data = make_scenario(number, reference)
        path = SCENARIO_DIR / name
        data.to_csv(path, index=False, float_format="%.8f")
        outliers = data.loc[data["is_legal_outlier"] == 1, "transaction_id"].tolist()
        print(f"{path}: {len(data)} rows; legal outliers: {len(outliers)} {outliers}")


if __name__ == "__main__":
    main()
