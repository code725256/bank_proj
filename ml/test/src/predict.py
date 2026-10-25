"""Inspect one or several labeled transactions using the saved pipeline."""
import argparse
from pathlib import Path

import joblib

from common import FEATURES, MODEL_PATH, load_data, run_cli


def risk_result(probability):
    score = round(float(probability) * 100)
    if score <= 30:
        return score, "LOW", "NORMAL"
    if score <= 70:
        return score, "MEDIUM", "REVIEW REQUIRED"
    return score, "HIGH", "SUSPICIOUS"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--random", action="store_true", help="Sample without replacement")
    mode.add_argument("--index", type=int, help="Zero-based CSV row index")
    parser.add_argument("--count", type=int, default=None, help="Number of random rows (default: 1)")
    parser.add_argument("--source", help="Optional path to existing creditcard.csv")
    args = parser.parse_args()
    if args.count is not None and not args.random:
        parser.error("--count is only valid with --random")
    count = args.count if args.count is not None else 1
    if count < 1:
        parser.error("--count must be positive")
    if not MODEL_PATH.is_file():
        raise ValueError("Model not found.\nRun first: python src/train.py")
    data = load_data(Path(args.source)) if args.source else load_data()
    if args.random:
        if count > len(data):
            raise ValueError(f"--count cannot exceed dataset size ({len(data)}).")
        rows = data.sample(n=count)
    else:
        if not 0 <= args.index < len(data):
            raise ValueError(f"Index must be between 0 and {len(data)-1}.")
        rows = data.iloc[[args.index]]
    try:
        model = joblib.load(MODEL_PATH)
        if list(model.feature_names_in_) != FEATURES or list(model.classes_) != [0, 1]:
            raise ValueError("Model schema does not match the dataset.")
        probabilities = model.predict_proba(rows[FEATURES])[:, 1]
    except Exception as exc:
        raise ValueError(f"Cannot use saved model: {exc}\nRun: python src/train.py") from exc
    if len(rows) == 1:
        row = rows.iloc[0]
        score, level, decision = risk_result(probabilities[0])
        print("=" * 30 + "\nTRANSACTION ANALYSIS\n" + "=" * 30)
        print(f"ID: {rows.index[0]}\nAmount: {row['Amount']:.2f}\nTime: {row['Time']:g}\n")
        print(f"Fraud probability: {probabilities[0]*100:.2f} %\nRisk score: {score} / 100\n"
              f"Risk level: {level}\nDecision: {decision}\n")
        print(f"Actual class: {'FRAUD' if row['Class'] == 1 else 'NORMAL'}\n" + "=" * 30)
    else:
        print(f"{'ID':<8} {'Amount':>12} {'Fraud %':>10} {'Score':>6} {'Risk':<8} {'Actual':<7} Decision")
        detected = 0
        for (index, row), probability in zip(rows.iterrows(), probabilities):
            score, level, decision = risk_result(probability)
            detected += level == "HIGH"
            actual = "FRAUD" if row["Class"] == 1 else "NORMAL"
            print(f"{index:<8} {row['Amount']:>12.2f} {probability*100:>10.2f} {score:>6} {level:<8} {actual:<7} {decision}")
        print(f"\nDetected fraud: {detected} (HIGH risk / SUSPICIOUS)\nActual fraud: {int(rows['Class'].sum())}")


if __name__ == "__main__":
    run_cli(main)
