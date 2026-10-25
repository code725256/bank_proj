"""Score synthetic scenarios with the existing model and transparent sequence rules."""
import argparse
from collections import defaultdict

import joblib
import pandas as pd

from scenario_loader import FEATURES, find_model, load_scenario, model_input


def analyze_behavior(data):
    history = defaultdict(list)
    results = []
    for row in data.itertuples(index=False):
        client = row.client_id
        current_time = pd.Timestamp(row.timestamp)
        previous = history[client]
        recent5 = [(t, amount, recipient) for t, amount, recipient in previous
                   if current_time - t <= pd.Timedelta(minutes=5)]
        recent30 = [(t, amount, recipient) for t, amount, recipient in previous
                    if current_time - t <= pd.Timedelta(minutes=30)]
        n5, n30 = len(recent5) + 1, len(recent30) + 1
        a5 = sum(item[1] for item in recent5) + row.amount
        a30 = sum(item[1] for item in recent30) + row.amount
        recipient_count = sum(item[2] == row.recipient_account for item in previous) + 1
        mean = sum(item[1] for item in previous) / len(previous) if previous else row.amount
        ratio = row.amount / mean if mean > 0 else 1.0
        is_new = int(recipient_count == 1)
        seconds_since = (current_time - previous[-1][0]).total_seconds() if previous else None
        # No ground truth or scenario marker is read here.
        behavior = min(30, (15 if ratio >= 5 else 0) + (10 if is_new and previous else 0)
                       + (5 if seconds_since is not None and seconds_since < 60 else 0))
        velocity = 50 if n5 >= 4 and a5 >= 1500 else 25 if n5 >= 3 and a5 >= 1000 else 0
        concentration = 25 if recipient_count >= 4 and a30 >= 1500 else 0
        results.append({
            "transactions_last_5min": n5, "transactions_last_30min": n30,
            "amount_last_5min": round(a5, 2), "amount_last_30min": round(a30, 2),
            "unique_recipients_last_30min": len({x[2] for x in recent30} | {row.recipient_account}),
            "recipient_transaction_count": recipient_count,
            "amount_vs_client_average": round(ratio, 3), "is_new_recipient": is_new,
            "time_since_last_transaction": seconds_since,
            "behavior_risk": behavior, "velocity_risk": velocity,
            "recipient_concentration_risk": concentration,
        })
        previous.append((current_time, row.amount, row.recipient_account))
    return pd.DataFrame(results)


def score_scenario(data, model=None):
    behavior = analyze_behavior(data)
    probabilities = model.predict_proba(model_input(data))[:, 1] if model is not None else [None] * len(data)
    result = pd.concat([data.reset_index(drop=True), behavior], axis=1)
    result["model_probability"] = probabilities
    # The legacy balanced classifier is uncalibrated; its contribution is capped at 20 points.
    result["existing_model_risk"] = [min(20, round(float(p) * 20)) if p is not None else 0
                                     for p in probabilities]
    result["final_risk_score"] = (result["existing_model_risk"] + result["behavior_risk"]
                                  + result["velocity_risk"] + result["recipient_concentration_risk"]).clip(upper=100)
    result["risk_level"] = result["final_risk_score"].map(
        lambda score: "HIGH" if score >= 71 else "MEDIUM" if score >= 31 else "LOW")
    result["decision"] = result["risk_level"].map(
        {"LOW": "NORMAL", "MEDIUM": "REVIEW REQUIRED", "HIGH": "SUSPICIOUS - REVIEW"})
    return result


def show_result(number, result):
    print(f"\nSCENARIO {number}")
    print(f"Transactions: {len(result)}")
    print(f"Legal: {int(result['ground_truth'].isin(['LEGAL', 'LEGAL_OUTLIER']).sum())}")
    print(f"Legal outliers: {int(result['is_legal_outlier'].sum())}")
    print(f"Suspicious pattern transactions: {int(result['is_coordinated_pattern'].sum())}")
    if number == 2:
        ids = result.loc[result["is_legal_outlier"] == 1, "transaction_id"].tolist()
        print(f"Legal outlier IDs: {', '.join(ids)}")
        print(f"False positives (HIGH on legal): {int(result['risk_level'].eq('HIGH').sum())}")
    if number == 3:
        print(f"Coordinated transactions: {int(result['is_coordinated_pattern'].sum())}")
        print(f"Maximum transactions in 5 minutes: {int(result['transactions_last_5min'].max())}")
        print(f"Maximum amount in 5 minutes: {result['amount_last_5min'].max():.2f}")
        hub = result[result["recipient_account"] == "SYN-ACC-HUB"]
        print(f"Repeated recipient count: {len(hub)}")
    overall = "HIGH" if result["risk_level"].eq("HIGH").any() else (
        "MEDIUM" if result["risk_level"].eq("MEDIUM").any() else "LOW")
    print(f"Final scenario risk: {overall}")
    print("transaction_id | ground_truth | model_probability | behavior_risk | final_risk_score | decision")
    for row in result.itertuples(index=False):
        probability = "N/A" if pd.isna(row.model_probability) else f"{row.model_probability:.4f}"
        print(f"{row.transaction_id} | {row.ground_truth} | {probability} | "
              f"{row.behavior_risk} | {row.final_risk_score} | {row.decision}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--scenario", type=int, choices=(1, 2, 3))
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--model", help="Existing joblib model (auto-detected by default)")
    args = parser.parse_args()
    model_path = find_model(args.model)
    model = None
    if model_path is not None:
        model = joblib.load(model_path)
        if list(model.feature_names_in_) != FEATURES or list(model.classes_) != [0, 1]:
            raise ValueError(f"Model schema mismatch: {model_path}")
        print(f"Model: {model_path}")
    else:
        print("Model unavailable: behavior-only results; model_probability=N/A")
    for number in (1, 2, 3) if args.all else (args.scenario,):
        show_result(number, score_scenario(load_scenario(number), model))


if __name__ == "__main__":
    main()
