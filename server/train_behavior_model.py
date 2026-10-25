"""Train the interpretable-feature model used by the banking demo.

The public ULB dataset is used by ``ml/experiment`` for the scientific
comparison. It contains anonymous PCA columns, so it cannot accept fields
such as "new recipient". This deterministic behaviour simulator exists to make
the end-to-end banking MVP work with meaningful fields. The artifact stores
this limitation explicitly and must not be presented as a production model:
for a real bank, retrain on labelled transfers (the admin panel exports review
decisions as labels: ``/admin-api/fraud/labels.csv``).

Simulator, version 2
--------------------
Legitimate clients are generated with realistic "odd but honest" behaviour
(night transfers, travel, big purchases, forwarding salary to family, group
gifts), so the model does not learn that every outlier is fraud. Fraud is
generated as six schemes seen in banking practice, each with only *some* of
its typical signals present, so classes overlap like they do in reality:

* account takeover — new device, night, far away, failed logins, drains balance;
* social engineering ("move money to a safe account") — own device, daytime,
  large share of balance to a new recipient;
* structuring — repeated similar amounts just below the review threshold;
* money mule transit — young account forwards what it just received;
* paying a collector — the recipient takes money from many people at once;
* card testing / velocity — a burst of small transfers.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import BEHAVIOR_MODEL_PATH, STRUCTURING_THRESHOLD


FEATURES = [
    "amount",
    "hour",
    "is_weekend",
    "is_new_recipient",
    "is_new_device",
    "amount_to_avg_ratio",
    "transactions_1h",
    "transactions_24h",
    "daily_amount_before",
    "amount_to_balance",
    "recipient_transactions_30d",
    "distance_km",
    "failed_attempts_24h",
    "account_age_days",
    "similar_amounts_24h",
    "forwarded_share_1h",
    "new_recipient_amount_24h",
    "recipient_senders_1h",
]
# Risk bands of the bank (fraud_engine.risk_result): 31+ goes to review, 71+ is blocked.
REVIEW_THRESHOLD = 0.31
BLOCK_THRESHOLD = 0.71
SCHEMES = {
    "account_takeover": 0.28,
    "social_engineering": 0.24,
    "structuring": 0.16,
    "mule_transit": 0.14,
    "collector_payment": 0.11,
    "velocity": 0.07,
}
FRAUD_RATE = 0.04
VERSION = "behavior-v3"


def _legitimate(rng, n):
    """Honest clients, including honest outliers."""
    age = np.clip(rng.lognormal(np.log(800), 1.0, n), 1, 6_000)
    young = rng.random(n) < 0.12
    age = np.where(young, rng.integers(1, 31, n), age)
    average = np.clip(rng.lognormal(np.log(22_000), 0.75, n), 500, 900_000)
    amount = average * rng.lognormal(0, 0.55, n)
    big_purchase = rng.random(n) < 0.07  # rent, car, tuition: big but to someone known
    amount = np.where(big_purchase, average * rng.uniform(3, 25, n), amount)
    amount = np.clip(amount, 100, 3_000_000)
    # The floor is a random margin, not a fixed "amount * 1.05": a fixed factor
    # puts thousands of honest rows at exactly the same amount/balance ratio and
    # the model learns that artefact instead of behaviour (fixed in v3).
    balance = np.maximum(
        np.clip(rng.lognormal(np.log(280_000), 0.9, n), 5_000, 8e6),
        amount * rng.uniform(1.02, 2.5, n),
    )

    hour_weights = np.array([1, 0.6, 0.4, 0.3, 0.3, 0.6, 2, 4, 6, 7, 7, 7,
                             8, 7, 7, 7, 7, 7, 7, 6, 5, 4, 3, 2], dtype=float)
    hour = rng.choice(24, n, p=hour_weights / hour_weights.sum())
    # A new client has nobody "known" yet and uses the device it just signed up
    # on: honest first transfers look new-recipient + new-device by design.
    new_recipient = (rng.random(n) < np.where(age < 30, 0.75, 0.22)) & ~big_purchase
    new_device = rng.random(n) < np.select([age < 7, age < 30], [0.92, 0.3], 0.05)
    tx_1h = np.clip(rng.poisson(0.4, n), 0, 6)
    similar = np.clip(rng.poisson(0.25, n), 0, 3)
    split_bill = rng.random(n) < 0.03  # paying several friends the same share
    similar = np.where(split_bill, rng.integers(2, 5, n), similar)
    received = rng.random(n) < 0.15
    forwarded = np.where(received, rng.uniform(0, 0.6, n), 0.0)
    family = received & (rng.random(n) < 0.2) & ~new_recipient  # salary to family
    forwarded = np.where(family, rng.uniform(0.8, 1.0, n), forwarded)
    senders = np.ones(n)
    group_gift = rng.random(n) < 0.04
    senders = np.where(group_gift, rng.integers(2, 7, n), senders)
    travel = rng.random(n) < 0.06
    distance = np.where(travel, rng.uniform(250, 5_000, n), rng.gamma(1.4, 12, n))
    return {
        "amount": amount,
        "hour": hour,
        "is_weekend": rng.binomial(1, 0.28, n),
        "is_new_recipient": new_recipient.astype(int),
        "is_new_device": new_device.astype(int),
        "average": average,
        "balance": balance,
        "transactions_1h": tx_1h,
        "transactions_24h": tx_1h + np.clip(rng.poisson(2.5, n) + similar, 0, 40),
        "daily_amount_before": np.clip(average * rng.gamma(1.0, 1.0, n) - average * 0.5, 0, 3e6),
        "recipient_transactions_30d": np.where(new_recipient, 0, rng.poisson(2.7, n) + 1),
        "distance_km": distance,
        "failed_attempts_24h": np.clip(rng.poisson(0.08, n), 0, 3),
        "account_age_days": age,
        "similar_amounts_24h": similar,
        "forwarded_share_1h": forwarded,
        "new_recipient_amount_24h": np.where(
            new_recipient,
            amount + (rng.random(n) < 0.2) * average * rng.gamma(1.0, 1.0, n),
            (rng.random(n) < 0.15) * average * rng.gamma(1.0, 0.5, n),
        ),
        "recipient_senders_1h": senders,
    }


def _apply_scheme(rng, rows, scheme):
    """Turn honest-looking rows into one fraud scheme; each signal is optional."""
    n = len(rows["amount"])

    def maybe(p):
        return rng.random(n) < p

    def set_where(name, mask, values):
        rows[name] = np.where(mask, values, rows[name])

    if scheme == "account_takeover":
        set_where("is_new_device", maybe(0.9), 1)
        set_where("hour", maybe(0.55), rng.choice([0, 1, 2, 3, 4, 5, 23], n))
        set_where("distance_km", maybe(0.65), rng.uniform(300, 6_000, n))
        set_where("failed_attempts_24h", maybe(0.6), rng.integers(1, 6, n))
        set_where("is_new_recipient", maybe(0.9), 1)
        set_where("amount", maybe(0.8), rows["balance"] * rng.uniform(0.55, 1.0, n))
        set_where("transactions_1h", maybe(0.4), rng.integers(1, 5, n))
    elif scheme == "social_engineering":
        rows["is_new_recipient"] = np.ones(n, dtype=int)
        set_where("is_new_device", maybe(0.85), 0)
        set_where("amount", maybe(0.85), rows["balance"] * rng.uniform(0.45, 1.0, n))
        set_where("transactions_1h", maybe(0.35), rng.integers(1, 4, n))
        rows["new_recipient_amount_24h"] = rows["amount"] * rng.uniform(1.0, 2.5, n)
    elif scheme == "structuring":
        threshold = STRUCTURING_THRESHOLD
        rows["amount"] = threshold * rng.uniform(0.4, 0.98, n)
        rows["similar_amounts_24h"] = rng.integers(2, 7, n)
        rows["transactions_24h"] = rows["transactions_24h"] + rows["similar_amounts_24h"]
        rows["daily_amount_before"] = rows["amount"] * rows["similar_amounts_24h"] * rng.uniform(0.6, 1.0, n)
        set_where("is_new_recipient", maybe(0.6), 1)
        rows["balance"] = np.maximum(rows["balance"], rows["amount"] * rng.uniform(3, 6, n))
    elif scheme == "mule_transit":
        set_where("account_age_days", maybe(0.8), rng.integers(1, 60, n))
        rows["forwarded_share_1h"] = rng.uniform(0.8, 1.3, n)
        set_where("is_new_recipient", maybe(0.85), 1)
        set_where("is_new_device", maybe(0.4), 1)
        # The forwarded share is the core signal; the mule may also hold its own
        # money and look like an ordinary client otherwise.
        set_where("average", maybe(0.5), np.minimum(rows["average"], rng.uniform(1_000, 8_000, n)))
        rows["amount"] = rng.uniform(10_000, 300_000, n)
        rows["balance"] = rows["amount"] * rng.uniform(1.0, 4.0, n)
    elif scheme == "collector_payment":
        rows["recipient_senders_1h"] = rng.integers(4, 16, n)
        rows["is_new_recipient"] = np.ones(n, dtype=int)
        rows["amount"] = rng.uniform(1_000, 60_000, n)
    elif scheme == "velocity":
        rows["transactions_1h"] = rng.integers(5, 16, n)
        rows["transactions_24h"] = rows["transactions_1h"] + rng.integers(0, 10, n)
        rows["amount"] = rng.uniform(300, 6_000, n)
        set_where("failed_attempts_24h", maybe(0.5), rng.integers(1, 5, n))
        set_where("is_new_recipient", maybe(0.6), 1)
        set_where("similar_amounts_24h", maybe(0.6), rng.integers(3, 12, n))
    rows["recipient_transactions_30d"] = np.where(
        rows["is_new_recipient"] == 1, 0, rows["recipient_transactions_30d"]
    )
    new_total = np.maximum(rows["new_recipient_amount_24h"], rows["amount"])
    rows["new_recipient_amount_24h"] = np.where(
        rows["is_new_recipient"] == 1, new_total, rows["new_recipient_amount_24h"]
    )
    return rows


def _frame(rows):
    frame = pd.DataFrame(
        {
            **{name: rows[name] for name in FEATURES if name in rows},
            "amount_to_avg_ratio": np.clip(rows["amount"] / rows["average"], 0, 100),
            "amount_to_balance": np.clip(rows["amount"] / rows["balance"], 0, 25),
        }
    )
    return frame[FEATURES].astype(float)


def generate_training_data(rows: int = 80_000, random_state: int = 42):
    """Reproducible labelled behaviour: honest clients plus six fraud schemes."""
    rng = np.random.default_rng(random_state)
    fraud_total = int(rows * FRAUD_RATE)
    frames = [_frame(_legitimate(rng, rows - fraud_total))]
    labels = [np.zeros(rows - fraud_total, dtype=int)]
    scheme_labels = ["legitimate"] * (rows - fraud_total)
    for scheme, share in SCHEMES.items():
        count = int(fraud_total * share)
        frames.append(_frame(_apply_scheme(rng, _legitimate(rng, count), scheme)))
        labels.append(np.ones(count, dtype=int))
        scheme_labels += [scheme] * count
    X = pd.concat(frames, ignore_index=True)
    y = pd.Series(np.concatenate(labels), name="is_fraud")
    schemes = pd.Series(scheme_labels, name="scheme")
    # 0.5 % label noise: missed fraud and false complaints exist in real data too.
    flip = rng.random(len(y)) < 0.005
    y = pd.Series(np.where(flip, 1 - y, y), name="is_fraud")
    order = rng.permutation(len(X))
    return (
        X.iloc[order].reset_index(drop=True),
        y.iloc[order].reset_index(drop=True),
        schemes.iloc[order].reset_index(drop=True),
    )


def _metrics(y_true, probability):
    flagged = (probability >= REVIEW_THRESHOLD).astype(int)
    blocked = (probability >= BLOCK_THRESHOLD).astype(int)
    return {
        "threshold": REVIEW_THRESHOLD,
        "precision_fraud": float(precision_score(y_true, flagged, zero_division=0)),
        "recall_fraud": float(recall_score(y_true, flagged, zero_division=0)),
        "f1_fraud": float(f1_score(y_true, flagged, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "confusion_matrix": confusion_matrix(y_true, flagged, labels=[0, 1]).tolist(),
        "high_risk": {
            "threshold": BLOCK_THRESHOLD,
            "precision_fraud": float(precision_score(y_true, blocked, zero_division=0)),
            "recall_fraud": float(recall_score(y_true, blocked, zero_division=0)),
        },
    }


def _importance(model, X_sample):
    """Mean |SHAP| per feature, so the admin panel can show global importance."""
    try:
        import shap

        values = shap.TreeExplainer(model).shap_values(X_sample)
        values = np.asarray(values[1] if isinstance(values, list) else values)
        if values.ndim == 3:
            values = values[:, :, 1]
        scores = np.abs(values).mean(axis=0)
    except Exception:  # LR pipeline or shap missing
        classifier = model.named_steps["classifier"] if hasattr(model, "named_steps") else model
        scores = np.abs(getattr(classifier, "coef_", np.ones((1, len(FEATURES))))[0])
    total = float(scores.sum()) or 1.0
    return sorted(
        (
            {"feature": name, "importance": round(float(score) / total, 6)}
            for name, score in zip(FEATURES, scores)
        ),
        key=lambda item: item["importance"],
        reverse=True,
    )


def train_and_save(path: Path = BEHAVIOR_MODEL_PATH, rows: int = 80_000):
    X, y, schemes = generate_training_data(rows=rows)
    X_train, X_rest, y_train, y_rest, _, schemes_rest = train_test_split(
        X, y, schemes, test_size=0.4, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test, _, schemes_test = train_test_split(
        X_rest, y_rest, schemes_rest, test_size=0.5, stratify=y_rest, random_state=42
    )
    # No class re-weighting: the probability must stay a probability, because
    # the bank's 0–30 / 31–70 / 71–100 bands are read straight from it.
    models = {
        "Logistic Regression": Pipeline(
            [("scaler", StandardScaler()),
             ("classifier", LogisticRegression(max_iter=2_000, random_state=42))]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, max_features=0.5, n_jobs=-1, random_state=42
        ),
        "Histogram Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30,
            l2_regularization=1.0, early_stopping=False, random_state=42,
        ),
    }
    validation, comparison = {}, {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        validation[name] = _metrics(y_val, model.predict_proba(X_val)[:, 1])
        comparison[name] = _metrics(y_test, model.predict_proba(X_test)[:, 1])

    # Chosen on validation only; the test numbers are reported, never tuned on.
    selected_name = max(
        validation, key=lambda name: (validation[name]["f1_fraud"], validation[name]["pr_auc"])
    )
    selected_model = models[selected_name]
    test_probability = selected_model.predict_proba(X_test)[:, 1]
    recall_by_scheme = {
        scheme: round(float((test_probability[(schemes_test == scheme).to_numpy()] >= REVIEW_THRESHOLD).mean()), 4)
        for scheme in SCHEMES
    }
    legit = (schemes_test == "legitimate").to_numpy()
    # A CSV or a form rounds values; the decision must not hinge on the 5th digit.
    rounded_probability = selected_model.predict_proba(X_test.round(4))[:, 1]
    flipped = (test_probability >= REVIEW_THRESHOLD) != (rounded_probability >= REVIEW_THRESHOLD)
    artifact = {
        "model": selected_model,
        "features": FEATURES,
        "selected_model": selected_name,
        "metrics": comparison,
        "validation": validation,
        "recall_by_scheme": recall_by_scheme,
        "false_alarm_rate": round(float((test_probability[legit] >= REVIEW_THRESHOLD).mean()), 5),
        "rounding_flip_rate": round(float(flipped.mean()), 5),
        "importance": _importance(selected_model, X_test.sample(2_000, random_state=42)),
        "training": {
            "rows": int(len(X)),
            "fraud": int(y.sum()),
            "fraud_rate": float(y.mean()),
            "split": "60/20/20 train/validation/test, selection on validation",
            "schemes": SCHEMES,
            "label_noise": 0.005,
            "random_state": 42,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source": "deterministic synthetic behaviour simulator v3 (6 fraud schemes)",
            "production_ready": False,
        },
        "baseline": X[y == 0].median().to_dict(),
        "version": VERSION,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path, compress=3)
    path.with_suffix(".metrics.json").write_text(
        json.dumps(
            {
                key: artifact[key]
                for key in ("selected_model", "metrics", "validation", "recall_by_scheme",
                            "false_alarm_rate", "rounding_flip_rate", "importance", "training",
                            "version")
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return artifact


if __name__ == "__main__":
    trained = train_and_save()
    best = trained["metrics"][trained["selected_model"]]
    print(f"Saved: {BEHAVIOR_MODEL_PATH}")
    print(f"Selected: {trained['selected_model']} ({trained['version']})")
    print(
        f"Test: precision {best['precision_fraud']:.3f}, recall {best['recall_fraud']:.3f}, "
        f"F1 {best['f1_fraud']:.3f}, PR-AUC {best['pr_auc']:.3f}, "
        f"false alarms {trained['false_alarm_rate']:.2%}, "
        f"decisions changed by rounding {trained['rounding_flip_rate']:.2%}"
    )
    print("Recall by scheme:", trained["recall_by_scheme"])
