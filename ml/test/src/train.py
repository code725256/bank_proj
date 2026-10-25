"""Train and evaluate a Logistic Regression pipeline on a stratified holdout."""
import argparse
import json
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import MODEL_PATH, ROOT, load_data, run_cli


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="Optional path to existing creditcard.csv")
    args = parser.parse_args()
    data = load_data(Path(args.source)) if args.source else load_data()
    X = data.drop(columns="Class")
    y = data["Class"]
    counts = y.value_counts()
    if len(counts) != 2 or counts.min() < 5:
        raise ValueError("Training needs at least 5 rows of each class for a stratified 80/20 split.")
    print(f"Rows: {len(data):,}\nFeatures: {X.shape[1]}\n"
          f"Normal: {counts[0]:,}\nFraud: {counts[1]:,}\nFraud percent: {y.mean()*100:.4f}%", flush=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
    ])
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    probability = model.predict_proba(X_test)[:, 1]
    metrics = {
        "Accuracy": accuracy_score(y_test, predicted),
        "Precision Fraud": precision_score(y_test, predicted, pos_label=1, zero_division=0),
        "Recall Fraud": recall_score(y_test, predicted, pos_label=1, zero_division=0),
        "F1 Fraud": f1_score(y_test, predicted, pos_label=1, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probability),
    }
    matrix = confusion_matrix(y_test, predicted, labels=[0, 1])
    for name, value in metrics.items():
        print(f"{name}: {value:.6f}")
    print("Confusion matrix (rows=actual, columns=predicted; Normal, Fraud):")
    print(matrix)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    report = {"rows": len(data), "features": X.shape[1], "normal": int(counts[0]),
              "fraud": int(counts[1]), "test_rows": len(y_test), "metrics": metrics,
              "confusion_matrix": matrix.tolist(), "random_state": 42, "test_size": 0.2}
    (ROOT / "models/metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Pipeline saved: {MODEL_PATH}")


if __name__ == "__main__":
    run_cli(main)
