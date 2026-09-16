from pathlib import Path

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "creditcard.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "logistic_regression.joblib"


def load_dataset():
    if not DATASET_PATH.exists():
        print()
        print("ERROR: Dataset not found.")
        print("Expected file:")
        print(DATASET_PATH)
        print()
        print("Place creditcard.csv next to rtTrain.py")
        return None

    try:
        data = pd.read_csv(DATASET_PATH)
    except Exception as error:
        print()
        print("ERROR: Cannot read dataset.")
        print(error)
        return None

    if data.empty:
        print()
        print("ERROR: Dataset is empty.")
        return None

    if "Class" not in data.columns:
        print()
        print("ERROR: Column 'Class' not found.")
        return None

    if data["Class"].isna().any():
        print()
        print("ERROR: Column 'Class' contains empty values.")
        return None

    classes = set(data["Class"].unique())

    if not classes.issubset({0, 1}):
        print()
        print("ERROR: Class must contain only:")
        print("0 = Normal")
        print("1 = Fraud")
        print()
        print("Found values:", classes)
        return None

    return data


def print_dataset_info(data):
    total = len(data)
    normal_count = int((data["Class"] == 0).sum())
    fraud_count = int((data["Class"] == 1).sum())
    fraud_percent = fraud_count / total * 100

    print()
    print("=" * 55)
    print("DATASET INFORMATION")
    print("=" * 55)
    print(f"Rows:              {total}")
    print(f"Features:          {len(data.columns) - 1}")
    print(f"Normal:            {normal_count}")
    print(f"Fraud:             {fraud_count}")
    print(f"Fraud percentage:  {fraud_percent:.4f} %")
    print("=" * 55)


def main():
    print()
    print("Loading dataset...")

    data = load_dataset()

    if data is None:
        return

    print("Dataset loaded successfully.")

    print_dataset_info(data)

    X = data.drop(columns=["Class"])
    y = data["Class"]

    non_numeric = X.select_dtypes(exclude="number").columns.tolist()

    if non_numeric:
        print()
        print("ERROR: Non-numeric columns found:")
        print(", ".join(non_numeric))
        return

    if X.isnull().any().any():
        print()
        print("ERROR: Dataset contains missing values.")
        return

    print()
    print("Splitting dataset...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print(f"Train samples: {len(X_train)}")
    print(f"Test samples:  {len(X_test)}")

    model = Pipeline(
        [
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )

    print()
    print("Training Logistic Regression...")
    print()

    model.fit(X_train, y_train)

    print("Training completed.")

    y_pred = model.predict(X_test)
    y_probability = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        pos_label=1,
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        y_pred,
        pos_label=1,
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        y_pred,
        pos_label=1,
        zero_division=0,
    )

    roc_auc = roc_auc_score(
        y_test,
        y_probability,
    )

    matrix = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = matrix.ravel()

    print()
    print("=" * 55)
    print("MODEL RESULTS")
    print("=" * 55)
    print(f"Accuracy:        {accuracy:.6f}")
    print(f"Precision Fraud: {precision:.6f}")
    print(f"Recall Fraud:    {recall:.6f}")
    print(f"F1 Fraud:        {f1:.6f}")
    print(f"ROC-AUC:         {roc_auc:.6f}")

    print()
    print("Confusion Matrix:")
    print()
    print(matrix)

    print()
    print("Confusion Matrix details:")
    print(f"True Normal:      {tn}")
    print(f"False Fraud:      {fp}")
    print(f"Missed Fraud:     {fn}")
    print(f"Detected Fraud:   {tp}")
    print("=" * 55)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        model,
        MODEL_PATH,
    )

    print()
    print("Model saved successfully:")
    print(MODEL_PATH)

    print()
    print("Training finished.")


if __name__ == "__main__":
    main()