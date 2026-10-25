"""Reproducible benchmark for fraud detection on the ULB credit-card dataset.

The script deliberately keeps model selection on the validation split.  The test
split is evaluated only after the best model and every model-specific threshold
have been frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


EXPERIMENT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_ROOT.parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "base" / "creditcard.csv"
FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
TARGET = "Class"
EXPECTED_COLUMNS = [*FEATURES, TARGET]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help=f"Path to creditcard.csv (default: {DEFAULT_DATASET})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=EXPERIMENT_ROOT,
        help="Directory in which reports/ and models/ are created.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--min-recall",
        type=float,
        default=0.80,
        help="Minimum validation recall used while choosing a decision threshold.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use smaller ensembles for a fast smoke run; all dataset rows are still used.",
    )
    parser.add_argument("--shap-samples", type=int, default=500)
    parser.add_argument("--skip-shap", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def class_summary(values: pd.Series) -> dict[str, Any]:
    counts = values.value_counts().reindex([0, 1], fill_value=0)
    total = int(len(values))
    return {
        "normal": int(counts.loc[0]),
        "fraud": int(counts.loc[1]),
        "fraud_fraction": float(counts.loc[1] / total),
        "fraud_percent": float(counts.loc[1] / total * 100),
    }


def load_and_validate_dataset(path: Path) -> pd.DataFrame:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"Dataset not found: {path}")
    try:
        data = pd.read_csv(path)
    except (OSError, ValueError, UnicodeError, pd.errors.ParserError) as exc:
        raise ValueError(f"Cannot read dataset: {exc}") from exc
    if data.empty:
        raise ValueError("Dataset is empty.")
    missing = [column for column in EXPECTED_COLUMNS if column not in data.columns]
    extra = [column for column in data.columns if column not in EXPECTED_COLUMNS]
    if missing or extra:
        details = []
        if missing:
            details.append("missing=" + ",".join(missing))
        if extra:
            details.append("unexpected=" + ",".join(extra))
        raise ValueError("Dataset schema mismatch: " + "; ".join(details))
    try:
        data = data[EXPECTED_COLUMNS].apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError("Every dataset column must be numeric.") from exc
    if not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("Dataset contains missing or infinite values.")
    if not data[TARGET].isin([0, 1]).all():
        raise ValueError("Class must contain only 0 (normal) and 1 (fraud).")
    data[TARGET] = data[TARGET].astype(np.int8)
    counts = data[TARGET].value_counts()
    if len(counts) != 2 or int(counts.min()) < 10:
        raise ValueError("Dataset needs both classes and at least 10 rows of each class.")
    return data


def numeric_description(data: pd.DataFrame) -> dict[str, dict[str, float]]:
    description = data.describe(percentiles=[0.25, 0.5, 0.75]).T
    fields = ["min", "25%", "50%", "mean", "75%", "max", "std"]
    return {
        str(column): {field: float(description.loc[column, field]) for field in fields}
        for column in description.index
    }


def build_dataset_analysis(
    original: pd.DataFrame, deduplicated: pd.DataFrame, dataset_path: Path
) -> dict[str, Any]:
    try:
        displayed_path = dataset_path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        displayed_path = str(dataset_path.resolve())
    correlations = (
        deduplicated.corr(numeric_only=True)[TARGET]
        .drop(TARGET)
        .abs()
        .sort_values(ascending=False)
    )
    amount_by_class: dict[str, dict[str, float]] = {}
    for label, name in ((0, "normal"), (1, "fraud")):
        values = deduplicated.loc[deduplicated[TARGET] == label, "Amount"]
        amount_by_class[name] = {
            "min": float(values.min()),
            "median": float(values.median()),
            "mean": float(values.mean()),
            "max": float(values.max()),
        }
    return {
        "dataset_path": displayed_path,
        "dataset_sha256": sha256_file(dataset_path),
        "columns": EXPECTED_COLUMNS,
        "feature_count": len(FEATURES),
        "rows_original": int(len(original)),
        "rows_after_full_deduplication": int(len(deduplicated)),
        "full_duplicates_removed": int(len(original) - len(deduplicated)),
        "missing_values_total": int(original.isna().sum().sum()),
        "infinite_values_total": int(np.isinf(original.to_numpy(dtype=float)).sum()),
        "class_distribution_original": class_summary(original[TARGET]),
        "class_distribution_after_deduplication": class_summary(deduplicated[TARGET]),
        "amount_by_class_after_deduplication": amount_by_class,
        "top_absolute_correlations_with_class": {
            str(feature): float(value) for feature, value in correlations.head(15).items()
        },
        "numeric_summary_after_deduplication": numeric_description(deduplicated),
    }


def stratified_train_validation_test_split(
    data: pd.DataFrame, random_state: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Return a reproducible 60/20/20 split after callers have deduplicated rows."""
    X = data[FEATURES]
    y = data[TARGET]
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=random_state,
        stratify=y,
    )
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.25,
        random_state=random_state,
        stratify=y_train_val,
    )
    return X_train, X_validation, X_test, y_train, y_validation, y_test


def build_models(random_state: int, quick: bool = False) -> dict[str, Pipeline]:
    forest_trees = 30 if quick else 100
    boosting_iterations = 40 if quick else 140
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        solver="lbfgs",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=forest_trees,
                        max_depth=14,
                        min_samples_leaf=2,
                        max_features="sqrt",
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                )
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        learning_rate=0.08,
                        max_iter=boosting_iterations,
                        max_leaf_nodes=31,
                        min_samples_leaf=20,
                        l2_regularization=1.0,
                        class_weight="balanced",
                        early_stopping=True,
                        validation_fraction=0.10,
                        random_state=random_state,
                    ),
                )
            ]
        ),
        "lightgbm": Pipeline(
            [
                (
                    "classifier",
                    LGBMClassifier(
                        n_estimators=boosting_iterations * 2,
                        learning_rate=0.05,
                        num_leaves=31,
                        min_child_samples=20,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        reg_lambda=1.0,
                        class_weight="balanced",
                        n_jobs=-1,
                        # Same result on every run and machine (multithreaded
                        # histogram building is otherwise order-dependent).
                        deterministic=True,
                        force_row_wise=True,
                        random_state=random_state,
                        verbose=-1,
                    ),
                )
            ]
        ),
    }


def select_threshold(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    minimum_recall: float,
) -> dict[str, float]:
    if not 0 < minimum_recall <= 1:
        raise ValueError("minimum_recall must be in the interval (0, 1].")
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    candidates: list[tuple[float, float, float, float]] = []
    for candidate_precision, candidate_recall, threshold in zip(
        precision[:-1], recall[:-1], thresholds
    ):
        if not np.isfinite(threshold) or candidate_recall < minimum_recall:
            continue
        denominator = candidate_precision + candidate_recall
        candidate_f1 = (
            0.0 if denominator == 0 else 2 * candidate_precision * candidate_recall / denominator
        )
        candidates.append(
            (
                float(candidate_f1),
                float(candidate_precision),
                float(threshold),
                float(candidate_recall),
            )
        )
    if not candidates:
        raise ValueError("No finite validation threshold satisfies the recall constraint.")
    best_f1, best_precision, best_threshold, best_recall = max(candidates)
    return {
        "threshold": best_threshold,
        "precision": best_precision,
        "recall": best_recall,
        "f1": best_f1,
    }


def evaluate_probabilities(
    y_true: pd.Series | np.ndarray, probabilities: np.ndarray, threshold: float
) -> dict[str, Any]:
    predicted = (probabilities >= threshold).astype(np.int8)
    matrix = confusion_matrix(y_true, predicted, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision_fraud": float(precision_score(y_true, predicted, zero_division=0)),
        "recall_fraud": float(recall_score(y_true, predicted, zero_division=0)),
        "f1_fraud": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc_average_precision": float(average_precision_score(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
    }


def split_summary(values: pd.Series) -> dict[str, Any]:
    return {"rows": int(len(values)), **class_summary(values)}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def artifact_bundle(
    model: Pipeline,
    model_name: str,
    threshold: float,
    dataset_sha256: str,
    random_state: int,
    minimum_recall: float,
) -> dict[str, Any]:
    return {
        "artifact_version": 1,
        "model_name": model_name,
        "model": model,
        "threshold": float(threshold),
        "feature_names": FEATURES,
        "target_name": TARGET,
        "classes": [0, 1],
        "dataset_sha256": dataset_sha256,
        "random_state": random_state,
        "threshold_policy": {
            "objective": "maximum validation F1 subject to minimum fraud recall",
            "minimum_validation_recall": minimum_recall,
        },
    }


def _positive_class_shap_values(raw_values: Any, sample_count: int) -> np.ndarray:
    values = raw_values.values if hasattr(raw_values, "values") else raw_values
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    values = np.asarray(values)
    if values.ndim == 3:
        if values.shape[0] == sample_count:
            values = values[:, :, 1 if values.shape[2] > 1 else 0]
        elif values.shape[1] == sample_count:
            values = values[1 if values.shape[0] > 1 else 0]
    if values.ndim != 2 or values.shape[0] != sample_count:
        raise ValueError(f"Unexpected SHAP value shape: {values.shape}")
    return values


def create_shap_report(
    model: Pipeline,
    model_name: str,
    X_reference: pd.DataFrame,
    output_path: Path,
    random_state: int,
    sample_limit: int,
    skip: bool,
) -> dict[str, Any]:
    if skip:
        report = {"status": "skipped", "reason": "disabled with --skip-shap"}
        write_json(output_path, report)
        return report
    try:
        import shap  # type: ignore
    except ImportError:
        report = {
            "status": "skipped",
            "reason": "optional dependency 'shap' is not installed",
        }
        write_json(output_path, report)
        return report

    try:
        sample_count = min(max(1, sample_limit), len(X_reference))
        sample = X_reference.sample(n=sample_count, random_state=random_state)
        background_count = min(200, len(X_reference))
        background = X_reference.sample(n=background_count, random_state=random_state + 1)
        classifier = model.named_steps["classifier"]
        if "scaler" in model.named_steps:
            scaler = model.named_steps["scaler"]
            sample_values = scaler.transform(sample)
            background_values = scaler.transform(background)
            explainer = shap.LinearExplainer(classifier, background_values)
            raw_values = explainer.shap_values(sample_values)
        else:
            sample_values = sample.to_numpy(dtype=float)
            try:
                explainer = shap.TreeExplainer(classifier)
                raw_values = explainer.shap_values(sample_values)
            except Exception:
                explainer = shap.Explainer(
                    classifier.predict_proba, background.to_numpy(dtype=float)
                )
                raw_values = explainer(sample_values)
        values = _positive_class_shap_values(raw_values, sample_count)
        mean_absolute = np.abs(values).mean(axis=0)
        ranking = sorted(
            (
                {"feature": feature, "mean_absolute_shap": float(importance)}
                for feature, importance in zip(FEATURES, mean_absolute)
            ),
            key=lambda item: item["mean_absolute_shap"],
            reverse=True,
        )
        report = {
            "status": "created",
            "model_name": model_name,
            "sample_rows": sample_count,
            "importance": ranking,
            "interpretation_warning": (
                "V1-V28 are anonymized PCA components; SHAP can rank them but cannot turn "
                "them into business concepts such as recipient or device risk."
            ),
        }
    except Exception as exc:  # SHAP support differs across optional dependency versions.
        report = {
            "status": "error",
            "reason": f"{type(exc).__name__}: {exc}",
            "model_name": model_name,
        }
    write_json(output_path, report)
    return report


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    if not 0 < args.min_recall <= 1:
        raise ValueError("--min-recall must be in the interval (0, 1].")
    if args.shap_samples < 1:
        raise ValueError("--shap-samples must be positive.")

    dataset_path = args.dataset.expanduser().resolve()
    output_root = args.output_dir.expanduser().resolve()
    reports_dir = output_root / "reports"
    models_dir = output_root / "models"
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    original = load_and_validate_dataset(dataset_path)
    deduplicated = original.drop_duplicates(keep="first").reset_index(drop=True)
    analysis = build_dataset_analysis(original, deduplicated, dataset_path)
    write_json(reports_dir / "dataset_analysis.json", analysis)

    X_train, X_validation, X_test, y_train, y_validation, y_test = (
        stratified_train_validation_test_split(deduplicated, args.random_state)
    )
    models = build_models(args.random_state, args.quick)
    fitted: dict[str, Pipeline] = {}
    model_results: dict[str, dict[str, Any]] = {}

    print(
        f"Rows: {len(original):,}; after full deduplication: {len(deduplicated):,}; "
        f"fraud: {int(deduplicated[TARGET].sum()):,}",
        flush=True,
    )
    for model_name, model in models.items():
        print(f"Training {model_name}...", flush=True)
        model.fit(X_train, y_train)
        validation_probability = model.predict_proba(X_validation)[:, 1]
        threshold_selection = select_threshold(
            y_validation, validation_probability, args.min_recall
        )
        validation_metrics = evaluate_probabilities(
            y_validation, validation_probability, threshold_selection["threshold"]
        )
        fitted[model_name] = model
        model_results[model_name] = {
            "threshold_selection": threshold_selection,
            "validation": validation_metrics,
        }

    best_model_name = max(
        model_results,
        key=lambda name: (
            model_results[name]["validation"]["f1_fraud"],
            model_results[name]["validation"]["pr_auc_average_precision"],
            model_results[name]["validation"]["precision_fraud"],
        ),
    )

    for model_name, model in fitted.items():
        threshold = model_results[model_name]["threshold_selection"]["threshold"]
        test_probability = model.predict_proba(X_test)[:, 1]
        model_results[model_name]["test"] = evaluate_probabilities(
            y_test, test_probability, threshold
        )
        bundle = artifact_bundle(
            model,
            model_name,
            threshold,
            analysis["dataset_sha256"],
            args.random_state,
            args.min_recall,
        )
        joblib.dump(bundle, models_dir / f"{model_name}.joblib", compress=3)

    best_bundle = artifact_bundle(
        fitted[best_model_name],
        best_model_name,
        model_results[best_model_name]["threshold_selection"]["threshold"],
        analysis["dataset_sha256"],
        args.random_state,
        args.min_recall,
    )
    joblib.dump(best_bundle, models_dir / "best_model.joblib", compress=3)

    shap_path = reports_dir / "shap_global_importance.json"
    shap_report = create_shap_report(
        fitted[best_model_name],
        best_model_name,
        X_validation,
        shap_path,
        args.random_state,
        args.shap_samples,
        args.skip_shap,
    )

    comparison = {
        "experiment_version": 1,
        "dataset_sha256": analysis["dataset_sha256"],
        "deduplication": "full-row duplicates removed before splitting",
        "random_state": args.random_state,
        "split": {
            "strategy": "stratified random split after deduplication",
            "train_fraction": 0.60,
            "validation_fraction": 0.20,
            "test_fraction": 0.20,
            "train": split_summary(y_train),
            "validation": split_summary(y_validation),
            "test": split_summary(y_test),
        },
        "threshold_policy": {
            "selection_split": "validation",
            "objective": "maximum F1 subject to minimum fraud recall",
            "minimum_recall": args.min_recall,
        },
        "best_model_selection": {
            "selection_split": "validation",
            "primary_metric": "f1_fraud",
            "tie_breakers": ["pr_auc_average_precision", "precision_fraud"],
            "best_model": best_model_name,
        },
        "models": model_results,
        "xai": {
            "report": shap_path.relative_to(output_root).as_posix(),
            "status": shap_report["status"],
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "quick_mode": bool(args.quick),
    }
    write_json(reports_dir / "model_comparison.json", comparison)

    print(f"Best model (validation only): {best_model_name}")
    for name, result in model_results.items():
        test = result["test"]
        print(
            f"{name}: threshold={test['threshold']:.6f}, "
            f"precision={test['precision_fraud']:.4f}, "
            f"recall={test['recall_fraud']:.4f}, f1={test['f1_fraud']:.4f}, "
            f"ROC-AUC={test['roc_auc']:.4f}, PR-AUC={test['pr_auc_average_precision']:.4f}"
        )
    print(f"Reports: {reports_dir}")
    print(f"Models: {models_dir}")
    return comparison


def main() -> None:
    try:
        run_experiment(parse_args())
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
