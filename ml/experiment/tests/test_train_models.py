"""Unit tests for the reproducible experiment utilities."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_models import (  # noqa: E402
    FEATURES,
    TARGET,
    build_models,
    evaluate_probabilities,
    select_threshold,
    stratified_train_validation_test_split,
)


class ExperimentTests(unittest.TestCase):
    @staticmethod
    def sample_data(rows: int = 1000) -> pd.DataFrame:
        features, target = make_classification(
            n_samples=rows,
            n_features=len(FEATURES),
            n_informative=12,
            n_redundant=4,
            weights=[0.90, 0.10],
            random_state=7,
        )
        data = pd.DataFrame(features, columns=FEATURES)
        data[TARGET] = target.astype(np.int8)
        return data

    def test_split_is_reproducible_stratified_and_disjoint(self):
        data = self.sample_data()
        first = stratified_train_validation_test_split(data, random_state=42)
        second = stratified_train_validation_test_split(data, random_state=42)
        X_train, X_validation, X_test, y_train, y_validation, y_test = first

        self.assertEqual((len(X_train), len(X_validation), len(X_test)), (600, 200, 200))
        self.assertTrue(X_train.index.equals(second[0].index))
        self.assertTrue(X_validation.index.equals(second[1].index))
        self.assertTrue(X_test.index.equals(second[2].index))
        self.assertFalse(set(X_train.index) & set(X_validation.index))
        self.assertFalse(set(X_train.index) & set(X_test.index))
        self.assertFalse(set(X_validation.index) & set(X_test.index))
        for labels in (y_train, y_validation, y_test):
            self.assertEqual(set(labels.unique()), {0, 1})
            self.assertAlmostEqual(float(labels.mean()), 0.10, delta=0.02)

    def test_threshold_obeys_recall_constraint_and_metrics_schema(self):
        target = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        probability = np.array([0.05, 0.10, 0.20, 0.80, 0.30, 0.60, 0.70, 0.90])
        selected = select_threshold(target, probability, minimum_recall=0.75)
        self.assertGreaterEqual(selected["recall"], 0.75)
        metrics = evaluate_probabilities(target, probability, selected["threshold"])
        self.assertEqual(len(metrics["confusion_matrix"]), 2)
        self.assertIn("precision_fraud", metrics)
        self.assertIn("recall_fraud", metrics)
        self.assertIn("f1_fraud", metrics)
        self.assertIn("roc_auc", metrics)
        self.assertIn("pr_auc_average_precision", metrics)

    def test_all_four_estimators_fit_and_return_probabilities(self):
        data = self.sample_data(rows=500)
        X_train, X_validation, _, y_train, _, _ = (
            stratified_train_validation_test_split(data, random_state=42)
        )
        models = build_models(random_state=42, quick=True)
        self.assertEqual(
            set(models),
            {"logistic_regression", "random_forest", "hist_gradient_boosting", "lightgbm"},
        )
        for model in models.values():
            model.fit(X_train, y_train)
            probability = model.predict_proba(X_validation)[:, 1]
            self.assertEqual(probability.shape, (len(X_validation),))
            self.assertTrue(np.isfinite(probability).all())
            self.assertTrue(((0 <= probability) & (probability <= 1)).all())


if __name__ == "__main__":
    unittest.main()
