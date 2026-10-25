import unittest

import joblib
import numpy as np

from server.config import BEHAVIOR_MODEL_PATH
from server.train_behavior_model import FEATURES, REVIEW_THRESHOLD, generate_training_data


class BehaviorModelTests(unittest.TestCase):
    """Guards against the model learning simulator artefacts instead of behaviour."""

    @classmethod
    def setUpClass(cls):
        cls.artifact = joblib.load(BEHAVIOR_MODEL_PATH)
        cls.model = cls.artifact["model"]
        # A seed the model was never trained on.
        cls.X, cls.y, cls.schemes = generate_training_data(rows=10_000, random_state=7)

    def test_no_feature_value_is_a_label_shortcut(self):
        # v2 put 6 % of honest rows at exactly amount/balance = 1/1.05.
        for name in FEATURES:
            column = self.X[name]
            if column.nunique() <= 30:
                continue  # genuinely discrete counters and flags
            shares = column[column != 0].value_counts(normalize=True)
            if shares.empty or shares.iloc[0] < 0.01:
                continue
            fraud_share = self.y[column == shares.index[0]].mean()
            self.assertLess(
                abs(fraud_share - self.y.mean()), 0.03,
                f"{name}={shares.index[0]} holds {shares.iloc[0]:.1%} of rows with fraud share {fraud_share:.1%}",
            )

    def test_shipped_model_was_rounding_stable_on_its_own_test_split(self):
        # Measured at training time on the data the model actually learned from,
        # where an artefact would show up (v2: 1.4 % of decisions flipped).
        self.assertTrue(
            "rounding_flip_rate" in self.artifact,
            "model artifact predates the robustness check; retrain: python -m server.train_behavior_model",
        )
        self.assertLess(self.artifact["rounding_flip_rate"], 0.002)

    def test_decisions_survive_csv_rounding(self):
        exact = self.model.predict_proba(self.X)[:, 1] >= REVIEW_THRESHOLD
        rounded = self.model.predict_proba(self.X.round(4))[:, 1] >= REVIEW_THRESHOLD
        self.assertLess(float(np.mean(exact != rounded)), 0.002)

    def test_unseen_honest_clients_rarely_alarm(self):
        probability = self.model.predict_proba(self.X)[:, 1]
        honest = (self.schemes == "legitimate").to_numpy()
        self.assertLess(float(np.mean(probability[honest] >= REVIEW_THRESHOLD)), 0.01)


if __name__ == "__main__":
    unittest.main()
