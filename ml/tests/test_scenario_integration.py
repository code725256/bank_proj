"""Scenario data and sequence behavior checks; run with unittest discover."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scenario_loader import FEATURES, load_scenario, model_input
from test_scenarios import analyze_behavior, score_scenario


class ScenarioTests(unittest.TestCase):
    def test_schemas_and_ground_truth(self):
        for number in (1, 2, 3):
            data = load_scenario(number)
            self.assertEqual(len(data), 100)
            self.assertEqual(data.transaction_id.nunique(), 100)
            self.assertEqual(list(model_input(data).columns), FEATURES)
            self.assertFalse(data.isna().any().any())
        normal, outliers, coordinated = (load_scenario(n) for n in (1, 2, 3))
        self.assertTrue(normal.ground_truth.eq("LEGAL").all())
        self.assertTrue(outliers.ground_truth.isin(["LEGAL", "LEGAL_OUTLIER"]).all())
        self.assertIn(int(outliers.is_legal_outlier.sum()), (1, 2))
        self.assertEqual(int(coordinated.is_coordinated_pattern.sum()), 12)

    def test_coordinated_sequence_detected_without_labels(self):
        data = load_scenario(3)
        behavior = analyze_behavior(data)
        self.assertGreaterEqual(int(behavior.transactions_last_5min.max()), 10)
        self.assertGreaterEqual(float(behavior.amount_last_5min.max()), 4000)
        self.assertTrue(score_scenario(data).iloc[-12:].risk_level.eq("HIGH").sum() >= 8)
        self.assertFalse(score_scenario(load_scenario(1)).risk_level.eq("HIGH").any())


if __name__ == "__main__":
    unittest.main()
