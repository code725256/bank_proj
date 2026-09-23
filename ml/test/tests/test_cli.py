"""Small regression checks: python -m unittest discover -s tests -v."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import FEATURES, load_data
from predict import main, risk_result


class CliTests(unittest.TestCase):
    def test_risk_boundaries(self):
        for probability, expected in [
            (0, (0, "LOW", "NORMAL")),
            (.30, (30, "LOW", "NORMAL")),
            (.31, (31, "MEDIUM", "REVIEW REQUIRED")),
            (.70, (70, "MEDIUM", "REVIEW REQUIRED")),
            (.71, (71, "HIGH", "SUSPICIOUS")),
            (1, (100, "HIGH", "SUSPICIOUS")),
        ]:
            self.assertEqual(risk_result(probability), expected)

    def test_csv_validation(self):
        valid = pd.DataFrame([{**dict.fromkeys(FEATURES, 0.0), "Class": 1}])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            with self.assertRaisesRegex(ValueError, "Dataset not found"):
                load_data(path)
            valid.to_csv(path, index=False)
            self.assertEqual(load_data(path)["Class"].tolist(), [1])
            for bad, message in [
                (valid.drop(columns="Class"), "Missing columns: Class"),
                (valid.drop(columns="V1"), "Missing columns: V1"),
                (valid.assign(Class=2), "Class must be"),
                (valid.assign(Amount=float("nan")), "missing or infinite"),
                (valid.assign(Amount="bad"), "numeric values"),
                (valid.iloc[:0], "CSV is empty"),
            ]:
                bad.to_csv(path, index=False)
                with self.assertRaisesRegex(ValueError, message):
                    load_data(path)
            path.write_text('Time,V1\n"unterminated', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Cannot read CSV"):
                load_data(path)

    def test_missing_model(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("predict.MODEL_PATH", Path(directory) / "absent.joblib"):
                with patch.object(sys, "argv", ["predict.py", "--random"]):
                    with self.assertRaisesRegex(ValueError, "Model not found"):
                        main()

    def test_invalid_row_selection(self):
        data = pd.DataFrame([{**dict.fromkeys(FEATURES, 0.0), "Class": 0}])
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.joblib"
            model_path.touch()
            with patch("predict.MODEL_PATH", model_path), patch("predict.load_data", return_value=data):
                for arguments in [["--index", "-1"], ["--index", "1"], ["--random", "--count", "2"]]:
                    with patch.object(sys, "argv", ["predict.py", *arguments]):
                        with self.assertRaises(ValueError):
                            main()


if __name__ == "__main__":
    unittest.main()
