"""Model loading, risk bands and local SHAP explanations."""

from __future__ import annotations

from pathlib import Path
from threading import Lock
import math

import joblib
import numpy as np
import pandas as pd

from .config import BEHAVIOR_MODEL_PATH
from .train_behavior_model import FEATURES, train_and_save


FEATURE_LABELS = {
    "amount": "Нетипично большая сумма операции",
    "hour": "Необычное время совершения платежа",
    "is_weekend": "Операция в выходной день",
    "is_new_recipient": "Новый получатель",
    "is_new_device": "Новое устройство",
    "amount_to_avg_ratio": "Отклонение суммы от обычного поведения клиента",
    "transactions_1h": "Высокая частота операций за последний час",
    "transactions_24h": "Высокая частота операций за сутки",
    "daily_amount_before": "Большой объём операций за текущие сутки",
    "amount_to_balance": "Перевод значительной доли баланса",
    "recipient_transactions_30d": "Нетипичная история переводов получателю",
    "distance_km": "Необычная геолокация операции",
    "failed_attempts_24h": "Недавние неуспешные попытки",
    "account_age_days": "Небольшой возраст счёта",
    "similar_amounts_24h": "Повторяющиеся похожие суммы за сутки (дробление)",
    "forwarded_share_1h": "Полученные деньги сразу уходят дальше (транзит)",
    "new_recipient_amount_24h": "Крупная сумма новым получателям за сутки",
    "recipient_senders_1h": "Получатель собирает деньги от многих людей",
}


def risk_result(probability: float):
    """Map model probability to the competition's exact 0–100 bands."""
    score = max(0, min(100, int(round(float(probability) * 100))))
    if score <= 30:
        return score, "LOW", "NORMAL"
    if score <= 70:
        return score, "MEDIUM", "REVIEW REQUIRED"
    return score, "HIGH", "SUSPICIOUS TRANSACTION"


class RiskEngine:
    """Thread-safe prediction facade around the versioned model artifact."""

    def __init__(self, model_path: Path = BEHAVIOR_MODEL_PATH, auto_train: bool = True):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            if not auto_train:
                raise FileNotFoundError(f"Fraud model not found: {self.model_path}")
            train_and_save(self.model_path)
        artifact = joblib.load(self.model_path)
        if artifact.get("features") != FEATURES:
            # An older model on disk: retrain for the current feature set.
            if not auto_train:
                raise ValueError("Behavior model feature schema is incompatible with the server")
            train_and_save(self.model_path)
            artifact = joblib.load(self.model_path)
        self.model = artifact["model"]
        self.features = artifact["features"]
        self.metrics = artifact.get("metrics", {})
        self.selected_model = artifact.get("selected_model", type(self.model).__name__)
        self.training = artifact.get("training", {})
        self.baseline = artifact.get("baseline", {})
        self.version = artifact.get("version", "unknown")
        self.importance = artifact.get("importance", [])
        self.recall_by_scheme = artifact.get("recall_by_scheme", {})
        self.false_alarm_rate = artifact.get("false_alarm_rate")
        self.rounding_flip_rate = artifact.get("rounding_flip_rate")
        self._lock = Lock()
        self._explainer = None
        self._shap_error = None
        self._init_explainer()

    def _init_explainer(self):
        try:
            import shap

            self._explainer = shap.TreeExplainer(self.model)
        except Exception as exc:  # dependency/model errors are exposed in metadata
            self._shap_error = str(exc)

    def prepare(self, values: dict):
        row = {}
        for name in self.features:
            value = values.get(name, self.baseline.get(name, 0.0))
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Feature '{name}' must be numeric") from exc
            if not math.isfinite(number):
                raise ValueError(f"Feature '{name}' must be finite")
            row[name] = number
        return pd.DataFrame([row], columns=self.features)

    def analyze(self, values: dict):
        return self.analyze_many([values])[0]

    def analyze_many(self, rows):
        if not rows:
            return []
        frame = pd.concat([self.prepare(values) for values in rows], ignore_index=True)
        with self._lock:
            probabilities = self.model.predict_proba(frame)[:, 1]
            contribution_matrix, base_value, method = self._explain_many(frame)
        results = []
        for index, probability in enumerate(probabilities):
            probability = float(probability)
            score, level, decision = risk_result(probability)
            contributions = dict(zip(self.features, contribution_matrix[index]))
            factors = self._format_factors(frame.iloc[index], contributions, level)
            results.append(
                {
                    "probability": round(probability, 6),
                    "percentage": round(probability * 100, 2),
                    "score": score,
                    "level": level,
                    "decision": decision,
                    "factors": factors,
                    "explanation": {
                        "method": method,
                        "base_value": None if base_value is None else round(float(base_value), 6),
                        "model_output": round(probability, 6),
                    },
                    "model": {
                        "name": self.selected_model,
                        "version": self.version,
                    },
                }
            )
        return results

    def _explain_many(self, frame):
        if self._explainer is not None:
            try:
                raw = self._explainer.shap_values(frame)
                values = np.asarray(raw)
                if isinstance(raw, list):
                    values = np.asarray(raw[1] if len(raw) > 1 else raw[0])
                if values.ndim == 3:
                    # New SHAP: (rows, features, classes).
                    values = values[:, :, 1]
                matrix = np.asarray(values).astype(float)
                if matrix.shape != (len(frame), len(self.features)):
                    raise ValueError(f"Unexpected SHAP shape: {matrix.shape}")
                expected = np.asarray(self._explainer.expected_value)
                base = float(expected.reshape(-1)[-1])
                return matrix, base, "SHAP TreeExplainer"
            except Exception as exc:
                self._shap_error = str(exc)

        # The server remains usable if SHAP is not installed, but labels this
        # approximation honestly instead of pretending it is SHAP.
        importances = getattr(self.model, "feature_importances_", np.ones(len(self.features)))
        contribution_rows = []
        for index, name in enumerate(self.features):
            baseline = float(self.baseline.get(name, 0.0))
            delta = frame[name].to_numpy(dtype=float) - baseline
            scale = max(abs(baseline), 1.0)
            contribution_rows.append(float(importances[index]) * np.tanh(delta / scale))
        return (
            np.column_stack(contribution_rows),
            None,
            "feature-importance fallback (install shap)",
        )

    def _format_factors(self, row, contributions, level):
        ordered = sorted(contributions.items(), key=lambda item: abs(item[1]), reverse=True)
        positive = [item for item in ordered if item[1] > 0]
        selected = positive[:4] if level in {"MEDIUM", "HIGH"} and positive else ordered[:4]
        factors = []
        for name, impact in selected:
            direction = "increases_risk" if impact > 0 else "decreases_risk"
            label = FEATURE_LABELS.get(name, name)
            if direction == "increases_risk":
                text = label
            else:
                text = f"Снижает риск: {label.lower()}"
            factors.append(
                {
                    "feature": name,
                    "label": label,
                    "value": round(float(row[name]), 4),
                    "impact": round(float(impact), 6),
                    "direction": direction,
                    "text": text,
                }
            )
        if level == "HIGH" and not any(x["direction"] == "increases_risk" for x in factors):
            factors.insert(
                0,
                {
                    "feature": "model_pattern",
                    "label": "Совокупность признаков похожа на мошенническую схему",
                    "value": None,
                    "impact": 0.0,
                    "direction": "increases_risk",
                    "text": "Совокупность признаков похожа на мошенническую схему",
                },
            )
        return factors

    def metadata(self):
        return {
            "selected_model": self.selected_model,
            "version": self.version,
            "comparison": self.metrics,
            "training": self.training,
            "recall_by_scheme": self.recall_by_scheme,
            "false_alarm_rate": self.false_alarm_rate,
            "rounding_flip_rate": self.rounding_flip_rate,
            "explanation_method": (
                "SHAP TreeExplainer"
                if self._explainer is not None and self._shap_error is None
                else "feature-importance fallback"
            ),
            "shap_error": self._shap_error,
        }
