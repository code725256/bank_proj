"""End-to-end evaluation of the working anti-fraud system.

``train_models.py`` compares algorithms on the public ULB benchmark. This script
answers the next question: how well does the *system* built around the models
detect fraud? Every check goes through the same code paths as the product
(admin API, risk bands, SHAP, rules) on a temporary database, so the working
bank database is never touched.

Sections of ``reports/system_evaluation.json``:

1. ``ulb_risk_bands`` — the best ULB model's test probabilities mapped to the
   competition's LOW / MEDIUM / HIGH bands, plus local SHAP for one detected and
   one missed fraud.
2. ``batch_1000`` — a fresh labelled set of 1 000 transfers (simulator seed
   differs from the training seed) uploaded through ``POST /admin-api/fraud/batch``.
3. ``lab_scenarios`` — the seven fraud scenarios of the admin test lab.
4. ``escalation`` — with auto-blocking off, how the model's own score reacts as
   a velocity or collector scheme grows beyond the rule thresholds.
"""

from __future__ import annotations

import argparse
import io
import sys
import tempfile
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

EXPERIMENT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_ROOT.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EXPERIMENT_ROOT))

from server import config  # noqa: E402
from server.admin_app import create_admin_app  # noqa: E402
from server.app import create_app  # noqa: E402
from server.fraud_engine import risk_result  # noqa: E402
from server.train_behavior_model import FEATURES as BEHAVIOR_FEATURES  # noqa: E402
from server.train_behavior_model import generate_training_data  # noqa: E402
from train_models import (  # noqa: E402
    DEFAULT_DATASET,
    FEATURES as ULB_FEATURES,
    load_and_validate_dataset,
    stratified_train_validation_test_split,
    write_json,
)

ADMIN = {"username": config.DEFAULT_ADMIN_USERNAME, "password": config.DEFAULT_ADMIN_PASSWORD}
BOOLEAN_FEATURES = ("is_new_recipient", "is_new_device", "is_weekend", "hour")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model", type=Path, default=EXPERIMENT_ROOT / "models" / "best_model.joblib")
    parser.add_argument("--output", type=Path, default=EXPERIMENT_ROOT / "reports" / "system_evaluation.json")
    parser.add_argument(
        "--batch-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "batch_1000_synthetic_labelled.csv",
        help="Where the generated 1 000-row labelled CSV is saved (also a demo file for the admin panel).",
    )
    parser.add_argument("--batch-seed", type=int, default=2026)
    parser.add_argument("--skip-ulb", action="store_true", help="Skip the section that needs creditcard.csv.")
    return parser.parse_args()


# ------------------------------------------------------------------ helpers
def precision_recall(flags: list[int], total_fraud: int) -> dict[str, Any]:
    tp = int(sum(flags))
    return {
        "flagged": len(flags),
        "true_positive": tp,
        "false_positive": len(flags) - tp,
        "precision": round(tp / len(flags), 4) if flags else None,
        "recall": round(tp / total_fraud, 4) if total_fraud else None,
    }


class Bank:
    """Client and admin apps sharing one temporary database."""

    def __init__(self, directory: Path):
        settings = {
            "TESTING": True,
            "DATABASE_PATH": str(directory / "evaluation.db"),
            "BEHAVIOR_MODEL_PATH": str(config.BEHAVIOR_MODEL_PATH),
            "AUTO_TRAIN_MODEL": False,
        }
        self.client_api = create_app(settings).test_client()
        self.admin_api = create_admin_app(settings).test_client()
        token = self.admin_api.post("/admin-api/auth/login", json=ADMIN).get_json()["token"]
        self.headers = {"Authorization": f"Bearer {token}"}
        self._clients = 0

    def admin(self, method: str, path: str, **kwargs):
        response = getattr(self.admin_api, method)(f"/admin-api{path}", headers=self.headers, **kwargs)
        if response.status_code >= 400:
            raise RuntimeError(f"{method.upper()} {path} -> {response.status_code}: {response.get_json()}")
        return response.get_json()

    def new_client(self) -> str:
        self._clients += 1
        number = self._clients
        response = self.client_api.post(
            "/api/auth/register",
            json={
                "owner_name": f"Evaluation {number}",
                "username": f"evaluation{number}",
                "phone": f"+7709{number:07d}",
                "password": "Evaluation123!",
            },
        )
        if response.status_code >= 400:
            raise RuntimeError(f"register -> {response.status_code}: {response.get_json()}")
        users = self.admin("get", "/users?period=all")["users"]
        return max(users, key=lambda user: user["created_at"])["public_account_id"]

    def transfer(self, sender: str, recipient: str, amount: float) -> dict[str, Any]:
        return self.admin(
            "post", "/lab/transfer", json={"from_account": sender, "to_account": recipient, "amount": amount}
        )["step"]


# ------------------------------------------------------------- 1. ULB bands
def ulb_risk_bands(dataset: Path, model_path: Path) -> dict[str, Any]:
    import shap

    bundle = joblib.load(model_path)
    data = load_and_validate_dataset(dataset).drop_duplicates(keep="first").reset_index(drop=True)
    _, _, X_test, _, _, y_test = stratified_train_validation_test_split(data, int(bundle["random_state"]))
    model, threshold = bundle["model"], float(bundle["threshold"])
    probability = model.predict_proba(X_test)[:, 1]
    truth = y_test.to_numpy()
    levels = np.array([risk_result(p)[1] for p in probability])

    bands = {}
    for level in ("LOW", "MEDIUM", "HIGH"):
        mask = levels == level
        fraud = int(truth[mask].sum())
        bands[level] = {
            "rows": int(mask.sum()),
            "fraud": fraud,
            "precision": round(fraud / int(mask.sum()), 4) if mask.any() else None,
        }
    total_fraud = int(truth.sum())
    flagged = {
        "high": precision_recall(list(truth[levels == "HIGH"]), total_fraud),
        "medium_or_high": precision_recall(list(truth[levels != "LOW"]), total_fraud),
        "model_threshold": precision_recall(list(truth[probability >= threshold]), total_fraud),
    }

    classifier = model.named_steps["classifier"]
    explainer = shap.TreeExplainer(classifier) if "scaler" not in model.named_steps else None

    def explain(position: int) -> dict[str, Any]:
        row = X_test.iloc[[position]]
        score, level, decision = risk_result(probability[position])
        example = {
            "probability": round(float(probability[position]), 4),
            "score": score,
            "level": level,
            "decision": decision,
            "amount": float(row["Amount"].iloc[0]),
        }
        if explainer is not None:
            values = np.asarray(explainer.shap_values(row.to_numpy(dtype=float)))
            values = values[0, :, 1] if values.ndim == 3 else values[0]
            order = np.argsort(-np.abs(values))[:5]
            example["top_shap"] = [
                {
                    "feature": ULB_FEATURES[index],
                    "value": round(float(row.iloc[0, index]), 3),
                    "shap": round(float(values[index]), 4),
                }
                for index in order
            ]
        return example

    fraud_rows = np.flatnonzero(truth == 1)
    detected = fraud_rows[probability[fraud_rows] >= threshold]
    missed = fraud_rows[probability[fraud_rows] < threshold]
    return {
        "model_name": bundle["model_name"],
        "threshold": threshold,
        "test_rows": int(len(truth)),
        "test_fraud": total_fraud,
        "bands": bands,
        "flagged": flagged,
        # A typical detection (median probability) and the closest miss.
        "detected_example": explain(int(detected[np.argsort(probability[detected])[len(detected) // 2]])),
        "missed_example": explain(int(missed[np.argmax(probability[missed])])) if len(missed) else None,
    }


# ------------------------------------------------------------ 2. CSV batch
def build_batch_csv(path: Path, seed: int, rows: int = 1_000, fraud: int = 50) -> pd.DataFrame:
    X, y, schemes = generate_training_data(rows=20_000, random_state=seed)
    # A separate stream: reusing the generator's seed would correlate the
    # sample with the generated values and bias it towards odd rows.
    rng = np.random.default_rng([seed, 1])
    fraud_rows = np.flatnonzero(y.to_numpy() == 1)
    legit_rows = np.flatnonzero(y.to_numpy() == 0)
    picked = np.concatenate(
        [rng.choice(fraud_rows, fraud, replace=False), rng.choice(legit_rows, rows - fraud, replace=False)]
    )
    rng.shuffle(picked)

    monday = datetime(2026, 10, 19)
    records = []
    for number, index in enumerate(picked):
        features = X.iloc[index]
        day = monday + timedelta(days=5 if features["is_weekend"] else 0)
        moment = day.replace(hour=int(features["hour"]), minute=int(rng.integers(0, 60)))
        record = {
            "transaction_id": f"tx-{number:04d}",
            "timestamp": moment.strftime("%Y-%m-%dT%H:%M:00+05:00"),
            "transaction_type": "TRANSFER",
            "recipient_phone": "+77001234567",
        }
        record.update({name: round(float(features[name]), 4) for name in BEHAVIOR_FEATURES})
        record.update({name: int(features[name]) for name in BOOLEAN_FEATURES})
        # Ground truth for evaluation only: the scoring ignores these columns.
        record["is_fraud"] = int(y.iloc[index])
        record["scheme"] = schemes.iloc[index]
        records.append(record)
    frame = pd.DataFrame(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


def batch_evaluation(bank: Bank, frame: pd.DataFrame, csv_path: Path) -> dict[str, Any]:
    result = bank.admin(
        "post",
        "/fraud/batch",
        data={"file": (io.BytesIO(csv_path.read_bytes()), csv_path.name)},
        content_type="multipart/form-data",
    )
    truth = dict(zip(frame["transaction_id"], frame["is_fraud"]))
    ranked = result["transactions"]
    flags = [int(truth[item["transaction_id"]]) for item in ranked]
    total_fraud = int(frame["is_fraud"].sum())

    def level_flags(levels: set[str]) -> list[int]:
        return [int(truth[item["transaction_id"]]) for item in ranked if item["risk_level"] in levels]

    by_scheme = {}
    scheme_of = dict(zip(frame["transaction_id"], frame["scheme"]))
    for item in ranked:
        scheme = scheme_of[item["transaction_id"]]
        entry = by_scheme.setdefault(scheme, {"rows": 0, "flagged": 0})
        entry["rows"] += 1
        entry["flagged"] += int(item["risk_level"] != "LOW")
    return {
        "csv": csv_path.relative_to(PROJECT_ROOT).as_posix() if csv_path.is_relative_to(PROJECT_ROOT) else str(csv_path),
        "summary": result["summary"],
        "errors": result["errors"][:10],
        "fraud_in_file": total_fraud,
        "high": precision_recall(level_flags({"HIGH"}), total_fraud),
        "medium_or_high": precision_recall(level_flags({"MEDIUM", "HIGH"}), total_fraud),
        "precision_at_top": {str(k): round(sum(flags[:k]) / k, 4) for k in (10, 20, 50, 100)},
        "flagged_by_scheme": by_scheme,
        "top10": [
            {
                "transaction_id": item["transaction_id"],
                "risk_score": item["risk_score"],
                "risk_level": item["risk_level"],
                "is_fraud": int(truth[item["transaction_id"]]),
                "scheme": scheme_of[item["transaction_id"]],
                "factors": [
                    factor["label"]
                    for factor in item["fraud"]["factors"]
                    if factor["direction"] == "increases_risk"
                ][:3],
            }
            for item in ranked[:10]
        ],
    }


# -------------------------------------------------------- 3. lab scenarios
def lab_scenarios(bank: Bank) -> dict[str, Any]:
    report = {}
    for scenario in bank.admin("get", "/lab/scenarios")["scenarios"]:
        run = bank.admin("post", f"/lab/scenarios/{scenario['id']}")["run"]
        report[scenario["id"]] = {
            "title": run["title"],
            "expected": run["expected"],
            "steps": [
                {
                    "note": step["note"],
                    "amount": step["amount"],
                    "status": step["status"],
                    "risk_score": step.get("risk_score"),
                    "risk_level": step.get("risk_level"),
                    "rules": step.get("rules", []),
                    "account_blocked": step.get("account_blocked", False),
                }
                for step in run["steps"]
            ],
        }
        # Move past every rule window so scenarios do not influence each other.
        bank.admin("post", "/lab/clock", json={"action": "advance", "hours": 48})
    return report


# ------------------------------------------------------------ 4. escalation
def escalation(bank: Bank) -> dict[str, Any]:
    saved = config.AUTO_BLOCK_ENABLED
    config.AUTO_BLOCK_ENABLED = False  # observe the model, not the freezing rules
    try:
        sender, recipient = bank.new_client(), bank.new_client()
        velocity = [bank.transfer(sender, recipient, 1_000)["risk_score"] for _ in range(12)]
        bank.admin("post", "/lab/clock", json={"action": "advance", "hours": 48})
        collector = bank.new_client()
        fan_in = [bank.transfer(bank.new_client(), collector, 3_000)["risk_score"] for _ in range(10)]
    finally:
        config.AUTO_BLOCK_ENABLED = saved
    return {
        "note": "Auto-blocking disabled; scores are the model's own reaction as the scheme grows.",
        "velocity_scores_1000_each": velocity,
        "fan_in_scores_3000_from_new_senders": fan_in,
        "rule_thresholds": {
            "velocity_block_at_transfer": config.AUTO_BLOCK_VELOCITY_COUNT,
            "fan_in_review_from_sender": 4,
        },
    }


def main() -> None:
    args = parse_args()
    warnings.filterwarnings("ignore")
    report: dict[str, Any] = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "behavior_model": str(config.BEHAVIOR_MODEL_PATH.relative_to(PROJECT_ROOT).as_posix()),
    }
    if not args.skip_ulb:
        print("1/4 ULB risk bands and local SHAP...", flush=True)
        report["ulb_risk_bands"] = ulb_risk_bands(args.dataset, args.model)

    with tempfile.TemporaryDirectory() as directory:
        bank = Bank(Path(directory))
        print("2/4 CSV batch of 1 000 labelled transfers...", flush=True)
        frame = build_batch_csv(args.batch_csv, args.batch_seed)
        report["batch_1000"] = batch_evaluation(bank, frame, args.batch_csv)
        print("3/4 Lab scenarios...", flush=True)
        report["lab_scenarios"] = lab_scenarios(bank)
        print("4/4 Escalation with auto-block off...", flush=True)
        report["escalation"] = escalation(bank)

    write_json(args.output, report)
    batch = report["batch_1000"]
    print(f"Batch: {batch['summary']}; top-20 precision {batch['precision_at_top']['20']}")
    if "ulb_risk_bands" in report:
        print(f"ULB HIGH band: {report['ulb_risk_bands']['flagged']['high']}")
    print(f"Escalation velocity: {report['escalation']['velocity_scores_1000_each']}")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
