from io import BytesIO
from pathlib import Path
import tempfile
import unittest
import uuid

from server.admin_app import create_admin_app
from server.app import create_app
from server.config import BEHAVIOR_MODEL_PATH


HIGH_RISK_OPERATION = {
    "amount": 850_000,
    "timestamp": "2026-09-29T02:43:00+05:00",
    "transaction_type": "TRANSFER",
    "is_new_recipient": True,
    "is_new_device": True,
    "distance_km": 1_800,
    "failed_attempts_24h": 3,
    "transactions_1h": 7,
    "transactions_24h": 12,
    "amount_to_avg_ratio": 18,
}
AIDANA = "+77001234567"


class AntifraudCenterTests(unittest.TestCase):
    """The analyzer, CSV scoring, review queue and scheme report are admin-only."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        database = str(Path(self.temporary.name) / "antifraud.db")
        model = {"BEHAVIOR_MODEL_PATH": str(BEHAVIOR_MODEL_PATH), "AUTO_TRAIN_MODEL": False}
        self.bank = create_app({"TESTING": True, "DATABASE_PATH": database, **model}).test_client()
        self.admin = create_admin_app(
            {"TESTING": True, "DATABASE_PATH": database, **model}
        ).test_client()
        login = self.admin.post(
            "/admin-api/auth/login", json={"username": "admin", "password": "Admin123!"}
        )
        self.headers = {"Authorization": "Bearer " + login.json["token"]}
        self.demo = self._login("demo", "Demo123!")

    def tearDown(self):
        self.temporary.cleanup()

    def _login(self, username, password):
        token = self.bank.post(
            "/api/auth/login", json={"username": username, "password": password}
        ).json["token"]
        return {"Authorization": "Bearer " + token}

    def _register(self, username, phone):
        response = self.bank.post(
            "/api/auth/register",
            json={"owner_name": "Клиент", "username": username, "password": "Password1", "phone": phone},
        )
        self.assertEqual(response.status_code, 201, response.json)
        return {"Authorization": "Bearer " + response.json["token"]}

    def _send(self, auth, amount, phone=AIDANA, device="demo-browser"):
        return self.bank.post(
            "/api/transfers",
            json={"amount": amount, "recipient_phone": phone, "device_id": device},
            headers={**auth, "Idempotency-Key": str(uuid.uuid4())},
        )

    def _get(self, path):
        response = self.admin.get(f"/admin-api{path}", headers=self.headers)
        self.assertEqual(response.status_code, 200, response.json)
        return response.json

    def _balance(self, auth):
        return self.bank.get("/api/account", headers=auth).json["account"]["balance"]

    def _supply_ok(self):
        supply = self._get("/money-supply")["money_supply"]
        return supply["invariant_ok"] and supply["ledger_ok"]

    # ------------------------------------------------------------ tools
    def test_tools_require_admin_token(self):
        for method, path in [
            ("post", "/admin-api/fraud/analyze"),
            ("post", "/admin-api/fraud/batch"),
            ("get", "/admin-api/model/metrics"),
            ("get", "/admin-api/fraud/review-queue"),
            ("get", "/admin-api/fraud/schemes"),
        ]:
            self.assertEqual(getattr(self.admin, method)(path).status_code, 401, path)
            forged = getattr(self.admin, method)(path, headers=self.demo)
            self.assertEqual(forged.status_code, 401, path)

    def test_high_risk_analysis_has_shap_factors(self):
        response = self.admin.post(
            "/admin-api/fraud/analyze", json=HIGH_RISK_OPERATION, headers=self.headers
        )
        self.assertEqual(response.status_code, 200, response.json)
        fraud = response.json["fraud"]
        self.assertEqual(fraud["level"], "HIGH")
        self.assertGreaterEqual(fraud["score"], 71)
        self.assertEqual(fraud["explanation"]["method"], "SHAP TreeExplainer")
        self.assertTrue(any(f["direction"] == "increases_risk" for f in fraud["factors"]))

    def test_analysis_can_use_a_real_account_history(self):
        users = self._get("/users")["users"]
        public_id = next(u["public_account_id"] for u in users if u["balance"] >= 100_000)
        response = self.admin.post(
            "/admin-api/fraud/analyze",
            json={"amount": 1_000, "recipient_phone": AIDANA, "public_account_id": public_id},
            headers=self.headers,
        )
        self.assertEqual(response.status_code, 200, response.json)
        self.assertEqual(response.json["features"]["is_new_recipient"], 0)
        missing = self.admin.post(
            "/admin-api/fraud/analyze",
            json={"amount": 1_000, "public_account_id": "RBTW_NOPE"},
            headers=self.headers,
        )
        self.assertEqual(missing.status_code, 404)

    def test_csv_batch_is_sorted_by_risk(self):
        csv_body = (
            "transaction_id,amount,timestamp,transaction_type,recipient_phone,"
            "is_new_recipient,is_new_device,distance_km,failed_attempts_24h,"
            "transactions_1h,transactions_24h,amount_to_avg_ratio\n"
            "normal,500,2026-09-29T14:30:00+05:00,TRANSFER,+77001234567,0,0,1,0,0,1,0.5\n"
            "danger,850000,2026-09-29T02:43:00+05:00,TRANSFER,+77007777777,1,1,1800,3,7,12,18\n"
            "broken,abc,,TRANSFER,,0,0,0,0,0,0,1\n"
        ).encode("utf-8")
        response = self.admin.post(
            "/admin-api/fraud/batch",
            data={"file": (BytesIO(csv_body), "transactions.csv")},
            content_type="multipart/form-data",
            headers=self.headers,
        )
        self.assertEqual(response.status_code, 200, response.json)
        self.assertEqual(response.json["summary"]["analyzed"], 2)
        self.assertEqual(response.json["summary"]["invalid"], 1)
        self.assertEqual(response.json["transactions"][0]["transaction_id"], "danger")
        self.assertEqual(response.json["transactions"][0]["risk_level"], "HIGH")

    def test_csv_batch_accepts_float_flags_from_pandas(self):
        csv_body = (
            "transaction_id,amount,timestamp,is_new_recipient,is_new_device\n"
            "flags,1500,2026-09-29T14:30:00+05:00,1.0,0.0\n"
        ).encode("utf-8")
        response = self.admin.post(
            "/admin-api/fraud/batch",
            data={"file": (BytesIO(csv_body), "transactions.csv")},
            content_type="multipart/form-data",
            headers=self.headers,
        )
        self.assertEqual(response.status_code, 200, response.json)
        self.assertEqual(response.json["summary"]["invalid"], 0)
        self.assertEqual(response.json["summary"]["analyzed"], 1)

    def test_model_metrics(self):
        metrics = self._get("/model/metrics")
        self.assertEqual(
            metrics["experiment"]["best_model_selection"]["best_model"], "lightgbm"
        )
        self.assertEqual(metrics["behavior_model"]["explanation_method"], "SHAP TreeExplainer")
        self.assertTrue(metrics["behavior_importance"])

    # ---------------------------------------------------- money splitting
    def test_structuring_is_held_for_review_and_admin_approves(self):
        for amount in (20_000, 20_000):
            self.assertEqual(self._send(self.demo, amount).status_code, 201)
        third = self._send(self.demo, 15_000)
        self.assertEqual(third.status_code, 202, third.json)
        self.assertEqual(third.json["transaction"]["status"], "REVIEW")
        self.assertFalse(third.json["outcome"]["account_blocked"])
        self.assertEqual(self._balance(self.demo), 85_000)  # the held part did not move

        queue = self._get("/fraud/review-queue")
        self.assertEqual(queue["count"], 1)
        held = queue["items"][0]
        self.assertIn("STRUCTURING", held["rules"])
        self.assertEqual(self._get("/money-supply")["money_supply"]["held_in_review"], 15_000)

        approved = self.admin.post(
            f"/admin-api/fraud/review/{held['id']}",
            json={"decision": "APPROVE", "note": "Клиент подтвердил"},
            headers=self.headers,
        )
        self.assertEqual(approved.status_code, 200, approved.json)
        self.assertEqual(approved.json["transaction"]["status"], "COMPLETED")
        self.assertEqual(approved.json["transaction"]["reviewed_by"], "admin")
        self.assertEqual(self._balance(self.demo), 70_000)
        self.assertEqual(self._balance(self._login("aidana", "Aidana123!")), 105_000)
        self.assertEqual(self._get("/fraud/review-queue")["count"], 0)
        self.assertTrue(self._supply_ok())

        again = self.admin.post(
            f"/admin-api/fraud/review/{held['id']}",
            json={"decision": "REJECT"},
            headers=self.headers,
        )
        self.assertEqual(again.status_code, 404)

        report = self._get("/fraud/schemes")["accounts"]
        codes = {flag["code"] for account in report for flag in account["flags"]}
        self.assertIn("STRUCTURING", codes)

    def test_rejected_review_moves_no_money(self):
        for amount in (20_000, 20_000):
            self._send(self.demo, amount)
        held = self._send(self.demo, 15_000).json["transaction"]
        rejected = self.admin.post(
            f"/admin-api/fraud/review/{held['id']}",
            json={"decision": "REJECT", "note": "Клиент не подтвердил"},
            headers=self.headers,
        )
        self.assertEqual(rejected.status_code, 200, rejected.json)
        self.assertEqual(rejected.json["transaction"]["status"], "REJECTED")
        self.assertEqual(self._balance(self.demo), 85_000)
        history = self.bank.get("/api/transactions?limit=1", headers=self.demo).json
        self.assertEqual(history["transactions"][0]["status"], "REJECTED")
        self.assertTrue(self._supply_ok())

    def test_collector_account_is_detected(self):
        for index in range(4):
            sender = self._register(f"sender.{index}", f"+7701000002{index}")
            response = self._send(sender, 3_000)
        self.assertEqual(response.json["transaction"]["status"], "REVIEW")
        self.assertFalse(response.json["outcome"]["account_blocked"])  # the sender is not frozen
        self.assertIn("FAN_IN", self._get("/fraud/review-queue")["items"][0]["rules"])
        report = self._get("/fraud/schemes")["accounts"]
        self.assertIn("FAN_IN", [flag["code"] for flag in report[0]["flags"]])

    def test_transit_account_and_chain_are_detected(self):
        self._register("courier.one", "+77010000031")
        self.assertEqual(self._send(self.demo, 25_000).status_code, 201)
        onward = self._send(self._login("aidana", "Aidana123!"), 22_000, "+77010000031")
        self.assertEqual(onward.json["transaction"]["status"], "REVIEW")
        self.assertIn("PASS_THROUGH", self._get("/fraud/review-queue")["items"][0]["rules"])

        schemes = self._get("/fraud/schemes")
        codes = {flag["code"] for flag in schemes["accounts"][0]["flags"]}
        self.assertEqual(codes, {"PASS_THROUGH", "CHAIN"})
        self.assertEqual(len(schemes["chains"][0]["path"]), 3)


    # ------------------------------------------------- new recipients
    def test_large_first_transfer_to_new_recipient_is_held(self):
        self._register("new.friend", "+77010000041")
        held = self._send(self.demo, 35_000, "+77010000041")
        self.assertEqual(held.json["transaction"]["status"], "REVIEW")
        self.assertEqual(self._balance(self.demo), 125_000)
        self.assertIn("NEW_RECIPIENT", self._get("/fraud/review-queue")["items"][0]["rules"])
        # The same amount to a known recipient goes through.
        self.assertEqual(self._send(self.demo, 35_000).json["transaction"]["status"], "COMPLETED")

    def test_daily_total_to_new_recipients_is_held(self):
        phones = ["+77010000051", "+77010000052"]
        for index, phone in enumerate(phones):
            self._register(f"new.person{index}", phone)
        client = self._register("fresh.client", "+77010000053")  # 50 000 ₸, no history
        first = self._send(client, 24_000, phones[0])
        self.assertEqual(first.json["transaction"]["status"], "COMPLETED", first.json)
        second = self._send(client, 26_000, phones[1])  # each < 30 000, together 50 000
        self.assertEqual(second.json["transaction"]["status"], "REVIEW")
        self.assertIn("NEW_RECIPIENT", self._get("/fraud/review-queue")["items"][0]["rules"])

    # --------------------------------------------- report extras
    def test_shared_device_and_new_account_are_flagged(self):
        first = self._register("ring.one", "+77010000061")
        second = self._register("ring.two", "+77010000062")
        self._send(first, 1_000, device="phone-xyz")
        self._send(second, 1_000, device="phone-xyz")
        report = self._get("/fraud/schemes")["accounts"]
        flagged = [a for a in report if any(f["code"] == "SHARED_DEVICE" for f in a["flags"])]
        self.assertEqual(len(flagged), 2)
        self.assertTrue(all(any(f["code"] == "NEW_ACCOUNT" for f in a["flags"]) for a in flagged))

    def test_review_decisions_export_as_labels(self):
        for amount in (20_000, 20_000):
            self._send(self.demo, amount)
        held = self._send(self.demo, 15_000).json["transaction"]
        self.admin.post(
            f"/admin-api/fraud/review/{held['id']}",
            json={"decision": "REJECT"},
            headers=self.headers,
        )
        self.assertEqual(self.admin.get("/admin-api/fraud/labels.csv").status_code, 401)
        response = self.admin.get("/admin-api/fraud/labels.csv", headers=self.headers)
        self.assertEqual(response.status_code, 200)
        lines = response.get_data(as_text=True).lstrip("﻿").strip().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].endswith("is_fraud"))
        self.assertTrue(lines[1].endswith(",1"))
        self.assertIn("STRUCTURING", lines[1])


if __name__ == "__main__":
    unittest.main()
