from contextlib import closing
from pathlib import Path
import tempfile
import unittest
import uuid

from server.app import create_app
from server.config import BEHAVIOR_MODEL_PATH
from server.fraud_engine import risk_result


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        database = Path(self.temporary.name) / "test.db"
        self.app = create_app(
            {
                "TESTING": True,
                "DATABASE_PATH": str(database),
                "BEHAVIOR_MODEL_PATH": str(BEHAVIOR_MODEL_PATH),
                "AUTO_TRAIN_MODEL": False,
            }
        )
        self.client = self.app.test_client()
        self.auth = self._login("demo", "Demo123!")

    def tearDown(self):
        self.temporary.cleanup()

    def _key(self):
        return str(uuid.uuid4())

    def _login(self, username, password):
        response = self.client.post(
            "/api/auth/login", json={"username": username, "password": password}
        )
        self.assertEqual(response.status_code, 200, response.json)
        return {"Authorization": "Bearer " + response.json["token"]}

    def _transfer(self, amount, phone="+77001234567", headers=None, key=None):
        return self.client.post(
            "/api/transfers",
            json={
                "amount": amount,
                "recipient_phone": phone,
                "transaction_type": "TRANSFER",
                "device_id": "demo-browser",
            },
            headers={**(headers or self.auth), "Idempotency-Key": key or self._key()},
        )

    def test_health_account_and_metrics(self):
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json["status"], "ok")
        self.assertTrue(health.json["multi_user"])
        self.assertGreaterEqual(health.json["api_version"], 2)

        account = self.client.get("/api/account", headers=self.auth).json["account"]
        self.assertEqual(account["balance"], 125_000)
        self.assertEqual(account["daily_limit"], 100_000)

    def test_antifraud_tools_are_not_on_client_api(self):
        # Analyzer, CSV scoring and model metrics live only in the admin API.
        for method, path in [
            ("post", "/api/fraud/analyze"),
            ("post", "/api/fraud/batch"),
            ("get", "/api/fraud/sample.csv"),
            ("get", "/api/model/metrics"),
        ]:
            response = getattr(self.client, method)(path, headers=self.auth)
            self.assertEqual(response.status_code, 404, path)

    def test_client_never_sees_model_score_or_reasons(self):
        response = self._transfer(100)
        self.assertEqual(response.status_code, 201, response.json)
        self.assertNotIn("fraud", response.json)
        self.assertEqual(response.json["outcome"]["status"], "COMPLETED")
        hidden = {"fraud_probability", "risk_score", "risk_level", "decision", "factors"}
        self.assertFalse(hidden & set(response.json["transaction"]))
        history = self.client.get("/api/transactions", headers=self.auth).json["transactions"]
        self.assertFalse(any(hidden & set(row) for row in history))

    def test_account_requires_valid_token(self):
        self.assertEqual(self.client.get("/api/account").status_code, 401)
        forged = self.client.get(
            "/api/account", headers={"Authorization": "Bearer forged.token.value"}
        )
        self.assertEqual(forged.status_code, 401)
        self.assertEqual(forged.json["error"]["code"], "INVALID_TOKEN")
        wrong = self.client.post(
            "/api/auth/login", json={"username": "demo", "password": "wrong-password"}
        )
        self.assertEqual(wrong.status_code, 401)

    def test_registration_is_funded_from_treasury(self):
        response = self.client.post(
            "/api/auth/register",
            json={
                "owner_name": "Новый Клиент",
                "username": "new.client",
                "password": "Password1",
                "phone": "+7 (705) 111-22-33",
            },
        )
        self.assertEqual(response.status_code, 201, response.json)
        self.assertEqual(response.json["account"]["balance"], 50_000)
        self.assertEqual(response.json["account"]["phone"], "+77051112233")
        self.assertTrue(response.json["token"])

        duplicate = self.client.post(
            "/api/auth/register",
            json={
                "owner_name": "Другой",
                "username": "NEW.client",
                "password": "Password1",
                "phone": "+77059998877",
            },
        )
        self.assertEqual(duplicate.status_code, 409)
        self.assertEqual(duplicate.json["error"]["code"], "USERNAME_TAKEN")

    def test_client_cannot_change_own_limit(self):
        response = self.client.put(
            "/api/account/limits", json={"daily_limit": 5_000_000}, headers=self.auth
        )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.json["error"]["code"], "LIMIT_MANAGED_BY_ADMIN")

    def test_competition_risk_boundaries(self):
        for probability, expected in [
            (0, (0, "LOW", "NORMAL")),
            (0.30, (30, "LOW", "NORMAL")),
            (0.31, (31, "MEDIUM", "REVIEW REQUIRED")),
            (0.70, (70, "MEDIUM", "REVIEW REQUIRED")),
            (0.71, (71, "HIGH", "SUSPICIOUS TRANSACTION")),
            (1, (100, "HIGH", "SUSPICIOUS TRANSACTION")),
        ]:
            self.assertEqual(risk_result(probability), expected)

    def test_completed_transfer_moves_money_between_clients(self):
        key = self._key()
        first = self._transfer(100, key=key)
        self.assertEqual(first.status_code, 201, first.json)
        self.assertEqual(first.json["transaction"]["status"], "COMPLETED")
        self.assertEqual(first.json["account"]["balance"], 124_900)

        replay = self._transfer(100, key=key)
        self.assertEqual(replay.status_code, 200)
        self.assertTrue(replay.json["idempotent_replay"])
        self.assertEqual(replay.json["account"]["balance"], 124_900)
        self.assertEqual(replay.json["transaction"]["id"], first.json["transaction"]["id"])

        recipient = self._login("aidana", "Aidana123!")
        account = self.client.get("/api/account", headers=recipient).json["account"]
        self.assertEqual(account["balance"], 50_100)
        latest = self.client.get("/api/transactions?limit=1", headers=recipient).json
        self.assertEqual(latest["transactions"][0]["direction"], "INCOMING")
        self.assertEqual(latest["transactions"][0]["amount"], 100)

    def test_transfer_requires_rbt_recipient(self):
        unknown = self._transfer(100, phone="+77009999999")
        self.assertEqual(unknown.status_code, 404)
        self.assertEqual(unknown.json["error"]["code"], "RECIPIENT_NOT_FOUND")
        self_transfer = self._transfer(100, phone="+77001112233")
        self.assertEqual(self_transfer.status_code, 422)
        self.assertEqual(self_transfer.json["error"]["code"], "SELF_TRANSFER")
        balance = self.client.get("/api/account", headers=self.auth).json["account"]["balance"]
        self.assertEqual(balance, 125_000)

    def test_server_enforces_daily_limit(self):
        repository = self.app.extensions["rbt_repository"]
        with closing(repository.connect()) as connection:
            connection.execute(
                "UPDATE accounts SET daily_limit_cents = 100000 WHERE username = 'demo'"
            )
            connection.commit()
        first = self._transfer(800)
        self.assertEqual(first.status_code, 201)
        rejected = self._transfer(300)
        self.assertEqual(rejected.status_code, 409)
        self.assertEqual(rejected.json["error"]["code"], "DAILY_LIMIT_EXCEEDED")
        balance = self.client.get("/api/account", headers=self.auth).json["account"]["balance"]
        self.assertEqual(balance, 124_200)

    def test_validation_errors_are_structured(self):
        missing_key = self.client.post(
            "/api/transfers",
            json={"amount": 100, "recipient_phone": "+77001234567"},
            headers=self.auth,
        )
        self.assertEqual(missing_key.status_code, 400)
        self.assertEqual(missing_key.json["error"]["code"], "IDEMPOTENCY_KEY_REQUIRED")

        bad_phone = self._transfer(100, phone="123")
        self.assertEqual(bad_phone.status_code, 422)
        self.assertEqual(bad_phone.json["error"]["code"], "INVALID_PHONE")


if __name__ == "__main__":
    unittest.main()
