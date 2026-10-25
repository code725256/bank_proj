from pathlib import Path
import tempfile
import unittest
import uuid

from server import clock
from server.admin_app import create_admin_app
from server.app import create_app
from server.config import BEHAVIOR_MODEL_PATH


class TestLabTests(unittest.TestCase):
    """Bank clock, acting as a client and one-click fraud scenarios."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.database = str(Path(self.temporary.name) / "lab.db")
        model = {"BEHAVIOR_MODEL_PATH": str(BEHAVIOR_MODEL_PATH), "AUTO_TRAIN_MODEL": False}
        self.bank = create_app({"TESTING": True, "DATABASE_PATH": self.database, **model}).test_client()
        self.admin = create_admin_app(
            {"TESTING": True, "DATABASE_PATH": self.database, **model}
        ).test_client()
        token = self.admin.post(
            "/admin-api/auth/login", json={"username": "admin", "password": "Admin123!"}
        ).json["token"]
        self.headers = {"Authorization": "Bearer " + token}
        demo = self.bank.post("/api/auth/login", json={"username": "demo", "password": "Demo123!"})
        self.demo = {"Authorization": "Bearer " + demo.json["token"]}

    def tearDown(self):
        clock._state["offset"] = 0.0  # module state is shared by all tests in the process
        self.temporary.cleanup()

    def _move(self, **payload):
        response = self.admin.post("/admin-api/lab/clock", json=payload, headers=self.headers)
        self.assertEqual(response.status_code, 200, response.json)
        return response.json["clock"]

    def _send(self, amount):
        return self.bank.post(
            "/api/transfers",
            json={"amount": amount, "recipient_phone": "+77001234567", "device_id": "demo-browser"},
            headers={**self.demo, "Idempotency-Key": str(uuid.uuid4())},
        )

    def _account(self):
        return self.bank.get("/api/account", headers=self.demo).json["account"]

    def _run(self, name):
        response = self.admin.post(f"/admin-api/lab/scenarios/{name}", headers=self.headers)
        self.assertEqual(response.status_code, 200, response.json)
        return response.json["run"]

    def test_next_day_resets_the_daily_limit_on_both_servers(self):
        self.assertEqual(self._send(1_000).status_code, 201)
        self.assertEqual(self._account()["daily_spent"], 1_000)
        status = self._move(action="next_day")
        self.assertTrue(status["is_shifted"])
        self.assertTrue(status["local_label"].endswith("09:00"))
        # The client server reads the shared offset on its next request.
        self.assertEqual(self._account()["daily_spent"], 0)
        health = self.bank.get("/api/health").json
        self.assertGreater(health["test_time_offset_seconds"], 0)
        self.assertEqual(self._move(action="reset")["offset_seconds"], 0)
        self.assertEqual(self._account()["daily_spent"], 1_000)

    def test_rule_windows_expire_when_time_moves_on(self):
        for _ in range(4):
            self.assertEqual(self._send(1_000).status_code, 201)
        self._move(action="advance", hours=1)
        # Without the jump the 5th transfer would freeze the account (VELOCITY).
        self.assertEqual(self._send(1_000).status_code, 201)

    def test_clock_validation(self):
        for payload in ({"action": "advance", "hours": 0}, {"action": "back"}, {"action": "advance", "hours": 10_000}):
            response = self.admin.post("/admin-api/lab/clock", json=payload, headers=self.headers)
            self.assertEqual(response.status_code, 422, payload)
        self.assertEqual(self.admin.post("/admin-api/lab/clock", json={"action": "reset"}).status_code, 401)

    def test_transfer_as_client_shows_full_reasoning(self):
        users = self.admin.get("/admin-api/users", headers=self.headers).json["users"]
        demo = next(u["public_account_id"] for u in users if u["balance"] >= 100_000)
        aidana = next(u["public_account_id"] for u in users if u["public_account_id"] != demo)
        response = self.admin.post(
            "/admin-api/lab/transfer",
            json={"from_account": demo, "to_account": aidana, "amount": 700},
            headers=self.headers,
        )
        self.assertEqual(response.status_code, 200, response.json)
        step = response.json["step"]
        self.assertEqual(step["status"], "COMPLETED")
        self.assertIn("factors", step["fraud"])
        self.assertEqual(self._account()["balance"], 124_300)

    def test_scenarios_reproduce_each_scheme(self):
        expected = {
            "normal": ("COMPLETED", None, False),
            "structuring": ("REVIEW", "STRUCTURING", False),
            "fan_in": ("REVIEW", "FAN_IN", False),
            "transit": ("REVIEW", "PASS_THROUGH", False),
            "velocity": ("BLOCKED", "VELOCITY", True),
            "fan_out": ("BLOCKED", "FAN_OUT", True),
            "new_recipient": ("REVIEW", "NEW_RECIPIENT", False),
        }
        listed = self.admin.get("/admin-api/lab/scenarios", headers=self.headers).json["scenarios"]
        self.assertEqual({item["id"] for item in listed}, set(expected))
        for name, (status, rule, frozen) in expected.items():
            with self.subTest(name):
                last = self._run(name)["steps"][-1]
                self.assertEqual(last["status"], status, last)
                if rule:
                    self.assertIn(rule, last["rules"])
                self.assertEqual(last["account_blocked"], frozen)
        supply = self.admin.get("/admin-api/money-supply", headers=self.headers).json["money_supply"]
        self.assertTrue(supply["invariant_ok"] and supply["ledger_ok"])
        codes = {
            flag["code"]
            for account in self.admin.get("/admin-api/fraud/schemes", headers=self.headers).json["accounts"]
            for flag in account["flags"]
        }
        self.assertTrue({"STRUCTURING", "FAN_IN", "SHARED_DEVICE", "CHAIN"} <= codes, codes)

    def test_wipe_clients_returns_money_to_treasury(self):
        self._run("transit")
        refused = self.admin.post("/admin-api/lab/wipe-clients", json={}, headers=self.headers)
        self.assertEqual(refused.status_code, 422)
        response = self.admin.post(
            "/admin-api/lab/wipe-clients", json={"confirm": "DELETE"}, headers=self.headers
        )
        self.assertEqual(response.status_code, 200, response.json)
        self.assertEqual(response.json["result"]["clients_deleted"], 5)
        self.assertEqual(self.admin.get("/admin-api/users", headers=self.headers).json["total"], 0)
        supply = self.admin.get("/admin-api/money-supply", headers=self.headers).json["money_supply"]
        self.assertTrue(supply["invariant_ok"] and supply["ledger_ok"])
        self.assertEqual(supply["treasury_balance"], supply["total_supply"])
        # Old sessions die with their accounts; new clients can register again.
        self.assertEqual(self.bank.get("/api/account", headers=self.demo).status_code, 401)
        again = self.bank.post(
            "/api/auth/register",
            json={"owner_name": "Новый", "username": "demo", "password": "Password1", "phone": "+77001112233"},
        )
        self.assertEqual(again.status_code, 201, again.json)

    def test_only_transfer_type_is_accepted(self):
        response = self.bank.post(
            "/api/transfers",
            json={"amount": 100, "recipient_phone": "+77001234567", "transaction_type": "CASH_OUT"},
            headers={**self.demo, "Idempotency-Key": str(uuid.uuid4())},
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json["error"]["code"], "INVALID_TRANSACTION_TYPE")

    def test_lab_can_be_switched_off(self):
        admin = create_admin_app(
            {"TESTING": True, "DATABASE_PATH": self.database, "LAB_ENABLED": False}
        ).test_client()
        self.assertFalse(admin.get("/admin-api/health").json["lab_enabled"])
        response = admin.post("/admin-api/lab/clock", json={"action": "reset"}, headers=self.headers)
        self.assertEqual(response.status_code, 403)


if __name__ == "__main__":
    unittest.main()
