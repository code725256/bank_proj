from pathlib import Path
import tempfile
import unittest
import uuid

from server.admin_app import create_admin_app
from server.app import create_app
from server.config import BEHAVIOR_MODEL_PATH, INITIAL_MONEY_SUPPLY


class AdminAndMoneySupplyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        database = str(Path(self.temporary.name) / "admin.db")
        self.bank = create_app(
            {
                "TESTING": True,
                "DATABASE_PATH": database,
                "BEHAVIOR_MODEL_PATH": str(BEHAVIOR_MODEL_PATH),
                "AUTO_TRAIN_MODEL": False,
            }
        ).test_client()
        self.admin = create_admin_app({"TESTING": True, "DATABASE_PATH": database}).test_client()
        login = self.admin.post(
            "/admin-api/auth/login", json={"username": "admin", "password": "Admin123!"}
        )
        self.assertEqual(login.status_code, 200)
        self.headers = {"Authorization": "Bearer " + login.json["token"]}

    def tearDown(self):
        self.temporary.cleanup()

    def _supply(self):
        return self.admin.get("/admin-api/money-supply", headers=self.headers).json["money_supply"]

    def _register(self, username, phone):
        response = self.bank.post(
            "/api/auth/register",
            json={
                "owner_name": "Клиент",
                "username": username,
                "password": "Password1",
                "phone": phone,
            },
        )
        self.assertEqual(response.status_code, 201, response.json)
        return response.json["account"]["public_account_id"]

    def test_admin_api_requires_login(self):
        self.assertEqual(self.admin.get("/admin-api/health").json["admin_api_version"], 2)
        self.assertEqual(self.admin.get("/admin-api/summary").status_code, 401)
        wrong = self.admin.post(
            "/admin-api/auth/login", json={"username": "admin", "password": "nope"}
        )
        self.assertEqual(wrong.status_code, 401)
        client_token = self.bank.post(
            "/api/auth/login", json={"username": "demo", "password": "Demo123!"}
        ).json["token"]
        forged = self.admin.get(
            "/admin-api/summary", headers={"Authorization": "Bearer " + client_token}
        )
        self.assertEqual(forged.status_code, 401)

    def test_supply_is_fixed_and_fully_accounted(self):
        supply = self._supply()
        self.assertEqual(supply["total_supply"], INITIAL_MONEY_SUPPLY)
        self.assertEqual(supply["in_circulation"], 175_000)
        self.assertEqual(
            supply["treasury_balance"] + supply["in_circulation"], supply["total_supply"]
        )
        self.assertTrue(supply["invariant_ok"])
        self.assertTrue(supply["ledger_ok"])

        self._register("client.one", "+77010000001")
        after = self._supply()
        self.assertEqual(after["total_supply"], INITIAL_MONEY_SUPPLY)
        self.assertEqual(after["in_circulation"], 225_000)
        self.assertEqual(after["treasury_balance"], supply["treasury_balance"] - 50_000)
        self.assertTrue(after["invariant_ok"] and after["ledger_ok"])

    def test_client_transfers_do_not_change_total_supply(self):
        token = self.bank.post(
            "/api/auth/login", json={"username": "demo", "password": "Demo123!"}
        ).json["token"]
        response = self.bank.post(
            "/api/transfers",
            json={"amount": 700, "recipient_phone": "+77001234567", "device_id": "demo-browser"},
            headers={"Authorization": "Bearer " + token, "Idempotency-Key": str(uuid.uuid4())},
        )
        self.assertEqual(response.status_code, 201)
        supply = self._supply()
        self.assertEqual(supply["in_circulation"], 175_000)
        self.assertTrue(supply["invariant_ok"] and supply["ledger_ok"])

    def test_grant_cannot_exceed_treasury(self):
        public_id = self._register("client.two", "+77010000002")
        free = self._supply()["treasury_balance"]
        too_much = self.admin.post(
            f"/admin-api/users/{public_id}/grant",
            json={"amount": free + 1},
            headers=self.headers,
        )
        self.assertEqual(too_much.status_code, 409)
        self.assertEqual(too_much.json["error"]["code"], "TREASURY_TOO_LOW")

        granted = self.admin.post(
            f"/admin-api/users/{public_id}/grant", json={"amount": free}, headers=self.headers
        )
        self.assertEqual(granted.status_code, 200)
        self.assertEqual(granted.json["user"]["balance"], 50_000 + free)
        supply = self._supply()
        self.assertEqual(supply["treasury_balance"], 0)
        self.assertTrue(supply["invariant_ok"] and supply["ledger_ok"])

        # With an empty treasury new clients open with zero money.
        empty = self.bank.post(
            "/api/auth/register",
            json={
                "owner_name": "Поздний клиент",
                "username": "late.client",
                "password": "Password1",
                "phone": "+77010000003",
            },
        )
        self.assertEqual(empty.status_code, 201)
        self.assertEqual(empty.json["account"]["balance"], 0)

    def test_issue_and_withdraw_are_logged(self):
        issued = self.admin.post(
            "/admin-api/money-supply",
            json={"kind": "ISSUE", "amount": 1_000, "note": "тест"},
            headers=self.headers,
        )
        self.assertEqual(issued.status_code, 200)
        supply = issued.json["money_supply"]
        self.assertEqual(supply["total_supply"], INITIAL_MONEY_SUPPLY + 1_000)
        self.assertEqual(supply["events"][0]["kind"], "ISSUE")
        self.assertEqual(supply["events"][0]["actor"], "admin")

        too_much = self.admin.post(
            "/admin-api/money-supply",
            json={"kind": "WITHDRAW", "amount": supply["treasury_balance"] + 1},
            headers=self.headers,
        )
        self.assertEqual(too_much.status_code, 409)
        self.assertTrue(self._supply()["invariant_ok"])

    def test_admin_limit_and_block_are_enforced(self):
        users = self.admin.get("/admin-api/users?period=30", headers=self.headers).json
        self.assertEqual(users["total"], 2)
        demo = next(user for user in users["users"] if user["balance"] == 125_000)
        public_id = demo["public_account_id"]

        limit = self.admin.put(
            f"/admin-api/users/{public_id}/limit", json={"daily_limit": 500}, headers=self.headers
        )
        self.assertEqual(limit.json["user"]["daily_limit"], 500)
        token = self.bank.post(
            "/api/auth/login", json={"username": "demo", "password": "Demo123!"}
        ).json["token"]
        auth = {"Authorization": "Bearer " + token}

        def transfer(amount):
            return self.bank.post(
                "/api/transfers",
                json={"amount": amount, "recipient_phone": "+77001234567"},
                headers={**auth, "Idempotency-Key": str(uuid.uuid4())},
            )

        self.assertEqual(transfer(600).json["error"]["code"], "DAILY_LIMIT_EXCEEDED")

        blocked = self.admin.put(
            f"/admin-api/users/{public_id}/status", json={"is_active": False}, headers=self.headers
        )
        self.assertEqual(blocked.json["user"]["status"], "BLOCKED")
        self.assertEqual(transfer(100).json["error"]["code"], "ACCOUNT_BLOCKED")


class AutomaticFreezeTests(unittest.TestCase):
    """Antifraud rules freeze the whole account; only an admin unfreezes it."""

    setUp = AdminAndMoneySupplyTests.setUp
    tearDown = AdminAndMoneySupplyTests.tearDown
    _supply = AdminAndMoneySupplyTests._supply
    _register = AdminAndMoneySupplyTests._register

    def _client_auth(self, username="demo", password="Demo123!"):
        token = self.bank.post(
            "/api/auth/login", json={"username": username, "password": password}
        ).json["token"]
        return {"Authorization": "Bearer " + token}

    def _send(self, auth, amount, phone="+77001234567"):
        return self.bank.post(
            "/api/transfers",
            json={"amount": amount, "recipient_phone": phone, "device_id": "demo-browser"},
            headers={**auth, "Idempotency-Key": str(uuid.uuid4())},
        )

    def _last_rules(self):
        items = self.admin.get("/admin-api/fraud/suspicious", headers=self.headers).json["items"]
        return items[0]["rules"]

    def _demo_public_id(self):
        users = self.admin.get("/admin-api/users", headers=self.headers).json["users"]
        return next(u["public_account_id"] for u in users if u["balance"] >= 100_000)

    def test_rapid_transfers_freeze_account_until_admin_unblocks(self):
        auth = self._client_auth()
        for _ in range(4):
            self.assertEqual(self._send(auth, 1_000).json["transaction"]["status"], "COMPLETED")
        frozen = self._send(auth, 1_000)
        self.assertEqual(frozen.json["transaction"]["status"], "BLOCKED")
        self.assertTrue(frozen.json["outcome"]["account_blocked"])
        self.assertEqual(self._last_rules(), ["VELOCITY"])
        account = frozen.json["account"]
        self.assertEqual(account["status"], "BLOCKED")
        self.assertEqual(account["blocked_by"], "antifraud")
        # The client gets a neutral reason; the exact rule stays with the admin.
        self.assertNotIn("10 мин", account["blocked_reason"])
        self.assertEqual(account["balance"], 121_000)  # the fifth transfer moved no money

        again = self._send(auth, 100)
        self.assertEqual(again.status_code, 403)
        self.assertEqual(again.json["error"]["code"], "ACCOUNT_BLOCKED")
        # Clients have no way to lift the freeze themselves.
        self.assertIn(
            self.bank.put("/api/account/status", json={"is_active": True}, headers=auth).status_code,
            (404, 405),
        )

        public_id = self._demo_public_id()
        detail = self.admin.get(f"/admin-api/users/{public_id}", headers=self.headers).json["user"]
        self.assertEqual(detail["blocked_by"], "antifraud")
        self.assertIn("10 мин", detail["blocked_reason"])
        self.assertEqual(detail["status_history"][0]["actor"], "antifraud")
        summary = self.admin.get("/admin-api/summary", headers=self.headers).json["summary"]
        self.assertEqual(summary["antifraud_blocked_users"], 1)

        unblocked = self.admin.put(
            f"/admin-api/users/{public_id}/status",
            json={"is_active": True, "reason": "Клиент подтвердил операции"},
            headers=self.headers,
        ).json["user"]
        self.assertEqual(unblocked["status"], "ACTIVE")
        self.assertIsNone(unblocked["blocked_reason"])
        self.assertEqual(unblocked["status_history"][0]["actor"], "admin")
        self.assertEqual(self._send(auth, 100).status_code, 201)  # old burst is not counted again

    def test_sending_to_many_recipients_freezes_account(self):
        phones = ["+77010000011", "+77010000012", "+77010000013"]
        for index, phone in enumerate(phones):
            self._register(f"mule.target{index}", phone)
        auth = self._client_auth()
        results = [self._send(auth, 500, phone).json for phone in ["+77001234567", *phones]]
        self.assertTrue(results[-1]["outcome"]["account_blocked"])
        self.assertEqual(results[-1]["account"]["status"], "BLOCKED")
        self.assertIn("FAN_OUT", self._last_rules())
        supply = self._supply()
        self.assertTrue(supply["invariant_ok"] and supply["ledger_ok"])

    def test_older_databases_get_block_columns(self):
        from contextlib import closing
        from server.database import BankRepository

        path = Path(self.temporary.name) / "upgrade.db"
        BankRepository(path)
        with closing(BankRepository(path).connect()) as connection:
            for column in ("blocked_reason", "blocked_by", "blocked_at"):
                connection.execute(f"ALTER TABLE accounts DROP COLUMN {column}")
            connection.commit()
        repository = BankRepository(path)
        with closing(repository.connect()) as connection:
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(accounts)")}
        self.assertTrue({"blocked_reason", "blocked_by", "blocked_at"} <= columns)


if __name__ == "__main__":
    unittest.main()
