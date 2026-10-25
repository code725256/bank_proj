from datetime import datetime, timedelta, timezone
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from server.app import create_app
from server.config import BEHAVIOR_MODEL_PATH
from server.database import BankRepository, money_to_cents


class TurnoverApiTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.database = Path(self.temporary.name) / "turnover.db"
        self.app = create_app(
            {
                "TESTING": True,
                "DATABASE_PATH": str(self.database),
                "BEHAVIOR_MODEL_PATH": str(BEHAVIOR_MODEL_PATH),
                "AUTO_TRAIN_MODEL": False,
            }
        )
        self.client = self.app.test_client()
        self.repository = self.app.extensions["rbt_repository"]
        login = self.client.post(
            "/api/auth/login", json={"username": "demo", "password": "Demo123!"}
        )
        self.demo_id = login.json["account"]["id"]
        self.client.environ_base["HTTP_AUTHORIZATION"] = "Bearer " + login.json["token"]
        self.now = datetime.now(timezone.utc)
        with closing(self.repository.connect()) as connection:
            connection.execute(
                "DELETE FROM transactions WHERE account_id = ?", (self.demo_id,)
            )
            self._insert(
                connection,
                "incoming",
                "+77001111111",
                10_000,
                "INCOMING",
                "COMPLETED",
                "LOW",
                1,
            )
            self._insert(
                connection,
                "outgoing",
                "+77002222222",
                2_500,
                "OUTGOING",
                "COMPLETED",
                "MEDIUM",
                2,
            )
            self._insert(
                connection,
                "review",
                "+77003333333",
                4_000,
                "OUTGOING",
                "REVIEW",
                "MEDIUM",
                3,
            )
            self._insert(
                connection,
                "blocked",
                "+77004444444",
                8_000,
                "OUTGOING",
                "BLOCKED",
                "HIGH",
                4,
            )
            self._insert(
                connection,
                "old",
                "+77005555555",
                900,
                "OUTGOING",
                "COMPLETED",
                "LOW",
                31,
            )
            connection.commit()

    def tearDown(self):
        self.temporary.cleanup()

    def _insert(
        self,
        connection,
        transaction_id,
        recipient_phone,
        amount,
        direction,
        status,
        risk_level,
        days_ago,
    ):
        timestamp = (self.now - timedelta(days=days_ago)).isoformat()
        risk_score = {"LOW": 10, "MEDIUM": 50, "HIGH": 90}[risk_level]
        connection.execute(
            """
            INSERT INTO transactions
                (id, account_id, recipient_phone, amount_cents, direction,
                 transaction_type, timestamp, status, fraud_probability,
                 risk_score, risk_level, decision, factors_json, device_id,
                 distance_km, created_at)
            VALUES (?, ?, ?, ?, ?, 'TRANSFER', ?, ?, ?, ?, ?, 'TEST', '[]',
                    'test-device', 0, ?)
            """,
            (
                transaction_id,
                self.demo_id,
                recipient_phone,
                money_to_cents(amount),
                direction,
                timestamp,
                status,
                risk_score / 100,
                risk_score,
                risk_level,
                timestamp,
            ),
        )

    @staticmethod
    def _all_keys(value):
        if isinstance(value, dict):
            keys = set(value)
            for nested in value.values():
                keys.update(TurnoverApiTests._all_keys(nested))
            return keys
        if isinstance(value, list):
            keys = set()
            for nested in value:
                keys.update(TurnoverApiTests._all_keys(nested))
            return keys
        return set()

    def test_turnover_aggregates_completed_and_attempted_money(self):
        response = self.client.get("/api/analytics/turnover?period=30")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()

        self.assertEqual(body["period"], "30")
        self.assertEqual(body["period_days"], 30)
        self.assertEqual(
            body["summary"],
            {
                "total_incoming": 10_000.0,
                "total_outgoing": 2_500.0,
                "held_review": 4_000.0,
                "blocked_amount": 8_000.0,
                "turnover": 12_500.0,
                "net_flow": 7_500.0,
                "transaction_count": 4,
            },
        )
        self.assertEqual(body["status_counts"]["COMPLETED"], 2)
        self.assertEqual(body["status_counts"]["REVIEW"], 1)
        self.assertEqual(body["status_counts"]["BLOCKED"], 1)
        # Risk levels are staff-only and are shown in the admin panel instead.
        self.assertNotIn("risk_counts", body)
        self.assertFalse(
            any({"risk_level", "risk_score"} & set(flow) for flow in body["flows"])
        )
        self.assertEqual(len(body["daily"]), 30)
        self.assertEqual(
            sum(day["total_incoming"] for day in body["daily"]), 10_000.0
        )
        self.assertEqual(
            sum(day["total_outgoing"] for day in body["daily"]), 2_500.0
        )

    def test_all_period_includes_older_rows_and_period_is_validated(self):
        all_response = self.client.get("/api/analytics/turnover?period=all")
        self.assertEqual(all_response.status_code, 200)
        self.assertEqual(all_response.json["summary"]["total_outgoing"], 3_400.0)
        self.assertIsNone(all_response.json["period_days"])

        invalid = self.client.get("/api/analytics/turnover?period=365")
        self.assertEqual(invalid.status_code, 422)
        self.assertEqual(invalid.json["error"]["code"], "INVALID_PERIOD")

    def test_turnover_contains_only_anonymized_wallet_identifiers(self):
        response = self.client.get("/api/analytics/turnover?period=all")
        body = response.get_json()
        serialized = json.dumps(body, ensure_ascii=False)

        self.assertTrue(body["account"]["public_account_id"].startswith("RBTW_"))
        self.assertNotIn("Демо-клиент RBT", serialized)
        for phone in (
            "+77001111111",
            "+77002222222",
            "+77003333333",
            "+77004444444",
            "+77005555555",
        ):
            self.assertNotIn(phone, serialized)
        self.assertFalse(
            {"recipient_phone", "client_id", "owner_name", "account_id"}
            & self._all_keys(body)
        )
        for flow in body["flows"]:
            self.assertTrue(flow["flow_id"].startswith("TX-"))
            self.assertTrue(
                flow["from_wallet"].startswith(("RBTW_", "WLT_"))
            )
            self.assertTrue(flow["to_wallet"].startswith(("RBTW_", "WLT_")))

    def test_public_account_id_is_stable(self):
        first = self.client.get("/api/account").json["account"]["public_account_id"]
        reopened = BankRepository(self.database)
        second = reopened.account_row(self.demo_id)["public_account_id"]
        self.assertEqual(first, second)

    def test_local_demo_cors_and_private_network_preflight(self):
        response = self.client.options(
            "/api/transfers",
            headers={
                "Origin": "null",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type, Authorization, Idempotency-Key",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        self.assertEqual(response.status_code, 204)
        self.assertEqual(response.headers["Access-Control-Allow-Origin"], "null")
        self.assertIn("POST", response.headers["Access-Control-Allow-Methods"])
        self.assertIn(
            "Idempotency-Key", response.headers["Access-Control-Allow-Headers"]
        )
        self.assertIn("Authorization", response.headers["Access-Control-Allow-Headers"])
        self.assertEqual(
            response.headers["Access-Control-Allow-Private-Network"], "true"
        )
        self.assertNotIn("Access-Control-Allow-Credentials", response.headers)

        local = self.client.get(
            "/api/health", headers={"Origin": "http://127.0.0.1:5500"}
        )
        self.assertEqual(
            local.headers["Access-Control-Allow-Origin"],
            "http://127.0.0.1:5500",
        )
        external = self.client.get(
            "/api/health", headers={"Origin": "https://example.com"}
        )
        self.assertNotIn("Access-Control-Allow-Origin", external.headers)


class LegacyDatabaseMigrationTests(unittest.TestCase):
    def test_single_account_database_is_backed_up_and_replaced(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "legacy.db"
            with closing(sqlite3.connect(path)) as connection:
                connection.execute(
                    """
                    CREATE TABLE accounts (
                        id INTEGER PRIMARY KEY,
                        client_id TEXT NOT NULL UNIQUE,
                        owner_name TEXT NOT NULL,
                        currency TEXT NOT NULL DEFAULT 'KZT',
                        balance_cents INTEGER NOT NULL,
                        daily_limit_cents INTEGER NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                now = datetime.now(timezone.utc).isoformat()
                connection.execute(
                    """
                    INSERT INTO accounts
                        (id, client_id, owner_name, currency, balance_cents,
                         daily_limit_cents, created_at, updated_at)
                    VALUES (1, 'legacy-private-id', 'Legacy Name', 'KZT',
                            10000, 10000, ?, ?)
                    """,
                    (now, now),
                )
                connection.commit()

            repository = BankRepository(path)
            backup = repository.legacy_backup_path
            self.assertIsNotNone(backup)
            self.assertTrue(backup.is_file())
            with closing(sqlite3.connect(backup)) as connection:
                legacy = connection.execute("SELECT client_id FROM accounts").fetchone()
            self.assertEqual(legacy[0], "legacy-private-id")
            self.assertIsNotNone(repository.treasury_row())
            self.assertIsNone(BankRepository(path).legacy_backup_path)


if __name__ == "__main__":
    unittest.main()
