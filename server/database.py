"""SQLite ledger for the multi-user bank with a closed money supply.

Money is never created by a client operation. The whole supply is issued into
the treasury account (role ``TREASURY``) and every movement is written as a
pair of ledger rows, so at any moment::

    treasury balance + sum(client balances) == issued - withdrawn supply
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from contextlib import closing
import json
import secrets
import sqlite3
import uuid

from werkzeug.security import generate_password_hash

from . import clock
from .config import (
    DATABASE_PATH,
    DEFAULT_ADMIN_PASSWORD,
    DEFAULT_ADMIN_USERNAME,
    DEFAULT_DAILY_LIMIT,
    DEMO_CLIENT_PASSWORD,
    DEMO_CLIENT_USERNAME,
    INITIAL_MONEY_SUPPLY,
)


TREASURY_CLIENT_ID = "RBT-TREASURY"
TREASURY_PUBLIC_ID = "RBTW_TREASURY"
TREASURY_NAME = "RBT Банк"


def money_to_cents(value: float) -> int:
    return int(round(float(value) * 100))


def cents_to_money(value: int) -> float:
    return round(int(value or 0) / 100, 2)


def mask_name(owner_name: str) -> str:
    """"Айдана Нурланова" -> "Айдана Н." so history does not leak full names."""
    parts = str(owner_name or "").split()
    if not parts:
        return "Клиент RBT"
    if len(parts) == 1:
        return parts[0]
    return f"{parts[0]} {parts[1][0]}."


class BankRepository:
    def __init__(self, path: Path = DATABASE_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self):
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 15000")
        return connection

    # ------------------------------------------------------------------ schema
    def _is_legacy_database(self) -> bool:
        if not self.path.is_file():
            return False
        with closing(sqlite3.connect(self.path)) as connection:
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            if "accounts" not in tables:
                return False
            columns = {
                row[1] for row in connection.execute("PRAGMA table_info(accounts)")
            }
        return "role" not in columns

    def _backup_legacy_database(self):
        """The single-account v1 schema cannot hold users; keep it, start fresh."""
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = self.path.with_name(f"{self.path.stem}.v1-backup-{stamp}{self.path.suffix}")
        self.path.rename(backup)
        for suffix in ("-wal", "-shm"):
            sidecar = self.path.with_name(self.path.name + suffix)
            if sidecar.exists():
                sidecar.rename(backup.with_name(backup.name + suffix))
        self.legacy_backup_path = backup

    def initialize(self):
        self.legacy_backup_path = None
        if self._is_legacy_database():
            self._backup_legacy_database()
        with closing(self.connect()) as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS accounts (
                    id INTEGER PRIMARY KEY,
                    client_id TEXT NOT NULL UNIQUE,
                    role TEXT NOT NULL DEFAULT 'CLIENT'
                        CHECK (role IN ('CLIENT', 'TREASURY')),
                    owner_name TEXT NOT NULL,
                    username TEXT UNIQUE COLLATE NOCASE,
                    password_hash TEXT,
                    phone TEXT UNIQUE,
                    public_account_id TEXT NOT NULL UNIQUE,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    blocked_reason TEXT,
                    blocked_by TEXT,
                    blocked_at TEXT,
                    currency TEXT NOT NULL DEFAULT 'KZT',
                    balance_cents INTEGER NOT NULL CHECK (balance_cents >= 0),
                    daily_limit_cents INTEGER NOT NULL CHECK (daily_limit_cents >= 0),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS transactions (
                    id TEXT PRIMARY KEY,
                    account_id INTEGER NOT NULL REFERENCES accounts(id),
                    counterparty_account_id INTEGER REFERENCES accounts(id),
                    transfer_id TEXT,
                    recipient_phone TEXT,
                    description TEXT,
                    amount_cents INTEGER NOT NULL CHECK (amount_cents >= 0),
                    direction TEXT NOT NULL CHECK (direction IN ('INCOMING', 'OUTGOING')),
                    transaction_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    status TEXT NOT NULL,
                    fraud_probability REAL,
                    risk_score INTEGER,
                    risk_level TEXT,
                    decision TEXT,
                    factors_json TEXT NOT NULL DEFAULT '[]',
                    idempotency_key TEXT,
                    device_id TEXT,
                    distance_km REAL NOT NULL DEFAULT 0,
                    failure_reason TEXT,
                    created_at TEXT NOT NULL,
                    UNIQUE (account_id, idempotency_key)
                );

                CREATE INDEX IF NOT EXISTS idx_transactions_account_time
                    ON transactions(account_id, timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_transactions_recipient
                    ON transactions(account_id, recipient_phone, timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_transactions_time
                    ON transactions(timestamp DESC);

                CREATE TABLE IF NOT EXISTS money_supply_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL CHECK (kind IN ('ISSUE', 'WITHDRAW')),
                    amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
                    total_after_cents INTEGER NOT NULL CHECK (total_after_cents >= 0),
                    actor TEXT NOT NULL,
                    note TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS account_status_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account_id INTEGER NOT NULL REFERENCES accounts(id),
                    is_active INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    transaction_id TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_status_events_account
                    ON account_status_events(account_id, id DESC);

                CREATE TABLE IF NOT EXISTS admins (
                    id INTEGER PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS app_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            # The client and admin servers may start against a fresh file at the
            # same moment; the write lock makes exactly one of them seed it.
            connection.execute("BEGIN IMMEDIATE")
            self._add_missing_columns(connection)
            for key in ("analytics_hmac_key", "client_token_secret", "admin_token_secret"):
                self._ensure_secret(connection, key)
            if self.treasury_row(connection, required=False) is None:
                self._seed(connection)
            connection.commit()

    @staticmethod
    def _add_missing_columns(connection):
        """Upgrade multi-user databases created before account freezing existed."""
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(accounts)")}
        for name in ("blocked_reason", "blocked_by", "blocked_at"):
            if name not in columns:
                connection.execute(f"ALTER TABLE accounts ADD COLUMN {name} TEXT")
        # Manual review decisions on held (REVIEW) transfers.
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(transactions)")}
        for name in ("reviewed_by", "reviewed_at"):
            if name not in columns:
                connection.execute(f"ALTER TABLE transactions ADD COLUMN {name} TEXT")

    def set_account_status(self, connection, account_id, active, *, reason, actor,
                           transaction_id=None, moment=None):
        """Block or unblock an account and log who did it. Caller commits."""
        moment = (moment or clock.now()).isoformat()
        if active:
            connection.execute(
                """
                UPDATE accounts SET is_active = 1, blocked_reason = NULL,
                    blocked_by = NULL, blocked_at = NULL, updated_at = ?
                WHERE id = ?
                """,
                (moment, account_id),
            )
        else:
            connection.execute(
                """
                UPDATE accounts SET is_active = 0, blocked_reason = ?,
                    blocked_by = ?, blocked_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (reason, actor, moment, moment, account_id),
            )
        connection.execute(
            """
            INSERT INTO account_status_events
                (account_id, is_active, reason, actor, transaction_id, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (account_id, int(bool(active)), reason, actor, transaction_id, moment),
        )

    def list_status_events(self, account_id, limit=10, connection=None):
        owns_connection = connection is None
        connection = connection or self.connect()
        try:
            return connection.execute(
                """
                SELECT * FROM account_status_events WHERE account_id = ?
                ORDER BY id DESC LIMIT ?
                """,
                (int(account_id), int(limit)),
            ).fetchall()
        finally:
            if owns_connection:
                connection.close()

    @staticmethod
    def _ensure_secret(connection, key):
        connection.execute(
            "INSERT OR IGNORE INTO app_metadata (key, value, created_at) VALUES (?, ?, ?)",
            (key, secrets.token_hex(32), datetime.now(timezone.utc).isoformat()),
        )

    def secret(self, key: str, connection=None) -> bytes:
        owns_connection = connection is None
        connection = connection or self.connect()
        try:
            row = connection.execute(
                "SELECT value FROM app_metadata WHERE key = ?", (key,)
            ).fetchone()
            if row is None:
                raise RuntimeError(f"Secret {key} is missing")
            return str(row["value"]).encode("ascii")
        finally:
            if owns_connection:
                connection.close()

    def get_metadata(self, key: str):
        with closing(self.connect()) as connection:
            row = connection.execute(
                "SELECT value FROM app_metadata WHERE key = ?", (key,)
            ).fetchone()
        return None if row is None else row["value"]

    def set_metadata(self, key: str, value: str):
        with closing(self.connect()) as connection:
            connection.execute(
                """
                INSERT INTO app_metadata (key, value, created_at) VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value, datetime.now(timezone.utc).isoformat()),
            )
            connection.commit()

    def analytics_secret(self, connection=None) -> bytes:
        return self.secret("analytics_hmac_key", connection)

    @staticmethod
    def new_public_account_id() -> str:
        """Return a random, non-personal identifier safe to show in the UI."""
        return "RBTW_" + secrets.token_hex(12).upper()

    # -------------------------------------------------------------------- seed
    def _seed(self, connection):
        now = datetime.now(timezone.utc)
        created = now - timedelta(days=920)
        connection.execute(
            """
            INSERT INTO accounts
                (client_id, role, owner_name, public_account_id, currency,
                 balance_cents, daily_limit_cents, created_at, updated_at)
            VALUES (?, 'TREASURY', ?, ?, 'KZT', 0, 0, ?, ?)
            """,
            (TREASURY_CLIENT_ID, TREASURY_NAME, TREASURY_PUBLIC_ID,
             created.isoformat(), now.isoformat()),
        )
        self.change_supply(
            connection,
            "ISSUE",
            money_to_cents(INITIAL_MONEY_SUPPLY),
            actor="system",
            note="Первичная эмиссия при создании банка",
            moment=created,
        )

        demo = self.create_client(
            connection,
            owner_name="Демо-клиент RBT",
            username=DEMO_CLIENT_USERNAME,
            password=DEMO_CLIENT_PASSWORD,
            phone="+77001112233",
            created_at=created,
        )
        friend = self.create_client(
            connection,
            owner_name="Айдана Нурланова",
            username="aidana",
            password="Aidana123!",
            phone="+77001234567",
            created_at=now - timedelta(days=400),
        )
        treasury_id = self.treasury_row(connection)["id"]

        def at(days):
            return (now - timedelta(days=days)).isoformat()

        # Opening balances come from the treasury, then a little P2P history so
        # the behaviour model sees a known recipient and a typical amount.
        # Final balances: demo 125 000 ₸, aidana 50 000 ₸.
        history = [
            (treasury_id, demo, 123_700, "GRANT", 30, "Стартовый баланс"),
            (treasury_id, friend, 51_300, "GRANT", 30, "Стартовый баланс"),
            (friend, demo, 5_000, "TRANSFER", 24, None),
            (demo, friend, 1_200, "TRANSFER", 18, None),
            (demo, friend, 2_500, "TRANSFER", 8, None),
        ]
        for sender, recipient, amount, tx_type, days, description in history:
            self.post_transfer(
                connection,
                sender_id=sender,
                recipient_id=recipient,
                amount_cents=money_to_cents(amount),
                transaction_type=tx_type,
                timestamp=at(days),
                status="COMPLETED",
                description=description,
                device_id="demo-browser",
                fraud={"probability": 0.02, "score": 2, "level": "LOW",
                       "decision": "NORMAL", "factors": []},
            )

        self.create_admin(
            connection,
            DEFAULT_ADMIN_USERNAME,
            DEFAULT_ADMIN_PASSWORD,
            "Администратор RBT",
        )

    def create_admin(self, connection, username, password, display_name):
        connection.execute(
            """
            INSERT INTO admins (username, password_hash, display_name, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (username, generate_password_hash(password), display_name,
             datetime.now(timezone.utc).isoformat()),
        )

    def create_client(self, connection, *, owner_name, username, password, phone,
                      created_at=None, daily_limit=DEFAULT_DAILY_LIMIT):
        created_at = created_at or clock.now()
        public_id = self.new_public_account_id()
        while connection.execute(
            "SELECT 1 FROM accounts WHERE public_account_id = ?", (public_id,)
        ).fetchone():
            public_id = self.new_public_account_id()
        cursor = connection.execute(
            """
            INSERT INTO accounts
                (client_id, role, owner_name, username, password_hash, phone,
                 public_account_id, currency, balance_cents, daily_limit_cents,
                 created_at, updated_at)
            VALUES (?, 'CLIENT', ?, ?, ?, ?, ?, 'KZT', 0, ?, ?, ?)
            """,
            (
                "RBT-" + uuid.uuid4().hex[:12].upper(),
                owner_name,
                username,
                generate_password_hash(password),
                phone,
                public_id,
                money_to_cents(daily_limit),
                created_at.isoformat(),
                created_at.isoformat(),
            ),
        )
        return cursor.lastrowid

    # ------------------------------------------------------------ money supply
    def supply_total_cents(self, connection) -> int:
        row = connection.execute(
            """
            SELECT COALESCE(SUM(CASE WHEN kind = 'ISSUE' THEN amount_cents
                                     ELSE -amount_cents END), 0) AS value
            FROM money_supply_events
            """
        ).fetchone()
        return int(row["value"])

    def change_supply(self, connection, kind, amount_cents, *, actor, note=None, moment=None):
        """Issue money into, or withdraw it from, the treasury. Caller commits."""
        moment = moment or clock.now()
        treasury = self.treasury_row(connection)
        if kind == "ISSUE":
            delta = amount_cents
        elif kind == "WITHDRAW":
            if amount_cents > int(treasury["balance_cents"]):
                raise ValueError("treasury balance is too low")
            delta = -amount_cents
        else:
            raise ValueError(f"unknown supply operation {kind}")
        total_after = self.supply_total_cents(connection) + delta
        connection.execute(
            "UPDATE accounts SET balance_cents = balance_cents + ?, updated_at = ? WHERE id = ?",
            (delta, moment.isoformat(), treasury["id"]),
        )
        connection.execute(
            """
            INSERT INTO money_supply_events
                (kind, amount_cents, total_after_cents, actor, note, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (kind, amount_cents, total_after, actor, note, moment.isoformat()),
        )
        return total_after

    def list_supply_events(self, limit=20, connection=None):
        owns_connection = connection is None
        connection = connection or self.connect()
        try:
            return connection.execute(
                "SELECT * FROM money_supply_events ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        finally:
            if owns_connection:
                connection.close()

    # ---------------------------------------------------------------- accounts
    def treasury_row(self, connection=None, required=True):
        owns_connection = connection is None
        connection = connection or self.connect()
        try:
            row = connection.execute(
                "SELECT * FROM accounts WHERE role = 'TREASURY' LIMIT 1"
            ).fetchone()
            if row is None and required:
                raise RuntimeError("Treasury account is missing")
            return row
        finally:
            if owns_connection:
                connection.close()

    def account_row(self, account_id, connection=None):
        owns_connection = connection is None
        connection = connection or self.connect()
        try:
            row = connection.execute(
                "SELECT * FROM accounts WHERE id = ?", (int(account_id),)
            ).fetchone()
            if row is None:
                raise LookupError(f"Account {account_id} is missing")
            return row
        finally:
            if owns_connection:
                connection.close()

    def find_account(self, connection, *, username=None, phone=None, public_id=None):
        if username is not None:
            return connection.execute(
                "SELECT * FROM accounts WHERE role = 'CLIENT' AND username = ?",
                (username,),
            ).fetchone()
        if phone is not None:
            return connection.execute(
                "SELECT * FROM accounts WHERE role = 'CLIENT' AND phone = ?", (phone,)
            ).fetchone()
        if public_id is not None:
            return connection.execute(
                "SELECT * FROM accounts WHERE role = 'CLIENT' AND public_account_id = ?",
                (public_id,),
            ).fetchone()
        raise ValueError("no lookup key")

    def daily_spent_cents(self, account_id, start_utc: str, end_utc: str, connection=None):
        owns_connection = connection is None
        connection = connection or self.connect()
        try:
            row = connection.execute(
                """
                SELECT COALESCE(SUM(amount_cents), 0) AS value
                FROM transactions
                WHERE account_id = ? AND direction = 'OUTGOING'
                  AND status = 'COMPLETED' AND timestamp >= ? AND timestamp < ?
                """,
                (int(account_id), start_utc, end_utc),
            ).fetchone()
            return int(row["value"])
        finally:
            if owns_connection:
                connection.close()

    # ------------------------------------------------------------ transactions
    def post_transfer(self, connection, *, sender_id, recipient_id, amount_cents,
                      transaction_type, timestamp, status, fraud, description=None,
                      idempotency_key=None, device_id=None, distance_km=0.0):
        """Write one money movement. Caller owns the transaction and commits.

        COMPLETED moves money and writes a mirrored INCOMING row for the
        recipient. REVIEW/BLOCKED only record the sender's attempt: no money
        leaves the account, so the supply invariant is untouched.
        """
        sender = self.account_row(sender_id, connection)
        recipient = self.account_row(recipient_id, connection)
        transfer_id = "tr_" + uuid.uuid4().hex
        outgoing_id = "tx_" + uuid.uuid4().hex
        if status == "COMPLETED":
            cursor = connection.execute(
                """
                UPDATE accounts SET balance_cents = balance_cents - ?, updated_at = ?
                WHERE id = ? AND balance_cents >= ?
                """,
                (amount_cents, timestamp, sender_id, amount_cents),
            )
            if cursor.rowcount != 1:
                raise ValueError("insufficient funds")
            connection.execute(
                "UPDATE accounts SET balance_cents = balance_cents + ?, updated_at = ? WHERE id = ?",
                (amount_cents, timestamp, recipient_id),
            )

        factors_json = json.dumps(fraud.get("factors", []), ensure_ascii=False)
        insert = """
            INSERT INTO transactions
                (id, account_id, counterparty_account_id, transfer_id,
                 recipient_phone, description, amount_cents, direction,
                 transaction_type, timestamp, status, fraud_probability,
                 risk_score, risk_level, decision, factors_json,
                 idempotency_key, device_id, distance_km, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        connection.execute(
            insert,
            (
                outgoing_id, sender_id, recipient_id, transfer_id,
                recipient["phone"], description, amount_cents, "OUTGOING",
                transaction_type, timestamp, status, fraud.get("probability"),
                fraud.get("score"), fraud.get("level"), fraud.get("decision"),
                factors_json, idempotency_key, device_id, float(distance_km or 0),
                timestamp,
            ),
        )
        if status == "COMPLETED":
            connection.execute(
                insert,
                (
                    "tx_" + uuid.uuid4().hex, recipient_id, sender_id, transfer_id,
                    sender["phone"], description, amount_cents, "INCOMING",
                    transaction_type, timestamp, status, fraud.get("probability"),
                    fraud.get("score"), fraud.get("level"), fraud.get("decision"),
                    factors_json, None, None, 0.0, timestamp,
                ),
            )
        return outgoing_id

    def wipe_clients(self, connection):
        """Delete every client with their history; all money returns to the treasury.

        Admins, the treasury, the money-supply journal and secrets are kept, so
        afterwards: treasury balance == issued − withdrawn. Caller commits.
        """
        clients = connection.execute(
            "SELECT COUNT(*) AS value FROM accounts WHERE role = 'CLIENT'"
        ).fetchone()["value"]
        transactions = connection.execute(
            "SELECT COUNT(*) AS value FROM transactions"
        ).fetchone()["value"]
        connection.execute("DELETE FROM account_status_events")
        connection.execute("DELETE FROM transactions")
        connection.execute("DELETE FROM accounts WHERE role = 'CLIENT'")
        connection.execute(
            "UPDATE accounts SET balance_cents = ?, updated_at = ? WHERE role = 'TREASURY'",
            (self.supply_total_cents(connection), clock.now().isoformat()),
        )
        return {"clients_deleted": int(clients), "transactions_deleted": int(transactions)}

    def resolve_review(self, connection, transaction_id, approve, *, actor, note=None,
                       moment=None):
        """Settle a held transfer: approve moves the money now, reject cancels it.

        Caller owns the transaction and commits. Raises LookupError when the
        transfer is not waiting for review, ValueError when it cannot be paid.
        """
        moment = (moment or clock.now()).isoformat()
        row = connection.execute(
            """
            SELECT * FROM transactions
            WHERE id = ? AND direction = 'OUTGOING' AND status = 'REVIEW'
            """,
            (transaction_id,),
        ).fetchone()
        if row is None:
            raise LookupError("transfer is not waiting for review")
        if not approve:
            connection.execute(
                """
                UPDATE transactions SET status = 'REJECTED', failure_reason = ?,
                    reviewed_by = ?, reviewed_at = ?
                WHERE id = ?
                """,
                (note or "Отклонено службой безопасности", actor, moment, transaction_id),
            )
            return row
        sender = self.account_row(row["account_id"], connection)
        recipient = self.account_row(row["counterparty_account_id"], connection)
        if not sender["is_active"] or not recipient["is_active"]:
            raise ValueError("account is blocked")
        amount_cents = int(row["amount_cents"])
        cursor = connection.execute(
            """
            UPDATE accounts SET balance_cents = balance_cents - ?, updated_at = ?
            WHERE id = ? AND balance_cents >= ?
            """,
            (amount_cents, moment, sender["id"], amount_cents),
        )
        if cursor.rowcount != 1:
            raise ValueError("insufficient funds")
        connection.execute(
            "UPDATE accounts SET balance_cents = balance_cents + ?, updated_at = ? WHERE id = ?",
            (amount_cents, moment, recipient["id"]),
        )
        connection.execute(
            """
            UPDATE transactions SET status = 'COMPLETED', reviewed_by = ?, reviewed_at = ?
            WHERE id = ?
            """,
            (actor, moment, transaction_id),
        )
        # The recipient sees the money from the moment the attempt was made,
        # matching the sender's row so both sides of the ledger line up.
        connection.execute(
            """
            INSERT INTO transactions
                (id, account_id, counterparty_account_id, transfer_id,
                 recipient_phone, description, amount_cents, direction,
                 transaction_type, timestamp, status, fraud_probability,
                 risk_score, risk_level, decision, factors_json,
                 reviewed_by, reviewed_at, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'INCOMING', ?, ?, 'COMPLETED', ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "tx_" + uuid.uuid4().hex, recipient["id"], sender["id"], row["transfer_id"],
                sender["phone"], row["description"], amount_cents,
                row["transaction_type"], row["timestamp"], row["fraud_probability"],
                row["risk_score"], row["risk_level"], row["decision"], row["factors_json"],
                actor, moment, moment,
            ),
        )
        return row

    def list_transactions(self, account_id, limit=20):
        with closing(self.connect()) as connection:
            rows = connection.execute(
                """
                SELECT t.*, c.owner_name AS counterparty_name, c.role AS counterparty_role
                FROM transactions t
                LEFT JOIN accounts c ON c.id = t.counterparty_account_id
                WHERE t.account_id = ?
                ORDER BY t.timestamp DESC LIMIT ?
                """,
                (int(account_id), int(limit)),
            ).fetchall()
        return [self.serialize_transaction(row) for row in rows]

    def transaction_with_counterparty(self, transaction_id, connection):
        return connection.execute(
            """
            SELECT t.*, c.owner_name AS counterparty_name, c.role AS counterparty_role
            FROM transactions t
            LEFT JOIN accounts c ON c.id = t.counterparty_account_id
            WHERE t.id = ?
            """,
            (transaction_id,),
        ).fetchone()

    def list_transactions_for_analytics(
        self, account_id, start_utc: str | None, end_utc: str, connection=None
    ):
        owns_connection = connection is None
        connection = connection or self.connect()
        try:
            query = "SELECT * FROM transactions WHERE account_id = ? AND timestamp < ?"
            params = [int(account_id), end_utc]
            if start_utc is not None:
                query += " AND timestamp >= ?"
                params.append(start_utc)
            return connection.execute(query + " ORDER BY timestamp DESC", params).fetchall()
        finally:
            if owns_connection:
                connection.close()

    def find_by_idempotency(self, account_id, key, connection=None):
        if not key:
            return None
        owns_connection = connection is None
        connection = connection or self.connect()
        try:
            row = connection.execute(
                "SELECT id FROM transactions WHERE account_id = ? AND idempotency_key = ?",
                (int(account_id), key),
            ).fetchone()
            return self.transaction_with_counterparty(row["id"], connection) if row else None
        finally:
            if owns_connection:
                connection.close()

    @staticmethod
    def serialize_transaction(row):
        factors = []
        try:
            factors = json.loads(row["factors_json"] or "[]")
        except (TypeError, json.JSONDecodeError):
            pass
        amount = cents_to_money(row["amount_cents"])
        keys = row.keys()
        counterparty_name = None
        if "counterparty_name" in keys and row["counterparty_name"]:
            counterparty_name = (
                TREASURY_NAME
                if row["counterparty_role"] == "TREASURY"
                else mask_name(row["counterparty_name"])
            )
        if counterparty_name and row["description"]:
            counterparty_name = f"{counterparty_name} · {row['description']}"
        return {
            "id": row["id"],
            "account_id": row["account_id"],
            "recipient_phone": row["recipient_phone"],
            "recipient_name": counterparty_name,
            "description": row["description"],
            "amount": amount,
            "signed_amount": amount if row["direction"] == "INCOMING" else -amount,
            "currency": "KZT",
            "direction": row["direction"],
            "transaction_type": row["transaction_type"],
            "timestamp": row["timestamp"],
            "created_at": row["created_at"],
            "status": row["status"],
            "fraud_probability": row["fraud_probability"],
            "risk_score": row["risk_score"],
            "risk_level": row["risk_level"],
            "decision": row["decision"],
            "factors": factors,
            "failure_reason": row["failure_reason"],
        }
