"""Administrator operations: accounts, limits and the bank's money supply."""

from __future__ import annotations

from contextlib import closing

from werkzeug.security import check_password_hash

from . import clock
from .config import MAX_DAILY_LIMIT, MAX_SUPPLY_OPERATION, MIN_DAILY_LIMIT
from .database import BankRepository, cents_to_money, money_to_cents
from .services import ApiError, local_day_bounds, parse_amount, parse_bool, period_start


RISK_RANK = {1: "LOW", 2: "MEDIUM", 3: "HIGH"}
STATS_SQL = """
    SELECT account_id,
        SUM(CASE WHEN status = 'COMPLETED' AND direction = 'INCOMING'
                 THEN amount_cents ELSE 0 END) AS incoming,
        SUM(CASE WHEN status = 'COMPLETED' AND direction = 'OUTGOING'
                 THEN amount_cents ELSE 0 END) AS outgoing,
        COUNT(*) AS transaction_count,
        MAX(CASE WHEN direction = 'OUTGOING' AND transaction_type != 'GRANT' THEN
                CASE risk_level WHEN 'HIGH' THEN 3 WHEN 'MEDIUM' THEN 2
                                WHEN 'LOW' THEN 1 ELSE 0 END
            ELSE 0 END) AS risk_rank
    FROM transactions
    WHERE timestamp >= ?
    GROUP BY account_id
"""


class AdminService:
    def __init__(self, repository: BankRepository):
        self.repository = repository

    # ------------------------------------------------------------------ auth
    def authenticate(self, username, password):
        with closing(self.repository.connect()) as connection:
            row = connection.execute(
                "SELECT * FROM admins WHERE username = ?", (str(username or "").strip(),)
            ).fetchone()
        if row is None or not check_password_hash(row["password_hash"], str(password or "")):
            raise ApiError(401, "INVALID_CREDENTIALS", "Неверный логин или пароль")
        return self._serialize_admin(row)

    def get_admin(self, admin_id):
        with closing(self.repository.connect()) as connection:
            row = connection.execute("SELECT * FROM admins WHERE id = ?", (admin_id,)).fetchone()
        if row is None:
            raise ApiError(401, "INVALID_TOKEN", "Администратор не найден")
        return self._serialize_admin(row)

    @staticmethod
    def _serialize_admin(row):
        return {
            "id": row["id"],
            "username": row["username"],
            "display_name": row["display_name"],
        }

    # ----------------------------------------------------------------- users
    def _stats(self, connection, start):
        since = start.isoformat() if start else ""
        return {
            row["account_id"]: row for row in connection.execute(STATS_SQL, (since,))
        }

    def _serialize_user(self, row, stats, spent_today_cents):
        incoming = int(stats["incoming"]) if stats else 0
        outgoing = int(stats["outgoing"]) if stats else 0
        remaining = max(0, int(row["daily_limit_cents"]) - spent_today_cents)
        return {
            "public_account_id": row["public_account_id"],
            "status": "ACTIVE" if row["is_active"] else "BLOCKED",
            "is_active": bool(row["is_active"]),
            "blocked_reason": row["blocked_reason"],
            "blocked_by": row["blocked_by"],
            "blocked_at": row["blocked_at"],
            "currency": row["currency"],
            "balance": cents_to_money(row["balance_cents"]),
            "daily_limit": cents_to_money(row["daily_limit_cents"]),
            "daily_spent": cents_to_money(spent_today_cents),
            "daily_remaining": cents_to_money(remaining),
            "total_incoming": cents_to_money(incoming),
            "total_outgoing": cents_to_money(outgoing),
            "turnover": cents_to_money(incoming + outgoing),
            "net_flow": cents_to_money(incoming - outgoing),
            "transaction_count": int(stats["transaction_count"]) if stats else 0,
            "risk_level": RISK_RANK.get(int(stats["risk_rank"] or 0), "UNKNOWN")
            if stats else "UNKNOWN",
            "created_at": row["created_at"],
        }

    def _spent_today(self, connection):
        start, end = local_day_bounds()
        return {
            row["account_id"]: int(row["value"])
            for row in connection.execute(
                """
                SELECT account_id, SUM(amount_cents) AS value FROM transactions
                WHERE direction = 'OUTGOING' AND status = 'COMPLETED'
                  AND timestamp >= ? AND timestamp < ?
                GROUP BY account_id
                """,
                (start.isoformat(), end.isoformat()),
            )
        }

    def list_users(self, period="30", query=""):
        _, _, start = period_start(period)
        query = str(query or "").strip().upper()
        with closing(self.repository.connect()) as connection:
            sql = "SELECT * FROM accounts WHERE role = 'CLIENT'"
            params = []
            if query:
                sql += " AND public_account_id LIKE ?"
                params.append(f"%{query}%")
            rows = connection.execute(sql + " ORDER BY created_at DESC", params).fetchall()
            stats = self._stats(connection, start)
            spent = self._spent_today(connection)
        users = [
            self._serialize_user(row, stats.get(row["id"]), spent.get(row["id"], 0))
            for row in rows
        ]
        return {"users": users, "total": len(users)}

    def _client_by_public_id(self, connection, public_id):
        row = self.repository.find_account(connection, public_id=str(public_id or ""))
        if row is None:
            raise ApiError(404, "ACCOUNT_NOT_FOUND", "Счёт не найден")
        return row

    def get_user(self, public_id, period="30"):
        _, _, start = period_start(period)
        with closing(self.repository.connect()) as connection:
            row = self._client_by_public_id(connection, public_id)
            stats = self._stats(connection, start).get(row["id"])
            spent = self._spent_today(connection).get(row["id"], 0)
            events = self.repository.list_status_events(row["id"], 10, connection)
        user = self._serialize_user(row, stats, spent)
        user["status_history"] = [
            {
                "is_active": bool(event["is_active"]),
                "reason": event["reason"],
                "actor": event["actor"],
                "created_at": event["created_at"],
            }
            for event in events
        ]
        return user

    def set_limit(self, public_id, value):
        limit = parse_amount(value, "daily_limit", allow_zero=True)
        if not MIN_DAILY_LIMIT <= limit <= MAX_DAILY_LIMIT:
            raise ApiError(
                422,
                "INVALID_LIMIT",
                f"Суточный лимит должен быть от {MIN_DAILY_LIMIT:g} до {MAX_DAILY_LIMIT:g} ₸",
            )
        with closing(self.repository.connect()) as connection:
            row = self._client_by_public_id(connection, public_id)
            connection.execute(
                "UPDATE accounts SET daily_limit_cents = ?, updated_at = ? WHERE id = ?",
                (money_to_cents(limit), clock.now().isoformat(), row["id"]),
            )
            connection.commit()
        return self.get_user(public_id)

    def set_status(self, public_id, is_active, actor, reason=None):
        """Only this admin action can lift a block set by the antifraud rules."""
        active = parse_bool(is_active)
        reason = str(reason or "").strip()[:200] or (
            "Разблокирован администратором" if active else "Заблокирован администратором"
        )
        with closing(self.repository.connect()) as connection:
            row = self._client_by_public_id(connection, public_id)
            self.repository.set_account_status(
                connection, row["id"], active, reason=reason, actor=actor
            )
            connection.commit()
        return self.get_user(public_id)

    # --------------------------------------------------------------- summary
    def summary(self, period="30"):
        normalized, days, start = period_start(period)
        since = start.isoformat() if start else ""
        with closing(self.repository.connect()) as connection:
            users = connection.execute(
                """
                SELECT COUNT(*) AS total, COALESCE(SUM(is_active), 0) AS active,
                       COALESCE(SUM(CASE WHEN is_active = 0 AND blocked_by = 'antifraud'
                                         THEN 1 ELSE 0 END), 0) AS antifraud_blocked,
                       COALESCE(SUM(balance_cents), 0) AS balance
                FROM accounts WHERE role = 'CLIENT'
                """
            ).fetchone()
            money = connection.execute(
                """
                SELECT
                    SUM(CASE WHEN t.status = 'COMPLETED' AND t.direction = 'INCOMING'
                             THEN t.amount_cents ELSE 0 END) AS incoming,
                    SUM(CASE WHEN t.status = 'COMPLETED' AND t.direction = 'OUTGOING'
                             THEN t.amount_cents ELSE 0 END) AS outgoing,
                    SUM(CASE WHEN t.direction = 'OUTGOING' THEN 1 ELSE 0 END) AS operations
                FROM transactions t JOIN accounts a ON a.id = t.account_id
                WHERE a.role = 'CLIENT' AND t.timestamp >= ?
                """,
                (since,),
            ).fetchone()
            risks = {
                row["risk_level"]: int(row["value"])
                for row in connection.execute(
                    """
                    SELECT t.risk_level, COUNT(*) AS value
                    FROM transactions t JOIN accounts a ON a.id = t.account_id
                    WHERE a.role = 'CLIENT' AND t.direction = 'OUTGOING'
                      AND t.transaction_type != 'GRANT' AND t.timestamp >= ?
                    GROUP BY t.risk_level
                    """,
                    (since,),
                )
            }
        incoming = int(money["incoming"] or 0)
        outgoing = int(money["outgoing"] or 0)
        total = int(users["total"])
        active = int(users["active"])
        return {
            "period": normalized,
            "period_days": days,
            "currency": "KZT",
            "total_users": total,
            "active_users": active,
            "blocked_users": total - active,
            "antifraud_blocked_users": int(users["antifraud_blocked"]),
            "total_balance": cents_to_money(users["balance"]),
            "total_incoming": cents_to_money(incoming),
            "total_outgoing": cents_to_money(outgoing),
            "turnover": cents_to_money(incoming + outgoing),
            "net_flow": cents_to_money(incoming - outgoing),
            "transaction_count": int(money["operations"] or 0),
            "risk_counts": {
                "LOW": risks.get("LOW", 0),
                "MEDIUM": risks.get("MEDIUM", 0),
                "HIGH": risks.get("HIGH", 0),
            },
            "money_supply": self.money_supply(include_history=False),
        }

    # ---------------------------------------------------------- money supply
    def money_supply(self, include_history=True):
        """Where every tenge of the limited supply is right now, plus audit checks."""
        with closing(self.repository.connect()) as connection:
            total = self.repository.supply_total_cents(connection)
            treasury = self.repository.treasury_row(connection)
            clients = connection.execute(
                """
                SELECT COUNT(*) AS accounts, COALESCE(SUM(balance_cents), 0) AS balance,
                       COALESCE(MAX(balance_cents), 0) AS largest
                FROM accounts WHERE role = 'CLIENT'
                """
            ).fetchone()
            held = connection.execute(
                """
                SELECT COALESCE(SUM(amount_cents), 0) AS value FROM transactions
                WHERE direction = 'OUTGOING' AND status = 'REVIEW'
                """
            ).fetchone()["value"]
            mismatched = self._reconcile(connection)
            history = {}
            if include_history:
                history["events"] = [
                    {
                        "id": row["id"],
                        "kind": row["kind"],
                        "amount": cents_to_money(row["amount_cents"]),
                        "total_after": cents_to_money(row["total_after_cents"]),
                        "actor": row["actor"],
                        "note": row["note"],
                        "created_at": row["created_at"],
                    }
                    for row in self.repository.list_supply_events(20, connection)
                ]
                history["grants"] = [
                    {
                        "id": row["id"],
                        "to_account": row["public_account_id"],
                        "amount": cents_to_money(row["amount_cents"]),
                        "description": row["description"],
                        "timestamp": row["timestamp"],
                    }
                    for row in connection.execute(
                        """
                        SELECT t.id, t.amount_cents, t.description, t.timestamp,
                               a.public_account_id
                        FROM transactions t
                        JOIN accounts a ON a.id = t.counterparty_account_id
                        WHERE t.account_id = ? AND t.direction = 'OUTGOING'
                        ORDER BY t.timestamp DESC LIMIT 20
                        """,
                        (treasury["id"],),
                    )
                ]
        treasury_cents = int(treasury["balance_cents"])
        circulating = int(clients["balance"])
        return {
            "currency": "KZT",
            "total_supply": cents_to_money(total),
            "treasury_balance": cents_to_money(treasury_cents),
            "in_circulation": cents_to_money(circulating),
            "held_in_review": cents_to_money(held),
            "client_accounts": int(clients["accounts"]),
            "largest_client_balance": cents_to_money(clients["largest"]),
            "circulation_percent": round(circulating / total * 100, 2) if total else 0.0,
            "invariant_ok": treasury_cents + circulating == total,
            "discrepancy": cents_to_money(total - treasury_cents - circulating),
            "ledger_ok": not mismatched,
            "mismatched_accounts": mismatched,
            **history,
        }

    @staticmethod
    def _reconcile(connection):
        """Accounts whose balance differs from the sum of their ledger rows."""
        rows = connection.execute(
            """
            SELECT a.public_account_id, a.role, a.balance_cents,
                COALESCE((SELECT SUM(CASE WHEN direction = 'INCOMING' THEN amount_cents
                                          ELSE -amount_cents END)
                          FROM transactions t
                          WHERE t.account_id = a.id AND t.status = 'COMPLETED'), 0)
                AS ledger_cents
            FROM accounts a
            """
        ).fetchall()
        supply = connection.execute(
            """
            SELECT COALESCE(SUM(CASE WHEN kind = 'ISSUE' THEN amount_cents
                                     ELSE -amount_cents END), 0) AS value
            FROM money_supply_events
            """
        ).fetchone()["value"]
        mismatched = []
        for row in rows:
            expected = int(row["ledger_cents"]) + (int(supply) if row["role"] == "TREASURY" else 0)
            if expected != int(row["balance_cents"]):
                mismatched.append(row["public_account_id"])
        return mismatched

    def change_supply(self, payload, actor):
        if not isinstance(payload, dict):
            raise ApiError(400, "INVALID_JSON", "Ожидался JSON-объект")
        kind = str(payload.get("kind") or "").upper()
        if kind not in {"ISSUE", "WITHDRAW"}:
            raise ApiError(422, "INVALID_KIND", "kind должен быть ISSUE или WITHDRAW")
        amount = parse_amount(payload.get("amount"))
        if amount > MAX_SUPPLY_OPERATION:
            raise ApiError(422, "INVALID_AMOUNT", "Слишком большая сумма за одну операцию")
        note = str(payload.get("note") or "").strip()[:200] or None
        connection = self.repository.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            try:
                self.repository.change_supply(
                    connection, kind, money_to_cents(amount), actor=actor, note=note
                )
            except ValueError as exc:
                raise ApiError(
                    409,
                    "TREASURY_TOO_LOW",
                    "В казне нет столько свободных денег: изъять можно только нераспределённый остаток",
                ) from exc
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        return self.money_supply()

    def grant(self, public_id, payload):
        """Pay money from the treasury to a client. Fails when the treasury is empty."""
        if not isinstance(payload, dict):
            raise ApiError(400, "INVALID_JSON", "Ожидался JSON-объект")
        amount = parse_amount(payload.get("amount"))
        note = str(payload.get("note") or "").strip()[:120] or "Начисление от банка"
        now = clock.now().isoformat()
        connection = self.repository.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            client = self._client_by_public_id(connection, public_id)
            treasury = self.repository.treasury_row(connection)
            if money_to_cents(amount) > int(treasury["balance_cents"]):
                raise ApiError(
                    409,
                    "TREASURY_TOO_LOW",
                    "Лимит денег банка исчерпан: в казне "
                    f"{cents_to_money(treasury['balance_cents']):,.2f} ₸".replace(",", " "),
                )
            self.repository.post_transfer(
                connection,
                sender_id=treasury["id"],
                recipient_id=client["id"],
                amount_cents=money_to_cents(amount),
                transaction_type="GRANT",
                timestamp=now,
                status="COMPLETED",
                description=note,
                fraud={"probability": 0.0, "score": 0, "level": "LOW",
                       "decision": "NORMAL", "factors": []},
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        return self.get_user(public_id)
