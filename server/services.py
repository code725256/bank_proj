"""Banking rules, feature engineering and atomic transfer workflow."""

from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from decimal import Decimal, InvalidOperation
from zoneinfo import ZoneInfo
from contextlib import closing
import hashlib
import hmac
import math
import re

from werkzeug.security import check_password_hash

from . import clock
from .config import LOCAL_TIMEZONE, REGISTRATION_BALANCE
from .database import BankRepository, cents_to_money, money_to_cents
from .security_rules import evaluate_block_rules, evaluate_review_rules


TYPICAL_TRANSFER = 20_000.0  # prior for the client's average transfer, ₸
# The bank offers one kind of operation: a transfer to another RBT client.
TRANSACTION_TYPES = {"TRANSFER"}
TRANSACTION_TYPE_ALIASES = {"CARD_TRANSFER": "TRANSFER", "P2P": "TRANSFER"}
ACCOUNT_BLOCKED_MESSAGE = (
    "Счёт заблокирован службой безопасности банка. "
    "Разблокировать его может только администратор."
)
ANTIFRAUD_BLOCK_MESSAGE = (
    "Обнаружена подозрительная активность. Обратитесь в службу безопасности банка."
)
USERNAME_PATTERN = re.compile(r"[A-Za-z0-9_.\-]{3,32}")
# Treasury grants are bank-initiated, so they are not scored by the model.
SYSTEM_FRAUD = {
    "probability": 0.0,
    "score": 0,
    "level": "LOW",
    "decision": "NORMAL",
    "factors": [],
}


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, details=None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.details = details


def parse_bool(value, default=False):
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    normalized = str(value).strip().lower()
    # "1.0" / "0.0" is how pandas and Excel export integer flags.
    if normalized in {"1", "1.0", "true", "yes", "y", "да"}:
        return True
    if normalized in {"0", "0.0", "false", "no", "n", "нет"}:
        return False
    raise ApiError(422, "INVALID_BOOLEAN", f"Некорректное логическое значение: {value}")


def parse_amount(value, field="amount", allow_zero=False):
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ApiError(422, "INVALID_AMOUNT", f"Поле {field} должно быть числом") from exc
    if not amount.is_finite() or amount < 0 or (amount == 0 and not allow_zero):
        raise ApiError(422, "INVALID_AMOUNT", "Сумма должна быть больше нуля")
    if amount > Decimal("1000000000"):
        raise ApiError(422, "INVALID_AMOUNT", "Сумма превышает допустимый максимум")
    return float(amount.quantize(Decimal("0.01")))


def parse_number(value, field, default=0.0, minimum=0.0, maximum=None):
    if value is None or value == "":
        return float(default)
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ApiError(422, "INVALID_FIELD", f"Поле {field} должно быть числом") from exc
    if not math.isfinite(number) or number < minimum or (maximum is not None and number > maximum):
        raise ApiError(422, "INVALID_FIELD", f"Недопустимое значение поля {field}")
    return number


def normalize_phone(value):
    digits = re.sub(r"\D", "", str(value or ""))
    if len(digits) == 10:
        digits = "7" + digits
    if len(digits) != 11 or digits[0] not in {"7", "8"}:
        raise ApiError(422, "INVALID_PHONE", "Введите телефон в формате +7 (___) ___-__-__")
    return "+7" + digits[1:]


def normalize_transaction_type(value):
    transaction_type = str(value or "TRANSFER").strip().upper()
    transaction_type = TRANSACTION_TYPE_ALIASES.get(transaction_type, transaction_type)
    if transaction_type not in TRANSACTION_TYPES:
        raise ApiError(
            422,
            "INVALID_TRANSACTION_TYPE",
            "Доступен только один тип операции — перевод (TRANSFER)",
        )
    return transaction_type


def parse_timestamp(value=None):
    if not value:
        return clock.now()
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ApiError(422, "INVALID_TIMESTAMP", "timestamp должен быть в формате ISO 8601") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=ZoneInfo(LOCAL_TIMEZONE))
    return parsed.astimezone(timezone.utc)


def local_day_bounds(moment=None):
    moment = moment or clock.now()
    zone = ZoneInfo(LOCAL_TIMEZONE)
    local = moment.astimezone(zone)
    start_local = datetime.combine(local.date(), time.min, tzinfo=zone)
    return start_local.astimezone(timezone.utc), (start_local + timedelta(days=1)).astimezone(timezone.utc)


def period_start(period, moment=None):
    """Return (normalized_period, days, utc_start_or_None) for 7/30/90/all."""
    normalized_period = str(period or "30").strip().lower()
    periods = {"7": 7, "30": 30, "90": 90, "all": None}
    if normalized_period not in periods:
        raise ApiError(
            422,
            "INVALID_PERIOD",
            "period должен быть одним из значений: 7, 30, 90, all",
        )
    now = moment or clock.now()
    days = periods[normalized_period]
    if days is None:
        return normalized_period, None, None
    zone = ZoneInfo(LOCAL_TIMEZONE)
    first_date = now.astimezone(zone).date() - timedelta(days=days - 1)
    start = datetime.combine(first_date, time.min, tzinfo=zone).astimezone(timezone.utc)
    return normalized_period, days, start


class BankService:
    def __init__(self, repository: BankRepository, risk_engine):
        self.repository = repository
        self.risk_engine = risk_engine

    def get_account(self, account_id, connection=None, moment=None):
        row = self.repository.account_row(account_id, connection)
        start, end = local_day_bounds(moment)
        spent_cents = self.repository.daily_spent_cents(
            account_id, start.isoformat(), end.isoformat(), connection
        )
        remaining = max(0, int(row["daily_limit_cents"]) - spent_cents)
        return {
            "id": row["id"],
            "account_id": row["id"],
            "public_account_id": row["public_account_id"],
            "client_id": row["client_id"],
            "owner_name": row["owner_name"],
            "username": row["username"],
            "phone": row["phone"],
            "is_active": bool(row["is_active"]),
            "status": "ACTIVE" if row["is_active"] else "BLOCKED",
            # Exact rule texts stay in the admin panel; they would reveal thresholds.
            "blocked_reason": (
                ANTIFRAUD_BLOCK_MESSAGE
                if row["blocked_by"] == "antifraud"
                else row["blocked_reason"]
            ),
            "blocked_by": row["blocked_by"],
            "blocked_at": row["blocked_at"],
            "currency": row["currency"],
            "balance": cents_to_money(row["balance_cents"]),
            "daily_limit": cents_to_money(row["daily_limit_cents"]),
            "daily_spent": cents_to_money(spent_cents),
            "daily_remaining": cents_to_money(remaining),
            "remaining_daily_limit": cents_to_money(remaining),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _wallet_alias(secret: bytes, namespace: str, value: str) -> str:
        digest = hmac.new(
            secret,
            f"{namespace}:{value}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()[:24]
        return "WLT_" + digest.upper()

    @staticmethod
    def _flow_alias(secret: bytes, transaction_id: str) -> str:
        digest = hmac.new(
            secret,
            f"flow:{transaction_id}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()[:20]
        return "TX-" + digest.upper()

    def get_turnover(self, account_id, period="30", moment=None):
        """Aggregate ledger movement without exposing account or recipient PII."""
        now = moment or clock.now()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        now = now.astimezone(timezone.utc)
        normalized_period, days, start = period_start(period, now)
        zone = ZoneInfo(LOCAL_TIMEZONE)
        local_now = now.astimezone(zone)

        with closing(self.repository.connect()) as connection:
            account = self.repository.account_row(account_id, connection)
            secret = self.repository.analytics_secret(connection)
            day_start, day_end = local_day_bounds(now)
            daily_spent_cents = self.repository.daily_spent_cents(
                account_id, day_start.isoformat(), day_end.isoformat(), connection
            )
            rows = self.repository.list_transactions_for_analytics(
                account_id,
                start.isoformat() if start else None,
                now.isoformat(),
                connection,
            )

        summary_cents = {
            "total_incoming": 0,
            "total_outgoing": 0,
            "held_review": 0,
            "blocked_amount": 0,
            "turnover": 0,
            "net_flow": 0,
        }
        status_counts = {"COMPLETED": 0, "REVIEW": 0, "BLOCKED": 0}
        risk_counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "UNASSESSED": 0}

        if rows:
            oldest_date = min(
                parse_timestamp(row["timestamp"]).astimezone(zone).date()
                for row in rows
            )
        else:
            oldest_date = local_now.date()
        daily_start = (
            start.astimezone(zone).date() if start is not None else oldest_date
        )
        daily_cents = {}
        cursor = daily_start
        while cursor <= local_now.date():
            daily_cents[cursor.isoformat()] = {
                "total_incoming": 0,
                "total_outgoing": 0,
                "held_review": 0,
                "blocked_amount": 0,
                "turnover": 0,
                "net_flow": 0,
                "transaction_count": 0,
            }
            cursor += timedelta(days=1)

        own_wallet = str(account["public_account_id"])
        currency = str(account["currency"])
        flows = []
        for row in rows:
            amount_cents = int(row["amount_cents"])
            direction = str(row["direction"]).upper()
            status = str(row["status"]).upper()
            risk_level = str(row["risk_level"] or "UNASSESSED").upper()
            status_counts[status] = status_counts.get(status, 0) + 1
            risk_counts[risk_level] = risk_counts.get(risk_level, 0) + 1

            timestamp = parse_timestamp(row["timestamp"])
            date_key = timestamp.astimezone(zone).date().isoformat()
            day = daily_cents.setdefault(
                date_key,
                {
                    "total_incoming": 0,
                    "total_outgoing": 0,
                    "held_review": 0,
                    "blocked_amount": 0,
                    "turnover": 0,
                    "net_flow": 0,
                    "transaction_count": 0,
                },
            )
            day["transaction_count"] += 1

            if status == "COMPLETED" and direction == "INCOMING":
                summary_cents["total_incoming"] += amount_cents
                day["total_incoming"] += amount_cents
            elif status == "COMPLETED" and direction == "OUTGOING":
                summary_cents["total_outgoing"] += amount_cents
                day["total_outgoing"] += amount_cents
            elif status == "REVIEW":
                summary_cents["held_review"] += amount_cents
                day["held_review"] += amount_cents
            elif status == "BLOCKED":
                summary_cents["blocked_amount"] += amount_cents
                day["blocked_amount"] += amount_cents

            counterparty_source = row["recipient_phone"] or f"unknown:{row['id']}"
            counterparty_wallet = self._wallet_alias(
                secret, "counterparty", str(counterparty_source)
            )
            from_wallet, to_wallet = (
                (counterparty_wallet, own_wallet)
                if direction == "INCOMING"
                else (own_wallet, counterparty_wallet)
            )
            public_transaction_id = self._flow_alias(secret, str(row["id"]))
            flows.append(
                {
                    "transaction_id": public_transaction_id,
                    "flow_id": public_transaction_id,
                    "timestamp": row["timestamp"],
                    "from_wallet": from_wallet,
                    "to_wallet": to_wallet,
                    "direction": direction,
                    "amount": cents_to_money(amount_cents),
                    "settled_amount": (
                        cents_to_money(amount_cents) if status == "COMPLETED" else 0.0
                    ),
                    "currency": currency,
                    "transaction_type": row["transaction_type"],
                    "status": status,
                    "risk_level": risk_level,
                    "risk_score": row["risk_score"],
                }
            )

        summary_cents["turnover"] = (
            summary_cents["total_incoming"] + summary_cents["total_outgoing"]
        )
        summary_cents["net_flow"] = (
            summary_cents["total_incoming"] - summary_cents["total_outgoing"]
        )
        for day in daily_cents.values():
            day["turnover"] = day["total_incoming"] + day["total_outgoing"]
            day["net_flow"] = day["total_incoming"] - day["total_outgoing"]

        money_fields = {
            "total_incoming",
            "total_outgoing",
            "held_review",
            "blocked_amount",
            "turnover",
            "net_flow",
        }
        summary = {
            key: cents_to_money(value) for key, value in summary_cents.items()
        }
        summary["transaction_count"] = len(rows)
        daily = []
        for date_key in sorted(daily_cents):
            source = daily_cents[date_key]
            item = {"date": date_key}
            item.update(
                {
                    key: cents_to_money(value) if key in money_fields else value
                    for key, value in source.items()
                }
            )
            item["incoming"] = item["total_incoming"]
            item["outgoing"] = item["total_outgoing"]
            daily.append(item)

        return {
            "period": normalized_period,
            "period_days": days,
            "currency": currency,
            "generated_at": now.isoformat(),
            "range": {
                "from": start.isoformat() if start else (rows[-1]["timestamp"] if rows else None),
                "to": now.isoformat(),
            },
            "account": {
                "public_account_id": own_wallet,
                "wallet_id": own_wallet,
                "currency": currency,
                "daily_limit": cents_to_money(account["daily_limit_cents"]),
                "daily_spent": cents_to_money(daily_spent_cents),
                "daily_remaining": cents_to_money(
                    max(0, account["daily_limit_cents"] - daily_spent_cents)
                ),
            },
            "summary": summary,
            "status_counts": status_counts,
            "risk_counts": risk_counts,
            "daily": daily,
            "flows": flows,
        }

    def _context_features(self, account_id, payload, connection, timestamp, recipient_phone=None):
        account = self.repository.account_row(account_id, connection)
        timestamp_iso = timestamp.isoformat()
        # Activity an administrator already reviewed (before the last unblock)
        # must not count again, the same way the block rules treat it.
        unblocked = connection.execute(
            """
            SELECT MAX(created_at) AS value FROM account_status_events
            WHERE account_id = ? AND is_active = 1 AND created_at <= ?
            """,
            (account_id, timestamp_iso),
        ).fetchone()["value"]

        def since(delta):
            start = (timestamp - delta).isoformat()
            return max(start, unblocked) if unblocked else start

        one_hour = since(timedelta(hours=1))
        one_day = since(timedelta(hours=24))
        thirty_days = (timestamp - timedelta(days=30)).isoformat()
        ninety_days = (timestamp - timedelta(days=90)).isoformat()
        start_day, end_day = local_day_bounds(timestamp)

        average_row = connection.execute(
            """
            SELECT SUM(amount_cents) AS total, COUNT(*) AS count
            FROM transactions
            WHERE account_id = ? AND direction = 'OUTGOING' AND status = 'COMPLETED'
              AND timestamp >= ? AND timestamp < ?
            """,
            (account_id, ninety_days, timestamp_iso),
        ).fetchone()
        # Cold start: with a short history the average is pulled towards a
        # typical transfer, so two tiny payments do not make every normal
        # amount look "15 times bigger than usual".
        prior_count = 3
        average_amount = cents_to_money(
            (int(average_row["total"] or 0) + money_to_cents(TYPICAL_TRANSFER) * prior_count)
            / (int(average_row["count"] or 0) + prior_count)
        )

        count_row = connection.execute(
            """
            SELECT
                SUM(CASE WHEN timestamp >= ? THEN 1 ELSE 0 END) AS count_1h,
                SUM(CASE WHEN timestamp >= ? THEN 1 ELSE 0 END) AS count_24h,
                SUM(CASE WHEN timestamp >= ? AND status IN ('BLOCKED', 'REJECTED') THEN 1 ELSE 0 END)
                    AS failed_24h
            FROM transactions
            WHERE account_id = ? AND direction = 'OUTGOING' AND timestamp < ?
            """,
            (one_hour, one_day, one_day, account_id, timestamp_iso),
        ).fetchone()
        transactions_1h = int(count_row["count_1h"] or 0)
        transactions_24h = int(count_row["count_24h"] or 0)
        failed_attempts = int(count_row["failed_24h"] or 0)

        daily_before_cents = self.repository.daily_spent_cents(
            account_id, start_day.isoformat(), end_day.isoformat(), connection
        )
        recipient_count = 0
        if recipient_phone:
            recipient_count = int(
                connection.execute(
                    """
                    SELECT COUNT(*) AS value FROM transactions
                    WHERE account_id = ? AND direction = 'OUTGOING' AND status = 'COMPLETED'
                      AND recipient_phone = ? AND timestamp >= ? AND timestamp < ?
                    """,
                    (account_id, recipient_phone, thirty_days, timestamp_iso),
                ).fetchone()["value"]
            )
        device_id = str(payload.get("device_id") or "demo-browser")[:128]
        known_device = connection.execute(
            """
            SELECT 1 FROM transactions
            WHERE account_id = ? AND status = 'COMPLETED' AND device_id = ?
              AND timestamp < ? LIMIT 1
            """,
            (account_id, device_id, timestamp_iso),
        ).fetchone()

        amount = parse_amount(payload.get("amount"))
        normalize_transaction_type(payload.get("transaction_type"))
        local_time = timestamp.astimezone(ZoneInfo(LOCAL_TIMEZONE))
        balance = max(cents_to_money(account["balance_cents"]), 0.01)
        account_created = parse_timestamp(account["created_at"])
        amount_cents = money_to_cents(amount)
        is_new_recipient = recipient_count == 0

        # Scheme features: let the model itself see splitting, transit and
        # collector patterns, not only the explicit rules.
        similar_row = connection.execute(
            """
            SELECT COUNT(*) AS value FROM transactions
            WHERE account_id = ? AND direction = 'OUTGOING' AND transaction_type != 'GRANT'
              AND status IN ('COMPLETED', 'REVIEW') AND timestamp >= ? AND timestamp < ?
              AND amount_cents BETWEEN ? AND ?
            """,
            (account_id, one_day, timestamp_iso, int(amount_cents * 0.8), int(amount_cents * 1.25)),
        ).fetchone()
        flows = connection.execute(
            """
            SELECT
                COALESCE(SUM(CASE WHEN direction = 'INCOMING' AND status = 'COMPLETED'
                                  THEN amount_cents END), 0) AS incoming,
                COALESCE(SUM(CASE WHEN direction = 'OUTGOING' AND status IN ('COMPLETED', 'REVIEW')
                                  THEN amount_cents END), 0) AS outgoing
            FROM transactions
            WHERE account_id = ? AND transaction_type != 'GRANT'
              AND timestamp >= ? AND timestamp < ?
            """,
            (account_id, one_hour, timestamp_iso),
        ).fetchone()
        incoming_1h = int(flows["incoming"])
        forwarded_share = (
            min(5.0, (int(flows["outgoing"]) + amount_cents) / incoming_1h) if incoming_1h else 0.0
        )
        new_recipient_cents = 0
        recipient_senders = 1
        if recipient_phone:
            new_recipient_cents = connection.execute(
                """
                SELECT COALESCE(SUM(t.amount_cents), 0) AS value FROM transactions t
                WHERE t.account_id = ? AND t.direction = 'OUTGOING'
                  AND t.transaction_type != 'GRANT' AND t.status IN ('COMPLETED', 'REVIEW')
                  AND t.timestamp >= ? AND t.timestamp < ?
                  AND NOT EXISTS (
                      SELECT 1 FROM transactions old
                      WHERE old.account_id = t.account_id AND old.direction = 'OUTGOING'
                        AND old.recipient_phone = t.recipient_phone
                        AND old.status = 'COMPLETED' AND old.timestamp < ?
                  )
                """,
                (account_id, one_day, timestamp_iso, one_day),
            ).fetchone()["value"]
            recipient_row = self.repository.find_account(connection, phone=recipient_phone)
            if recipient_row is not None:
                recipient_senders = len(
                    {
                        row["account_id"]
                        for row in connection.execute(
                            """
                            SELECT DISTINCT account_id FROM transactions
                            WHERE counterparty_account_id = ? AND direction = 'OUTGOING'
                              AND transaction_type != 'GRANT'
                              AND status IN ('COMPLETED', 'REVIEW')
                              AND timestamp >= ? AND timestamp < ?
                            """,
                            (recipient_row["id"], one_hour, timestamp_iso),
                        )
                    }
                    | {account_id}
                )
        if is_new_recipient:
            new_recipient_cents += amount_cents

        defaults = {
            "amount": amount,
            "hour": local_time.hour,
            "is_weekend": int(local_time.weekday() >= 5),
            "is_new_recipient": int(is_new_recipient),
            "is_new_device": int(known_device is None),
            "amount_to_avg_ratio": amount / max(average_amount, 1.0),
            "transactions_1h": transactions_1h,
            "transactions_24h": transactions_24h,
            "daily_amount_before": cents_to_money(daily_before_cents),
            "amount_to_balance": amount / balance,
            "recipient_transactions_30d": recipient_count,
            "distance_km": parse_number(payload.get("distance_km"), "distance_km", 0, 0, 20_000),
            "failed_attempts_24h": failed_attempts,
            "account_age_days": max(1, (timestamp - account_created).days),
            "similar_amounts_24h": int(similar_row["value"]),
            "forwarded_share_1h": round(forwarded_share, 4),
            "new_recipient_amount_24h": cents_to_money(new_recipient_cents),
            "recipient_senders_1h": recipient_senders,
        }
        # Analyzer/CSV mode may explicitly supply behavioral context.  Transfer
        # mode passes only server-derived values and therefore cannot spoof it.
        if parse_bool(payload.get("allow_context_override"), False):
            for name in defaults:
                if name in payload and payload[name] not in (None, ""):
                    if name in {"is_new_recipient", "is_new_device", "is_weekend"}:
                        defaults[name] = int(parse_bool(payload[name]))
                    elif name != "amount":
                        defaults[name] = parse_number(payload[name], name, defaults[name], 0)
        return defaults

    def _prepare_analysis(self, account_id, payload, connection, allow_context_override=True):
        if not isinstance(payload, dict):
            raise ApiError(400, "INVALID_JSON", "Ожидался JSON-объект")
        timestamp = parse_timestamp(payload.get("timestamp"))
        recipient = payload.get("recipient_phone")
        if recipient:
            recipient = normalize_phone(recipient)
        safe_payload = dict(payload)
        safe_payload["allow_context_override"] = allow_context_override
        return self._context_features(account_id, safe_payload, connection, timestamp, recipient)

    def analyze(self, account_id, payload, allow_context_override=True):
        with closing(self.repository.connect()) as connection:
            features = self._prepare_analysis(
                account_id, payload, connection, allow_context_override
            )
        fraud = self.risk_engine.analyze(features)
        return fraud, features

    def analyze_many(self, account_id, entries, allow_context_override=True):
        """Prepare many rows against one history snapshot and predict in one model call."""
        prepared = []
        errors = []
        with closing(self.repository.connect()) as connection:
            for token, payload in entries:
                try:
                    features = self._prepare_analysis(
                        account_id, payload, connection, allow_context_override
                    )
                    prepared.append((token, payload, features))
                except ApiError as exc:
                    errors.append((token, exc))
        fraud_results = self.risk_engine.analyze_many(
            [item[2] for item in prepared]
        )
        combined = [
            (token, payload, features, fraud)
            for (token, payload, features), fraud in zip(prepared, fraud_results)
        ]
        return combined, errors

    def transfer(self, account_id, payload, idempotency_key):
        """Move money between two RBT clients. Money never leaves the bank."""
        if not isinstance(payload, dict):
            raise ApiError(400, "INVALID_JSON", "Ожидался JSON-объект")
        amount = parse_amount(payload.get("amount"))
        recipient_phone = normalize_phone(payload.get("recipient_phone"))
        transaction_type = normalize_transaction_type(payload.get("transaction_type"))
        key = str(idempotency_key or payload.get("idempotency_key") or "").strip()
        if not key:
            raise ApiError(400, "IDEMPOTENCY_KEY_REQUIRED", "Передайте заголовок Idempotency-Key")
        if len(key) > 128:
            raise ApiError(422, "INVALID_IDEMPOTENCY_KEY", "Idempotency-Key слишком длинный")

        now = clock.now()
        now_iso = now.isoformat()
        connection = self.repository.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            duplicate = self.repository.find_by_idempotency(account_id, key, connection)
            if duplicate is not None:
                transaction = self.repository.serialize_transaction(duplicate)
                account = self.get_account(account_id, connection, now)
                connection.commit()
                return transaction, account, self._fraud_from_transaction(transaction), True

            sender = self.repository.account_row(account_id, connection)
            if not sender["is_active"]:
                raise ApiError(
                    403,
                    "ACCOUNT_BLOCKED",
                    ACCOUNT_BLOCKED_MESSAGE,
                    {"blocked_reason": sender["blocked_reason"]},
                )
            recipient = self.repository.find_account(connection, phone=recipient_phone)
            if recipient is None:
                raise ApiError(
                    404,
                    "RECIPIENT_NOT_FOUND",
                    "Получатель с таким номером не является клиентом RBT",
                )
            if recipient["id"] == sender["id"]:
                raise ApiError(422, "SELF_TRANSFER", "Нельзя перевести деньги самому себе")
            if not recipient["is_active"]:
                raise ApiError(409, "RECIPIENT_BLOCKED", "Счёт получателя заблокирован")

            amount_cents = money_to_cents(amount)
            start_day, end_day = local_day_bounds(now)
            spent_cents = self.repository.daily_spent_cents(
                account_id, start_day.isoformat(), end_day.isoformat(), connection
            )
            if amount_cents > sender["balance_cents"]:
                raise ApiError(409, "INSUFFICIENT_FUNDS", "Недостаточно средств на счёте")
            if spent_cents + amount_cents > sender["daily_limit_cents"]:
                remaining = max(0, sender["daily_limit_cents"] - spent_cents)
                raise ApiError(
                    409,
                    "DAILY_LIMIT_EXCEEDED",
                    "Превышен суточный лимит переводов",
                    {"daily_remaining": cents_to_money(remaining)},
                )

            clean_payload = {
                "amount": amount,
                "transaction_type": transaction_type,
                "device_id": str(payload.get("device_id") or "demo-browser")[:128],
                "distance_km": payload.get("distance_km", 0),
                "allow_context_override": False,
            }
            features = self._context_features(
                account_id, clean_payload, connection, now, recipient_phone
            )
            fraud = self.risk_engine.analyze(features)
            status = {"LOW": "COMPLETED", "MEDIUM": "REVIEW", "HIGH": "BLOCKED"}[
                fraud["level"]
            ]
            # Money-splitting and mule patterns hold the transfer for an admin.
            review_rules = evaluate_review_rules(
                connection, account_id, recipient["id"], now, amount_cents
            )
            if review_rules:
                if status == "COMPLETED":
                    status = "REVIEW"
                    fraud = {**fraud, "decision": "REVIEW REQUIRED"}
                fraud = {**fraud, "factors": review_rules + list(fraud.get("factors") or [])}
            # Behaviour rules over recent history may freeze the whole account.
            # The current attempt is then recorded as BLOCKED and moves no money.
            block_rules = evaluate_block_rules(
                connection, account_id, now, recipient_phone, fraud["level"],
                escalated=bool(review_rules),
            )
            if block_rules:
                status = "BLOCKED"
                fraud = {
                    **fraud,
                    "decision": "ACCOUNT BLOCKED",
                    "factors": block_rules + list(fraud.get("factors") or []),
                }
            try:
                tx_id = self.repository.post_transfer(
                    connection,
                    sender_id=account_id,
                    recipient_id=recipient["id"],
                    amount_cents=amount_cents,
                    transaction_type=transaction_type,
                    timestamp=now_iso,
                    status=status,
                    fraud=fraud,
                    idempotency_key=key,
                    device_id=clean_payload["device_id"],
                    distance_km=features["distance_km"],
                )
            except ValueError as exc:
                raise ApiError(409, "INSUFFICIENT_FUNDS", "Недостаточно средств на счёте") from exc
            if block_rules:
                self.repository.set_account_status(
                    connection,
                    account_id,
                    False,
                    reason="; ".join(rule["text"] for rule in block_rules),
                    actor="antifraud",
                    transaction_id=tx_id,
                    moment=now,
                )
            transaction = self.repository.serialize_transaction(
                self.repository.transaction_with_counterparty(tx_id, connection)
            )
            account = self.get_account(account_id, connection, now)
            connection.commit()
            fraud["account_blocked"] = bool(block_rules)
            return transaction, account, fraud, False
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def register(self, payload):
        """Open a client account funded from the treasury, never from thin air."""
        if not isinstance(payload, dict):
            raise ApiError(400, "INVALID_JSON", "Ожидался JSON-объект")
        owner_name = " ".join(str(payload.get("owner_name") or "").split())
        username = str(payload.get("username") or "").strip()
        password = str(payload.get("password") or "")
        if not 1 <= len(owner_name) <= 80:
            raise ApiError(422, "INVALID_NAME", "Укажите имя клиента (до 80 символов)")
        if not USERNAME_PATTERN.fullmatch(username):
            raise ApiError(
                422,
                "INVALID_USERNAME",
                "Логин: 3–32 символа, латинские буквы, цифры, точка, дефис или _",
            )
        if not 8 <= len(password) <= 128:
            raise ApiError(422, "WEAK_PASSWORD", "Пароль должен содержать от 8 до 128 символов")
        phone = normalize_phone(payload.get("phone"))

        now = clock.now()
        connection = self.repository.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            if self.repository.find_account(connection, username=username):
                raise ApiError(409, "USERNAME_TAKEN", "Такой логин уже занят")
            if self.repository.find_account(connection, phone=phone):
                raise ApiError(409, "PHONE_TAKEN", "Этот номер телефона уже зарегистрирован")
            account_id = self.repository.create_client(
                connection,
                owner_name=owner_name,
                username=username,
                password=password,
                phone=phone,
                created_at=now,
            )
            # The starting balance is paid out of the limited treasury. When the
            # treasury is empty the account still opens, just with zero money.
            treasury = self.repository.treasury_row(connection)
            bonus_cents = min(
                money_to_cents(REGISTRATION_BALANCE), int(treasury["balance_cents"])
            )
            if bonus_cents > 0:
                self.repository.post_transfer(
                    connection,
                    sender_id=treasury["id"],
                    recipient_id=account_id,
                    amount_cents=bonus_cents,
                    transaction_type="GRANT",
                    timestamp=now.isoformat(),
                    status="COMPLETED",
                    description="Стартовый баланс",
                    fraud=SYSTEM_FRAUD,
                )
            account = self.get_account(account_id, connection, now)
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        account["starting_bonus"] = cents_to_money(bonus_cents)
        return account

    def authenticate(self, username, password):
        with closing(self.repository.connect()) as connection:
            row = self.repository.find_account(
                connection, username=str(username or "").strip()
            )
        if row is None or not check_password_hash(row["password_hash"] or "", str(password or "")):
            raise ApiError(401, "INVALID_CREDENTIALS", "Неверный логин или пароль")
        return int(row["id"])

    @staticmethod
    def _fraud_from_transaction(transaction):
        probability = float(transaction.get("fraud_probability") or 0)
        return {
            "probability": probability,
            "percentage": round(probability * 100, 2),
            "score": transaction.get("risk_score"),
            "level": transaction.get("risk_level"),
            "decision": transaction.get("decision"),
            "factors": transaction.get("factors", []),
        }
