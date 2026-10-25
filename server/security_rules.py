"""Rules that freeze a whole client account when behaviour looks like fraud.

The behaviour model scores one operation at a time and rarely reaches HIGH on
real server-derived features, so it is combined with explicit rules that look
at the client's recent history. Any triggered block rule freezes the account;
only an administrator can unblock it. Review rules (money splitting, collector
and transit accounts) hold the transfer until an administrator decides.
"""

from __future__ import annotations

from datetime import timedelta

from . import config
from .database import cents_to_money, money_to_cents


def _factor(code, text, value):
    return {
        "feature": f"rule:{code}",
        "label": text,
        "value": value,
        "impact": 0.0,
        "direction": "increases_risk",
        "text": text,
        "rule": code,
    }


def _last_unblock(connection, account_id):
    # History before the last admin unblock was already reviewed by a person,
    # so it must not trigger the rules again right away.
    return connection.execute(
        """
        SELECT MAX(created_at) AS value FROM account_status_events
        WHERE account_id = ? AND is_active = 1
        """,
        (account_id,),
    ).fetchone()["value"]


def _money(cents):
    return f"{cents_to_money(cents):,.0f}".replace(",", " ")


def evaluate_review_rules(connection, account_id, recipient_id, now, amount_cents):
    """Rules against splitting money into parts and passing it through mules.

    A triggered rule holds the current transfer for manual review instead of
    freezing the account: the sender may be a victim, and the admin decides.
    Counts include the current attempt, which is not yet in the ledger.
    """
    triggered = []
    now_iso = now.isoformat()
    unblocked = _last_unblock(connection, account_id)

    def since(delta):
        start = (now - delta).isoformat()
        return max(start, unblocked) if unblocked else start

    # 1. Structuring: several parts, each below the threshold, adding up above it.
    threshold = money_to_cents(config.STRUCTURING_THRESHOLD)
    smallest = int(threshold * config.STRUCTURING_MIN_PART_SHARE)
    parts = [
        int(row["amount_cents"])
        for row in connection.execute(
            """
            SELECT amount_cents FROM transactions
            WHERE account_id = ? AND direction = 'OUTGOING'
              AND transaction_type != 'GRANT' AND status IN ('COMPLETED', 'REVIEW')
              AND timestamp >= ? AND timestamp < ?
            """,
            (account_id, since(timedelta(hours=config.STRUCTURING_WINDOW_HOURS)), now_iso),
        )
    ] + [amount_cents]
    parts = [value for value in parts if smallest <= value < threshold]
    if len(parts) >= config.STRUCTURING_MIN_PARTS and sum(parts) >= threshold:
        similar = " (почти одинаковые суммы)" if max(parts) <= min(parts) * 1.15 else ""
        triggered.append(
            _factor(
                "STRUCTURING",
                f"Дробление суммы: {len(parts)} частей по {_money(min(parts))}–"
                f"{_money(max(parts))} ₸, вместе {_money(sum(parts))} ₸ при пороге "
                f"{_money(threshold)} ₸ за {config.STRUCTURING_WINDOW_HOURS} ч{similar}",
                len(parts),
            )
        )

    # 2. New recipient: a large first transfer, or too much sent to new people
    #    in a day. Typical for "move your money to a safe account" scams.
    known = connection.execute(
        """
        SELECT 1 FROM transactions
        WHERE account_id = ? AND counterparty_account_id = ? AND direction = 'OUTGOING'
          AND status = 'COMPLETED' AND timestamp < ? LIMIT 1
        """,
        (account_id, recipient_id, now_iso),
    ).fetchone()
    if known is None:
        day_ago = (now - timedelta(hours=24)).isoformat()
        # Money sent today to recipients this client had never paid before today.
        sent_to_new = connection.execute(
            """
            SELECT COALESCE(SUM(t.amount_cents), 0) AS value
            FROM transactions t
            WHERE t.account_id = ? AND t.direction = 'OUTGOING'
              AND t.transaction_type != 'GRANT' AND t.status IN ('COMPLETED', 'REVIEW')
              AND t.timestamp >= ? AND t.timestamp < ?
              AND NOT EXISTS (
                  SELECT 1 FROM transactions old
                  WHERE old.account_id = t.account_id
                    AND old.counterparty_account_id = t.counterparty_account_id
                    AND old.direction = 'OUTGOING' AND old.status = 'COMPLETED'
                    AND old.timestamp < ?
              )
            """,
            (account_id, day_ago, now_iso, day_ago),
        ).fetchone()["value"] + amount_cents
        hold = money_to_cents(config.NEW_RECIPIENT_HOLD_AMOUNT)
        daily = money_to_cents(config.NEW_RECIPIENT_DAILY_LIMIT)
        if amount_cents >= hold:
            triggered.append(
                _factor(
                    "NEW_RECIPIENT",
                    f"Первый перевод новому получателю на {_money(amount_cents)} ₸ "
                    f"(от {_money(hold)} ₸ — проверка банком)",
                    cents_to_money(amount_cents),
                )
            )
        elif int(sent_to_new) >= daily:
            triggered.append(
                _factor(
                    "NEW_RECIPIENT",
                    f"За сутки новым получателям отправлено {_money(sent_to_new)} ₸ "
                    f"(лимит без проверки {_money(daily)} ₸)",
                    cents_to_money(sent_to_new),
                )
            )

    # 3. Fan-in: one recipient collects money from many different senders.
    senders = {
        row["account_id"]
        for row in connection.execute(
            """
            SELECT DISTINCT account_id FROM transactions
            WHERE counterparty_account_id = ? AND direction = 'OUTGOING'
              AND transaction_type != 'GRANT' AND status IN ('COMPLETED', 'REVIEW')
              AND timestamp >= ? AND timestamp < ?
            """,
            (recipient_id, (now - timedelta(minutes=config.FAN_IN_MINUTES)).isoformat(), now_iso),
        )
    }
    senders.add(account_id)
    if len(senders) >= config.FAN_IN_SENDERS:
        triggered.append(
            _factor(
                "FAN_IN",
                f"Получатель собирает деньги от многих отправителей: {len(senders)} за "
                f"{config.FAN_IN_MINUTES} мин",
                len(senders),
            )
        )

    # 4. Pass-through: money arrives and almost all of it leaves right away.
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
        (account_id, since(timedelta(minutes=config.PASS_THROUGH_MINUTES)), now_iso),
    ).fetchone()
    incoming = int(flows["incoming"])
    outgoing = int(flows["outgoing"]) + amount_cents
    if (
        incoming >= money_to_cents(config.PASS_THROUGH_MIN_AMOUNT)
        and outgoing >= incoming * config.PASS_THROUGH_SHARE
    ):
        triggered.append(
            _factor(
                "PASS_THROUGH",
                f"Транзит: получено {_money(incoming)} ₸ и сразу отправлено дальше "
                f"{_money(outgoing)} ₸ за {config.PASS_THROUGH_MINUTES} мин",
                round(outgoing / incoming, 2),
            )
        )
    return triggered


def evaluate_block_rules(connection, account_id, now, recipient_phone, fraud_level,
                         escalated=False):
    """Return the rules that freeze the account for the operation attempted now.

    Counts include the current attempt, which is not yet in the ledger.
    ``escalated`` marks an attempt that the review rules already hold.
    """
    if not config.AUTO_BLOCK_ENABLED:
        return []
    triggered = []
    now_iso = now.isoformat()
    unblocked = _last_unblock(connection, account_id)

    def since(delta):
        start = (now - delta).isoformat()
        return max(start, unblocked) if unblocked else start

    if fraud_level == "HIGH":
        triggered.append(
            _factor(
                "MODEL_HIGH_RISK",
                "Антифрод-модель оценила операцию как мошенническую",
                None,
            )
        )

    day_ago = since(timedelta(hours=24))
    suspicious = connection.execute(
        """
        SELECT COUNT(*) AS value FROM transactions
        WHERE account_id = ? AND direction = 'OUTGOING'
          AND status IN ('REVIEW', 'BLOCKED') AND timestamp >= ? AND timestamp < ?
        """,
        (account_id, day_ago, now_iso),
    ).fetchone()["value"]
    suspicious += 1 if fraud_level in {"MEDIUM", "HIGH"} or escalated else 0
    if fraud_level != "HIGH" and suspicious >= config.AUTO_BLOCK_SUSPICIOUS_24H:
        triggered.append(
            _factor(
                "REPEATED_SUSPICIOUS",
                f"Подозрительных операций за сутки: {suspicious}",
                suspicious,
            )
        )

    velocity_since = since(timedelta(minutes=config.AUTO_BLOCK_VELOCITY_MINUTES))
    recent = connection.execute(
        """
        SELECT COUNT(*) AS value FROM transactions
        WHERE account_id = ? AND direction = 'OUTGOING'
          AND transaction_type != 'GRANT' AND timestamp >= ? AND timestamp < ?
        """,
        (account_id, velocity_since, now_iso),
    ).fetchone()["value"] + 1
    if recent >= config.AUTO_BLOCK_VELOCITY_COUNT:
        triggered.append(
            _factor(
                "VELOCITY",
                f"Слишком много переводов подряд: {recent} за "
                f"{config.AUTO_BLOCK_VELOCITY_MINUTES} мин",
                recent,
            )
        )

    fanout_since = since(timedelta(minutes=config.AUTO_BLOCK_FANOUT_MINUTES))
    recipients = {
        row["recipient_phone"]
        for row in connection.execute(
            """
            SELECT DISTINCT recipient_phone FROM transactions
            WHERE account_id = ? AND direction = 'OUTGOING'
              AND transaction_type != 'GRANT' AND timestamp >= ? AND timestamp < ?
            """,
            (account_id, fanout_since, now_iso),
        )
    }
    recipients.add(recipient_phone)
    if len(recipients) >= config.AUTO_BLOCK_FANOUT_RECIPIENTS:
        triggered.append(
            _factor(
                "FAN_OUT",
                f"Деньги рассылаются многим получателям: {len(recipients)} за "
                f"{config.AUTO_BLOCK_FANOUT_MINUTES} мин",
                len(recipients),
            )
        )
    return triggered
