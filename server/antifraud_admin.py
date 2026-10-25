"""Antifraud workbench of the admin panel.

Everything that exposes the model's reasoning lives here and is reachable only
through the administrator API: the manual Transaction Analyzer, CSV batch
scoring, model metrics, the manual review queue and the money-splitting /
money-mule scheme report. Clients only see the outcome of their transfer.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from threading import Lock
from zoneinfo import ZoneInfo
import csv
import io
import json

from . import clock, config
from .database import BankRepository, cents_to_money
from .services import (
    ApiError,
    BankService,
    normalize_transaction_type,
    parse_amount,
    parse_bool,
    parse_number,
    parse_timestamp,
    period_start,
)


BATCH_SAMPLE_CSV = (
    "transaction_id,amount,timestamp,transaction_type,recipient_phone,"
    "is_new_recipient,is_new_device,distance_km,failed_attempts_24h,"
    "transactions_1h,amount_to_avg_ratio\n"
    "normal-001,5000,2026-09-29T14:30:00+05:00,TRANSFER,+77001234567,0,0,3,0,0,0.8\n"
    "suspicious-001,850000,2026-09-29T02:43:00+05:00,TRANSFER,+77007777777,1,1,1800,3,7,18\n"
)
DEFAULT_AVERAGE_AMOUNT = 20_000.0
FLAG_WEIGHTS = {
    "STRUCTURING": 35,
    "PASS_THROUGH": 30,
    "FAN_IN": 25,
    "FAN_OUT": 25,
    "CHAIN": 20,
    "REPEATED_HOLDS": 15,
    "SHARED_DEVICE": 20,
    "NEW_ACCOUNT": 10,
}
FLAG_TITLES = {
    "STRUCTURING": "Дробление",
    "PASS_THROUGH": "Транзит",
    "FAN_IN": "Сбор средств",
    "FAN_OUT": "Рассылка",
    "CHAIN": "Цепочка",
    "REPEATED_HOLDS": "Повторные задержки",
    "SHARED_DEVICE": "Общее устройство",
    "NEW_ACCOUNT": "Новый счёт",
}


class LazyRiskEngine:
    """Load the model on the first antifraud request so the admin API starts fast."""

    def __init__(self, model_path: Path, auto_train: bool = True):
        self.model_path = Path(model_path)
        self.auto_train = auto_train
        self._engine = None
        self._lock = Lock()

    def get(self):
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    from .fraud_engine import RiskEngine

                    self._engine = RiskEngine(self.model_path, auto_train=self.auto_train)
        return self._engine


def read_batch_csv(upload):
    """Parse an uploaded CSV into (row_number, row) entries; at most MAX_BATCH_ROWS."""
    if upload is None or not upload.filename:
        raise ApiError(400, "CSV_REQUIRED", "Выберите CSV-файл")
    raw = upload.stream.read(config.MAX_UPLOAD_BYTES + 1)
    if len(raw) > config.MAX_UPLOAD_BYTES:
        raise ApiError(413, "FILE_TOO_LARGE", "CSV больше 5 МБ")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ApiError(422, "INVALID_CSV_ENCODING", "CSV должен быть в UTF-8") from exc
    try:
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames:
            raise ApiError(422, "INVALID_CSV", "В CSV отсутствует строка заголовков")
        headers = {name.strip().lower() for name in reader.fieldnames if name}
        if "amount" not in headers:
            raise ApiError(422, "INVALID_CSV", "Обязательный столбец: amount")
        entries = []
        for row_number, source_row in enumerate(reader, start=2):
            if len(entries) >= config.MAX_BATCH_ROWS:
                raise ApiError(
                    422,
                    "BATCH_LIMIT_EXCEEDED",
                    f"Разрешено не более {config.MAX_BATCH_ROWS} транзакций",
                )
            entries.append(
                (
                    row_number,
                    {
                        str(key).strip().lower(): value.strip() if isinstance(value, str) else value
                        for key, value in source_row.items()
                        if key is not None
                    },
                )
            )
    except csv.Error as exc:
        raise ApiError(422, "INVALID_CSV", f"Ошибка разбора CSV: {exc}") from exc
    if not entries:
        raise ApiError(422, "EMPTY_CSV", "CSV не содержит транзакций")
    return entries


class AntifraudService:
    def __init__(self, repository: BankRepository, engine: LazyRiskEngine):
        self.repository = repository
        self.engine = engine

    @property
    def risk_engine(self):
        return self.engine.get()

    # ------------------------------------------------------------- analysis
    def _account_id(self, public_id):
        public_id = str(public_id or "").strip().upper()
        if not public_id:
            return None
        with closing(self.repository.connect()) as connection:
            row = self.repository.find_account(connection, public_id=public_id)
        if row is None:
            raise ApiError(404, "ACCOUNT_NOT_FOUND", "Счёт не найден")
        return int(row["id"])

    def _standalone_features(self, payload):
        """Features for a hypothetical operation that is not tied to any account."""
        if not isinstance(payload, dict):
            raise ApiError(400, "INVALID_JSON", "Ожидался JSON-объект")
        amount = parse_amount(payload.get("amount"))
        timestamp = parse_timestamp(payload.get("timestamp"))
        local = timestamp.astimezone(ZoneInfo(config.LOCAL_TIMEZONE))
        normalize_transaction_type(payload.get("transaction_type"))
        average = parse_number(
            payload.get("average_amount"), "average_amount", DEFAULT_AVERAGE_AMOUNT, 1
        )
        balance = parse_number(payload.get("balance"), "balance", config.DEFAULT_BALANCE, 0.01)
        features = {
            "amount": amount,
            "hour": local.hour,
            "is_weekend": int(local.weekday() >= 5),
            "amount_to_avg_ratio": amount / average,
            "amount_to_balance": amount / balance,
        }
        if parse_bool(payload.get("is_new_recipient"), False):
            features["new_recipient_amount_24h"] = amount
        # Explicit values win; anything still missing falls back to the model's
        # training medians inside RiskEngine.prepare.
        for name in self.risk_engine.features:
            if name == "amount" or payload.get(name) in (None, ""):
                continue
            if name in {"is_new_recipient", "is_new_device", "is_weekend"}:
                features[name] = int(parse_bool(payload[name]))
            else:
                features[name] = parse_number(payload[name], name, 0, 0)
        # Keep the hypothetical history consistent, as the server computes it for
        # a real transfer: N similar transfers today are also N transfers today.
        similar = features.get("similar_amounts_24h", 0)
        if similar:
            if payload.get("transactions_24h") in (None, ""):
                features["transactions_24h"] = max(
                    similar, self.risk_engine.baseline.get("transactions_24h", 0)
                )
            if payload.get("daily_amount_before") in (None, ""):
                features["daily_amount_before"] = amount * similar
        return features

    def analyze(self, payload):
        account_id = self._account_id((payload or {}).get("public_account_id"))
        if account_id is not None:
            # The client's real history fills in the behavioural context.
            fraud, features = BankService(self.repository, self.risk_engine).analyze(
                account_id, payload, allow_context_override=True
            )
        else:
            features = self._standalone_features(payload)
            fraud = self.risk_engine.analyze(features)
        return {"fraud": fraud, "features": features}

    def analyze_batch(self, entries, public_id=None):
        account_id = self._account_id(public_id)
        if account_id is not None:
            analyzed, analysis_errors = BankService(self.repository, self.risk_engine).analyze_many(
                account_id, entries, allow_context_override=True
            )
        else:
            prepared, analysis_errors = [], []
            for row_number, row in entries:
                try:
                    prepared.append((row_number, row, self._standalone_features(row)))
                except ApiError as exc:
                    analysis_errors.append((row_number, exc))
            scores = self.risk_engine.analyze_many([item[2] for item in prepared])
            analyzed = [(*item, fraud) for item, fraud in zip(prepared, scores)]

        results = [
            {
                "row_number": row_number,
                "transaction_id": row.get("transaction_id") or f"row-{row_number}",
                "amount": features["amount"],
                "timestamp": row.get("timestamp"),
                "transaction_type": (row.get("transaction_type") or "TRANSFER").upper(),
                "recipient_phone": row.get("recipient_phone"),
                "fraud": fraud,
                "risk_score": fraud["score"],
                "risk_level": fraud["level"],
                "decision": fraud["decision"],
            }
            for row_number, row, features, fraud in analyzed
        ]
        results.sort(key=lambda item: item["risk_score"], reverse=True)
        levels = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
        for item in results:
            levels[item["risk_level"]] += 1
        return {
            "summary": {
                "received": len(entries),
                "analyzed": len(results),
                "invalid": len(analysis_errors),
                "low": levels["LOW"],
                "medium": levels["MEDIUM"],
                "high": levels["HIGH"],
            },
            "transactions": results,
            "errors": [
                {"row_number": row_number, "code": exc.code, "message": exc.message}
                for row_number, exc in analysis_errors
            ],
        }

    def metrics(self):
        experiment = {"available": False, "message": "Run: python ml/experiment/train_models.py"}
        reports = {
            "model_comparison.json": "experiment",
            "dataset_analysis.json": "dataset",
            "shap_global_importance.json": "shap_global",
            "system_evaluation.json": "system",
        }
        loaded = {}
        for name, key in reports.items():
            path = config.REPORT_DIR / name
            if path.is_file():
                loaded[key] = json.loads(path.read_text(encoding="utf-8"))
        if "experiment" in loaded:
            experiment = {**loaded["experiment"], "available": True}
        dataset = loaded.get("dataset")
        shap_global = loaded.get("shap_global")

        engine = self.risk_engine
        from .fraud_engine import FEATURE_LABELS

        # Mean |SHAP| saved at training time works for any model type.
        behavior_importance = [
            {**item, "label": FEATURE_LABELS.get(item["feature"], item["feature"])}
            for item in engine.importance
        ]
        return {
            "experiment": experiment,
            "dataset": dataset,
            "shap_global": shap_global,
            # End-to-end check of the system (ml/experiment/evaluate_system.py).
            "system_evaluation": loaded.get("system"),
            "behavior_model": engine.metadata(),
            "behavior_importance": behavior_importance,
            "risk_bands": {"low": "0–30", "medium": "31–70", "high": "71–100"},
        }

    # ---------------------------------------------------------- operations
    _OPERATION_SQL = """
        SELECT t.*, s.public_account_id AS sender_public_id,
               r.public_account_id AS recipient_public_id,
               r.role AS recipient_role
        FROM transactions t
        JOIN accounts s ON s.id = t.account_id
        LEFT JOIN accounts r ON r.id = t.counterparty_account_id
        WHERE t.direction = 'OUTGOING' AND s.role = 'CLIENT'
          AND t.transaction_type != 'GRANT'
    """

    @staticmethod
    def _serialize_operation(row):
        try:
            factors = json.loads(row["factors_json"] or "[]")
        except (TypeError, json.JSONDecodeError):
            factors = []
        return {
            "id": row["id"],
            "timestamp": row["timestamp"],
            "from_account": row["sender_public_id"],
            "to_account": row["recipient_public_id"],
            "amount": cents_to_money(row["amount_cents"]),
            "currency": "KZT",
            "transaction_type": row["transaction_type"],
            "status": row["status"],
            "risk_score": row["risk_score"],
            "risk_level": row["risk_level"],
            "decision": row["decision"],
            "factors": factors,
            "rules": [f["rule"] for f in factors if isinstance(f, dict) and f.get("rule")],
            "failure_reason": row["failure_reason"],
            "reviewed_by": row["reviewed_by"],
            "reviewed_at": row["reviewed_at"],
        }

    def review_queue(self, limit=100):
        with closing(self.repository.connect()) as connection:
            rows = connection.execute(
                self._OPERATION_SQL + " AND t.status = 'REVIEW' ORDER BY t.timestamp ASC LIMIT ?",
                (int(limit),),
            ).fetchall()
        items = [self._serialize_operation(row) for row in rows]
        return {
            "items": items,
            "count": len(items),
            "held_amount": round(sum(item["amount"] for item in items), 2),
        }

    def suspicious(self, period="30", limit=200):
        _, _, start = period_start(period)
        with closing(self.repository.connect()) as connection:
            rows = connection.execute(
                self._OPERATION_SQL
                + """
                  AND t.timestamp >= ?
                  AND (t.risk_level IN ('MEDIUM', 'HIGH')
                       OR t.status IN ('REVIEW', 'BLOCKED', 'REJECTED')
                       OR t.reviewed_by IS NOT NULL)
                ORDER BY t.timestamp DESC LIMIT ?
                """,
                (start.isoformat() if start else "", int(limit)),
            ).fetchall()
        items = [self._serialize_operation(row) for row in rows]
        return {"items": items, "count": len(items)}

    def resolve(self, transaction_id, payload, actor):
        if not isinstance(payload, dict):
            raise ApiError(400, "INVALID_JSON", "Ожидался JSON-объект")
        decision = str(payload.get("decision") or "").strip().upper()
        if decision not in {"APPROVE", "REJECT"}:
            raise ApiError(422, "INVALID_DECISION", "decision должен быть APPROVE или REJECT")
        note = str(payload.get("note") or "").strip()[:200] or None
        connection = self.repository.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            try:
                self.repository.resolve_review(
                    connection, str(transaction_id), decision == "APPROVE", actor=actor, note=note
                )
            except LookupError as exc:
                raise ApiError(
                    404, "REVIEW_NOT_FOUND", "Операция не найдена или уже рассмотрена"
                ) from exc
            except ValueError as exc:
                message = (
                    "Счёт отправителя или получателя заблокирован — сначала разблокируйте его"
                    if "blocked" in str(exc)
                    else "У отправителя уже недостаточно средств — операцию можно только отклонить"
                )
                raise ApiError(409, "REVIEW_NOT_PAYABLE", message) from exc
            row = connection.execute(
                self._OPERATION_SQL + " AND t.id = ?", (str(transaction_id),)
            ).fetchone()
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        return self._serialize_operation(row)

    def labels_csv(self):
        """Human review decisions as labelled data for retraining the model.

        REJECTED after review → is_fraud = 1, approved after review → 0.
        Automatic decisions are left out: only a person's verdict is a label.
        """
        with closing(self.repository.connect()) as connection:
            rows = connection.execute(
                self._OPERATION_SQL
                + " AND t.reviewed_by IS NOT NULL ORDER BY t.timestamp",
            ).fetchall()
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow([
            "transaction_id", "timestamp", "from_account", "to_account", "amount",
            "transaction_type", "distance_km", "device_id", "risk_score", "risk_level",
            "rules", "reviewed_by", "reviewed_at", "is_fraud",
        ])
        for row in rows:
            operation = self._serialize_operation(row)
            writer.writerow([
                operation["id"], operation["timestamp"], operation["from_account"],
                operation["to_account"], operation["amount"], operation["transaction_type"],
                row["distance_km"], row["device_id"] or "", operation["risk_score"],
                operation["risk_level"], "|".join(operation["rules"]),
                operation["reviewed_by"], operation["reviewed_at"],
                1 if operation["status"] == "REJECTED" else 0,
            ])
        return buffer.getvalue(), len(rows)

    # ------------------------------------------------------- scheme report
    def schemes(self, period="30"):
        """Find money-splitting, collector, transit and chain patterns in the ledger.

        Works on the whole client-to-client transfer graph, so it also catches
        schemes spread across several accounts that per-transfer rules miss.
        """
        normalized, _, start = period_start(period)
        with closing(self.repository.connect()) as connection:
            rows = connection.execute(
                """
                SELECT t.account_id AS sender, t.counterparty_account_id AS recipient,
                       t.amount_cents, t.timestamp, t.status, t.device_id,
                       s.created_at AS sender_created, r.created_at AS recipient_created,
                       s.public_account_id AS sender_public_id,
                       r.public_account_id AS recipient_public_id,
                       s.is_active AS sender_active, r.is_active AS recipient_active,
                       s.blocked_by AS sender_blocked_by, r.blocked_by AS recipient_blocked_by
                FROM transactions t
                JOIN accounts s ON s.id = t.account_id
                JOIN accounts r ON r.id = t.counterparty_account_id
                WHERE t.direction = 'OUTGOING' AND s.role = 'CLIENT' AND r.role = 'CLIENT'
                  AND t.transaction_type != 'GRANT' AND t.status != 'REJECTED'
                  AND t.timestamp >= ?
                ORDER BY t.timestamp
                """,
                (start.isoformat() if start else "",),
            ).fetchall()

        transfers = [
            {
                "sender": row["sender"],
                "recipient": row["recipient"],
                "amount": int(row["amount_cents"]),
                "time": parse_timestamp(row["timestamp"]),
                "status": row["status"],
            }
            for row in rows
        ]
        accounts = {}
        for row in rows:
            for side in ("sender", "recipient"):
                accounts[row[side]] = {
                    "public_account_id": row[f"{side}_public_id"],
                    "status": "ACTIVE" if row[f"{side}_active"] else "BLOCKED",
                    "blocked_by": row[f"{side}_blocked_by"],
                    "created_at": row[f"{side}_created"],
                }
        devices = defaultdict(set)
        for row in rows:
            if row["device_id"] and row["device_id"] not in config.IGNORED_DEVICE_IDS:
                devices[row["device_id"]].add(row["sender"])
        by_sender = defaultdict(list)
        by_recipient = defaultdict(list)
        for item in transfers:
            by_sender[item["sender"]].append(item)
            by_recipient[item["recipient"]].append(item)
        # Money that really arrived, and onward attempts that moved or are held:
        # a held attempt to pass money on shows intent just as well.
        settled = [item for item in transfers if item["status"] == "COMPLETED"]
        settled_out = defaultdict(list)
        for item in transfers:
            if item["status"] in ("COMPLETED", "REVIEW"):
                settled_out[item["sender"]].append(item)

        flags = defaultdict(dict)
        threshold = round(config.STRUCTURING_THRESHOLD * 100)
        smallest = int(threshold * config.STRUCTURING_MIN_PART_SHARE)
        window = timedelta(hours=config.STRUCTURING_WINDOW_HOURS)

        def money(cents):
            return f"{cents_to_money(cents):,.0f}".replace(",", " ") + " ₸"

        # Structuring: the busiest 24 h window of below-threshold parts per sender.
        for sender, items in by_sender.items():
            parts = [i for i in items if smallest <= i["amount"] < threshold]
            best = None
            left = 0
            for right, item in enumerate(parts):
                while item["time"] - parts[left]["time"] > window:
                    left += 1
                chunk = parts[left:right + 1]
                total = sum(i["amount"] for i in chunk)
                if len(chunk) >= config.STRUCTURING_MIN_PARTS and total >= threshold:
                    if best is None or total > best[1]:
                        best = (len(chunk), total, min(i["amount"] for i in chunk),
                                max(i["amount"] for i in chunk),
                                len({i["recipient"] for i in chunk}))
            if best:
                count, total, low, high, recipients = best
                flags[sender]["STRUCTURING"] = (
                    f"{count} частей по {money(low)}–{money(high)} (всего {money(total)}) "
                    f"за {config.STRUCTURING_WINDOW_HOURS} ч, получателей: {recipients}; "
                    f"каждая часть ниже порога {money(threshold)}"
                )

        def widest(items, key, minutes):
            span = timedelta(minutes=minutes)
            result = 0
            left = 0
            for right, item in enumerate(items):
                while item["time"] - items[left]["time"] > span:
                    left += 1
                result = max(result, len({i[key] for i in items[left:right + 1]}))
            return result

        for recipient, items in by_recipient.items():
            senders = widest(items, "sender", config.FAN_IN_MINUTES)
            if senders >= config.FAN_IN_SENDERS:
                flags[recipient]["FAN_IN"] = (
                    f"{senders} разных отправителей за {config.FAN_IN_MINUTES} мин — "
                    "похоже на счёт-сборщик (дроп)"
                )
        for sender, items in by_sender.items():
            recipients = widest(items, "recipient", config.AUTO_BLOCK_FANOUT_MINUTES)
            if recipients >= config.AUTO_BLOCK_FANOUT_RECIPIENTS:
                flags[sender]["FAN_OUT"] = (
                    f"{recipients} разных получателей за {config.AUTO_BLOCK_FANOUT_MINUTES} мин — "
                    "деньги расходятся по многим счетам"
                )

        # Pass-through and A → B → C chains.
        transit_window = timedelta(minutes=config.PASS_THROUGH_MINUTES)
        chains = {}  # one entry per A → B → C path, the latest occurrence wins
        transit = {}
        minimum = round(config.PASS_THROUGH_MIN_AMOUNT * 100)
        for incoming in settled:
            middle = incoming["recipient"]
            onward = [
                item for item in settled_out.get(middle, [])
                if incoming["time"] <= item["time"] <= incoming["time"] + transit_window
            ]
            sent_on = sum(item["amount"] for item in onward)
            if (
                incoming["amount"] >= minimum
                and sent_on >= incoming["amount"] * config.PASS_THROUGH_SHARE
                and incoming["amount"] > transit.get(middle, (0, 0))[0]
            ):
                transit[middle] = (incoming["amount"], sent_on)
            for item in onward:
                # The same money moving on: a similar amount to a third account.
                if (
                    item["recipient"] != incoming["sender"]
                    and incoming["amount"] * config.CHAIN_MATCH_SHARE
                    <= item["amount"]
                    <= incoming["amount"] * 1.1
                ):
                    minutes = round((item["time"] - incoming["time"]).total_seconds() / 60)
                    chains[(incoming["sender"], middle, item["recipient"])] = {
                        "path": [
                            accounts[incoming["sender"]]["public_account_id"],
                            accounts[middle]["public_account_id"],
                            accounts[item["recipient"]]["public_account_id"],
                        ],
                        "amounts": [
                            cents_to_money(incoming["amount"]),
                            cents_to_money(item["amount"]),
                        ],
                        "minutes": minutes,
                        "started_at": incoming["time"].isoformat(),
                    }
                    flags[middle]["CHAIN"] = (
                        f"промежуточное звено цепочки: получил {money(incoming['amount'])} и через "
                        f"{minutes} мин отправил {money(item['amount'])} дальше"
                    )
        for account_id, (received, forwarded) in transit.items():
            flags[account_id]["PASS_THROUGH"] = (
                f"получено {money(received)} и в течение {config.PASS_THROUGH_MINUTES} мин "
                f"отправлено дальше {money(forwarded)} ({forwarded / received:.0%})"
            )

        for sender, items in by_sender.items():
            holds = sum(1 for i in items if i["status"] in ("REVIEW", "BLOCKED"))
            if holds >= 2:
                flags[sender]["REPEATED_HOLDS"] = f"{holds} операций задержано или заблокировано"

        # One browser driving several accounts: typical for a mule ring operator.
        for owners in devices.values():
            if len(owners) >= config.SHARED_DEVICE_ACCOUNTS:
                others = len(owners) - 1
                for account_id in owners:
                    flags[account_id]["SHARED_DEVICE"] = (
                        f"переводы с того же устройства, что и ещё у {others} счёт(ов)"
                    )

        # A young account is a stronger signal only together with another one.
        now = clock.now()
        for account_id, found in flags.items():
            created = accounts[account_id].get("created_at")
            if not found or not created:
                continue
            age = (now - parse_timestamp(created)).days
            if age < config.NEW_ACCOUNT_DAYS:
                found["NEW_ACCOUNT"] = f"счёт открыт {age} дн. назад"

        report = []
        for account_id, found in flags.items():
            score = min(100, sum(FLAG_WEIGHTS[code] for code in found))
            level = "HIGH" if score > 70 else "MEDIUM" if score > 30 else "LOW"
            report.append(
                {
                    **accounts[account_id],
                    "score": score,
                    "level": level,
                    "flags": [
                        {"code": code, "title": FLAG_TITLES[code], "text": text}
                        for code, text in found.items()
                    ],
                    "outgoing": cents_to_money(sum(i["amount"] for i in by_sender.get(account_id, []))),
                    "incoming": cents_to_money(sum(i["amount"] for i in by_recipient.get(account_id, []))),
                }
            )
        report.sort(key=lambda item: (item["score"], item["outgoing"]), reverse=True)
        return {
            "period": normalized,
            "accounts": report,
            "chains": sorted(chains.values(), key=lambda c: c["started_at"], reverse=True)[:50],
            "thresholds": {
                "structuring_threshold": config.STRUCTURING_THRESHOLD,
                "structuring_window_hours": config.STRUCTURING_WINDOW_HOURS,
                "structuring_min_parts": config.STRUCTURING_MIN_PARTS,
                "fan_in_senders": config.FAN_IN_SENDERS,
                "fan_in_minutes": config.FAN_IN_MINUTES,
                "fan_out_recipients": config.AUTO_BLOCK_FANOUT_RECIPIENTS,
                "fan_out_minutes": config.AUTO_BLOCK_FANOUT_MINUTES,
                "pass_through_minutes": config.PASS_THROUGH_MINUTES,
                "pass_through_share": config.PASS_THROUGH_SHARE,
                "new_recipient_hold": config.NEW_RECIPIENT_HOLD_AMOUNT,
                "new_recipient_daily": config.NEW_RECIPIENT_DAILY_LIMIT,
            },
        }

    def overview(self, period="30"):
        _, _, start = period_start(period)
        since = start.isoformat() if start else ""
        with closing(self.repository.connect()) as connection:
            row = connection.execute(
                """
                SELECT
                    SUM(CASE WHEN t.status = 'REVIEW' THEN 1 ELSE 0 END) AS in_review,
                    SUM(CASE WHEN t.status = 'BLOCKED' AND t.timestamp >= ? THEN 1 ELSE 0 END) AS blocked,
                    SUM(CASE WHEN t.status = 'REJECTED' AND t.timestamp >= ? THEN 1 ELSE 0 END) AS rejected,
                    SUM(CASE WHEN t.risk_level = 'HIGH' AND t.timestamp >= ? THEN 1 ELSE 0 END) AS high
                FROM transactions t JOIN accounts a ON a.id = t.account_id
                WHERE a.role = 'CLIENT' AND t.direction = 'OUTGOING'
                  AND t.transaction_type != 'GRANT'
                """,
                (since, since, since),
            ).fetchone()
            frozen = connection.execute(
                """
                SELECT COUNT(*) AS value FROM accounts
                WHERE role = 'CLIENT' AND is_active = 0 AND blocked_by = 'antifraud'
                """
            ).fetchone()["value"]
        return {
            "in_review": int(row["in_review"] or 0),
            "blocked": int(row["blocked"] or 0),
            "rejected": int(row["rejected"] or 0),
            "high_risk": int(row["high"] or 0),
            "frozen_accounts": int(frozen or 0),
        }
