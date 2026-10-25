"""Admin test lab: move the bank clock, act as a client, replay fraud schemes.

Everything here goes through the real transfer pipeline (balance and limit
checks, the model, review and block rules), so a demo shows exactly what the
bank would do. Scenario accounts are ordinary clients named ``lab.*`` and are
funded from the treasury like any registration, so the money supply stays
balanced. Disable the lab in production with ``RBT_LAB=0``.
"""

from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo
import secrets
import uuid

from contextlib import closing

from . import clock, config
from .services import ApiError, BankService, parse_amount, parse_number


MAX_SHIFT_HOURS = 24 * 30


def _local(moment):
    return moment.astimezone(ZoneInfo(config.LOCAL_TIMEZONE))


class LabService:
    def __init__(self, repository, engine):
        self.repository = repository
        self.engine = engine

    def _bank(self):
        return BankService(self.repository, self.engine.get())

    # ----------------------------------------------------------------- clock
    def clock_status(self):
        now = clock.now()
        offset = clock.offset_seconds()
        local = _local(now)
        return {
            "bank_time": now.isoformat(),
            "local_time": local.isoformat(),
            "local_label": local.strftime("%d.%m.%Y %H:%M"),
            "real_time": datetime.now(timezone.utc).isoformat(),
            "offset_seconds": offset,
            "offset_hours": round(offset / 3600, 2),
            "is_shifted": abs(offset) >= 1,
            "timezone": config.LOCAL_TIMEZONE,
        }

    def move_clock(self, payload):
        if not isinstance(payload, dict):
            raise ApiError(400, "INVALID_JSON", "Ожидался JSON-объект")
        action = str(payload.get("action") or "").strip().lower()
        offset = clock.offset_seconds()
        if action == "reset":
            offset = 0.0
        elif action == "advance":
            hours = parse_number(payload.get("hours"), "hours", 0, 0, MAX_SHIFT_HOURS)
            if hours <= 0:
                raise ApiError(422, "INVALID_FIELD", "Сдвиг должен быть больше нуля")
            offset += hours * 3600
        elif action == "next_day":
            # Jump to 09:00 of the next local day: a fresh daily limit.
            local = _local(clock.now())
            target = datetime.combine(
                local.date() + timedelta(days=1), time(9, 0), tzinfo=local.tzinfo
            )
            offset += (target - local).total_seconds()
        else:
            raise ApiError(422, "INVALID_ACTION", "action: advance, next_day или reset")
        if offset / 3600 > MAX_SHIFT_HOURS:
            raise ApiError(422, "SHIFT_TOO_LARGE", "Нельзя уйти вперёд больше чем на 30 дней")
        # Moving back in time would put new operations before existing ones;
        # only "reset" may do it, and the UI warns about that.
        clock.set_offset(self.repository, offset)
        return self.clock_status()

    def wipe_clients(self, payload):
        """Remove every client (demo, registered and lab.*) to start a clean demo."""
        if not isinstance(payload, dict) or payload.get("confirm") != "DELETE":
            raise ApiError(422, "CONFIRM_REQUIRED", 'Для удаления передайте {"confirm": "DELETE"}')
        connection = self.repository.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            result = self.repository.wipe_clients(connection)
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        return result

    # ------------------------------------------------------------- act as client
    def _client(self, connection, public_id, role):
        row = self.repository.find_account(
            connection, public_id=str(public_id or "").strip().upper()
        )
        if row is None:
            raise ApiError(404, "ACCOUNT_NOT_FOUND", f"Счёт {role} не найден")
        return row

    def transfer_as(self, payload):
        """Send a transfer on behalf of a client, exactly as the site would."""
        if not isinstance(payload, dict):
            raise ApiError(400, "INVALID_JSON", "Ожидался JSON-объект")
        with closing(self.repository.connect()) as connection:
            sender = self._client(connection, payload.get("from_account"), "отправителя")
            recipient = self._client(connection, payload.get("to_account"), "получателя")
        return self._step(
            {"id": sender["id"], "public_account_id": sender["public_account_id"]},
            {"phone": recipient["phone"], "public_account_id": recipient["public_account_id"]},
            parse_amount(payload.get("amount")),
            note="Перевод от имени клиента из тест-лаборатории",
            device=str(payload.get("device_id") or "admin-lab")[:128],
            transaction_type=payload.get("transaction_type") or "TRANSFER",
            distance_km=payload.get("distance_km") or 0,
            full=True,
        )

    def _step(self, sender, recipient, amount, note, device="lab-device",
              transaction_type="TRANSFER", distance_km=0, full=False):
        base = {
            "from_account": sender["public_account_id"],
            "to_account": recipient["public_account_id"],
            "amount": amount,
            "note": note,
        }
        try:
            transaction, account, fraud, _ = self._bank().transfer(
                sender["id"],
                {
                    "amount": amount,
                    "recipient_phone": recipient["phone"],
                    "transaction_type": transaction_type,
                    "device_id": device,
                    "distance_km": distance_km,
                },
                "lab-" + uuid.uuid4().hex,
            )
        except ApiError as exc:
            return {**base, "status": "ERROR", "error": exc.message, "rules": [], "reasons": []}
        factors = fraud.get("factors") or []
        step = {
            **base,
            "transaction_id": transaction["id"],
            "timestamp": transaction["timestamp"],
            "status": transaction["status"],
            "risk_level": fraud.get("level"),
            "risk_score": fraud.get("score"),
            "rules": [f["rule"] for f in factors if f.get("rule")],
            "reasons": [
                f.get("text") or f.get("label")
                for f in factors
                if f.get("direction") != "decreases_risk"
            ][:3],
            "account_blocked": bool(fraud.get("account_blocked")),
            "sender_balance": account["balance"],
        }
        if full:
            step["fraud"] = fraud
        return step

    # -------------------------------------------------------------- scenarios
    def _new_client(self, label):
        bank = self._bank()
        for _ in range(20):
            suffix = secrets.token_hex(3)
            try:
                account = bank.register(
                    {
                        "owner_name": f"Тест-лаборатория: {label}",
                        "username": f"lab.{label}.{suffix}"[:32],
                        "password": secrets.token_urlsafe(12),
                        "phone": "+7778" + f"{secrets.randbelow(10**7):07d}",
                    }
                )
            except ApiError as exc:
                if exc.code in {"PHONE_TAKEN", "USERNAME_TAKEN"}:
                    continue
                raise
            if account["balance"] <= 0:
                raise ApiError(409, "TREASURY_TOO_LOW", "В казне не осталось денег для тестовых счетов")
            return account
        raise ApiError(500, "LAB_ACCOUNT_FAILED", "Не удалось создать тестовый счёт")

    SCENARIOS = {
        "normal": (
            "Обычный клиент",
            "Два небольших перевода знакомому человеку.",
            "Оба перевода проходят (COMPLETED) — контрольный пример без ложной тревоги.",
        ),
        "structuring": (
            "Дробление суммы",
            "50 000 ₸ отправляются частями 18 000 + 18 000 + 14 000, каждая ниже порога.",
            "Первые две части проходят, третья уходит на проверку (STRUCTURING).",
        ),
        "fan_in": (
            "Счёт-сборщик",
            "5 разных счетов с одного телефона переводят по 3 000 ₸ на один счёт.",
            "С 4-го отправителя переводы задерживаются (FAN_IN); в «Схемах» — сборщик и общее устройство.",
        ),
        "transit": (
            "Транзит через дропа",
            "Счёт получает 25 000 ₸ и сразу пересылает 22 000 ₸ третьему лицу.",
            "Пересылка задерживается (PASS_THROUGH); в «Схемах» — цепочка A → B → C.",
        ),
        "velocity": (
            "Серия переводов",
            "5 переводов по 1 000 ₸ подряд за минуту.",
            "5-й перевод блокируется, счёт замораживается (VELOCITY).",
        ),
        "fan_out": (
            "Рассылка по многим счетам",
            "Переводы по 500 ₸ четырём разным получателям за минуту.",
            "4-й перевод блокируется, счёт замораживается (FAN_OUT).",
        ),
        "new_recipient": (
            "«Переведите на безопасный счёт»",
            "Первый перевод незнакомому человеку на 35 000 ₸.",
            "Перевод уходит на проверку банком (NEW_RECIPIENT), деньги не списаны.",
        ),
    }

    def scenarios(self):
        return [
            {"id": key, "title": title, "description": description, "expected": expected}
            for key, (title, description, expected) in self.SCENARIOS.items()
        ]

    def run_scenario(self, name):
        if name not in self.SCENARIOS:
            raise ApiError(404, "SCENARIO_NOT_FOUND", "Такого сценария нет")
        title, description, expected = self.SCENARIOS[name]
        accounts = []

        def client(label, role):
            account = self._new_client(label)
            accounts.append({"role": role, "public_account_id": account["public_account_id"]})
            return account

        steps = []
        if name == "normal":
            a, b = client("normal", "клиент"), client("normal", "знакомый")
            steps.append(self._step(a, b, 2_000, "Перевод знакомому"))
            steps.append(self._step(a, b, 1_500, "Ещё один перевод"))
        elif name == "structuring":
            a, b = client("split", "отправитель"), client("split", "получатель")
            for index, amount in enumerate((18_000, 18_000, 14_000), start=1):
                steps.append(self._step(a, b, amount, f"Часть {index} из 3"))
        elif name == "fan_in":
            collector = client("collector", "сборщик")
            device = "lab-ring-" + secrets.token_hex(4)
            for index in range(1, 6):
                sender = client("payer", f"отправитель {index}")
                steps.append(self._step(sender, collector, 3_000, f"Отправитель {index}", device))
        elif name == "transit":
            a = client("source", "источник")
            mule = client("mule", "дроп")
            final = client("final", "конечный получатель")
            steps.append(self._step(a, mule, 25_000, "Деньги приходят дропу"))
            steps.append(self._step(mule, final, 22_000, "Дроп сразу пересылает дальше",
                                    "lab-mule-" + secrets.token_hex(4)))
        elif name == "velocity":
            a, b = client("burst", "отправитель"), client("burst", "получатель")
            for index in range(1, 6):
                steps.append(self._step(a, b, 1_000, f"Перевод {index} из 5"))
        elif name == "fan_out":
            a = client("spread", "отправитель")
            for index in range(1, 5):
                target = client("target", f"получатель {index}")
                steps.append(self._step(a, target, 500, f"Получатель {index}"))
        elif name == "new_recipient":
            a, b = client("victim", "жертва"), client("scam", "мошенник")
            steps.append(self._step(a, b, 35_000, "Перевод на «безопасный счёт»"))

        return {
            "scenario": name,
            "title": title,
            "description": description,
            "expected": expected,
            "accounts": accounts,
            "steps": steps,
            "bank_time": clock.now().isoformat(),
        }
