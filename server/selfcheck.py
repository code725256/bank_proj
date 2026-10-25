"""Walk through every feature of the bank on a throw-away database.

Usage (from the bank_proj folder; the servers may keep running)::

    .venv\\Scripts\\python.exe -m server.selfcheck

The working database ``data/rbt_bank.db`` is not touched: both apps are created
on a temporary copy that is deleted afterwards. Exit code 0 means every check
passed, so the command is also usable right before a demo.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys
import tempfile
import uuid

from . import config
from .admin_app import create_admin_app
from .app import create_app

AIDANA = "+77001234567"
BATCH_CSV = config.PROJECT_ROOT / "data" / "batch_1000_synthetic_labelled.csv"


class SelfCheck:
    def __init__(self, database: Path):
        settings = {"TESTING": True, "DATABASE_PATH": str(database)}
        self.bank = create_app(settings).test_client()
        self.admin = create_admin_app(settings).test_client()
        self.passed = 0
        self.failed = 0

    def check(self, title, action):
        try:
            ok, detail = action()
        except Exception as error:  # a crash is a failed check, not a crashed run
            ok, detail = False, f"{type(error).__name__}: {error}"
        if ok:
            self.passed += 1
        else:
            self.failed += 1
        print(f"  {'OK    ' if ok else 'ОШИБКА'}  {title}" + (f" — {detail}" if detail else ""))
        return ok

    # ------------------------------------------------------------ helpers
    def login(self, username, password):
        response = self.bank.post("/api/auth/login", json={"username": username, "password": password})
        return {"Authorization": "Bearer " + response.json["token"]}

    def send(self, auth, amount, phone=AIDANA):
        response = self.bank.post(
            "/api/transfers",
            json={"amount": amount, "recipient_phone": phone, "device_id": "selfcheck"},
            headers={**auth, "Idempotency-Key": str(uuid.uuid4())},
        )
        return response.json["transaction"]["status"]

    def admin_get(self, path):
        return self.admin.get(f"/admin-api{path}", headers=self.admin_auth).json

    def admin_post(self, path, **kwargs):
        return self.admin.post(f"/admin-api{path}", headers=self.admin_auth, **kwargs)

    # ------------------------------------------------------------ checks
    def run(self):
        print("Клиентский банк (порт 8000):")
        self.check("сервер отвечает", lambda: (self.bank.get("/api/health").json["status"] == "ok", ""))
        demo = self.login("demo", "Demo123!")

        def register():
            response = self.bank.post(
                "/api/auth/register",
                json={"owner_name": "Самопроверка", "username": "selfcheck.user",
                      "password": "Password1", "phone": "+77019990000"},
            )
            balance = f"{response.json['account']['balance']:,.0f}".replace(",", " ")
            return response.status_code == 201, f"стартовый баланс {balance} ₸"

        self.check("регистрация нового клиента", register)
        self.check("баланс и история", lambda: (
            self.bank.get("/api/account", headers=demo).status_code == 200
            and self.bank.get("/api/transactions", headers=demo).status_code == 200, ""))
        self.check("экран «Оборот»", lambda: (
            self.bank.get("/api/analytics/turnover", headers=demo).status_code == 200, ""))

        def normal():
            status = self.send(demo, 5_000)
            return status == "COMPLETED", f"5 000 ₸ → {status}"

        self.check("обычный перевод проходит", normal)

        def structuring():
            statuses = [self.send(demo, amount) for amount in (20_000, 20_000, 15_000)]
            return statuses[-1] == "REVIEW", " → ".join(statuses)

        self.check("дробление 20 000 + 20 000 + 15 000 ₸ уходит на проверку", structuring)

        print("Админ-панель (порт 8001):")
        self.check("API закрыт без входа", lambda: (
            self.admin.post("/admin-api/fraud/analyze", json={}).status_code == 401, ""))
        login = self.admin.post("/admin-api/auth/login",
                                json={"username": config.DEFAULT_ADMIN_USERNAME,
                                      "password": config.DEFAULT_ADMIN_PASSWORD})
        if not self.check("вход администратора", lambda: (login.status_code == 200, "")):
            return
        self.admin_auth = {"Authorization": "Bearer " + login.json["token"]}

        def analyzer():
            # The example from the competition brief.
            fraud = self.admin_post("/fraud/analyze", json={
                "amount": 850_000, "timestamp": "2026-09-29T02:43:00+05:00",
                "transaction_type": "TRANSFER", "is_new_recipient": True,
            }).json["fraud"]
            reasons = ", ".join(f["label"] for f in fraud["factors"][:2])
            return (fraud["level"] == "HIGH" and fraud["explanation"]["method"] == "SHAP TreeExplainer",
                    f"{fraud['probability']:.2%}, {fraud['level']}; {reasons}")

        self.check("Transaction Analyzer: пример из задания → HIGH + SHAP", analyzer)

        def analyzer_low():
            fraud = self.admin_post("/fraud/analyze", json={
                "amount": 5_000, "timestamp": "2026-09-29T14:10:00+05:00", "transaction_type": "TRANSFER",
            }).json["fraud"]
            return fraud["level"] == "LOW", f"Score {fraud['score']}"

        self.check("Transaction Analyzer: обычная операция → LOW", analyzer_low)

        def batch():
            if not BATCH_CSV.is_file():
                return False, f"нет файла {BATCH_CSV.name}"
            response = self.admin_post("/fraud/batch", content_type="multipart/form-data",
                                       data={"file": (BytesIO(BATCH_CSV.read_bytes()), BATCH_CSV.name)})
            summary = response.json["summary"]
            return (summary["analyzed"] == 1_000 and summary["invalid"] == 0,
                    f"LOW {summary['low']} / MEDIUM {summary['medium']} / HIGH {summary['high']}")

        self.check("пакетный CSV на 1 000 операций", batch)

        def review():
            queue = self.admin_get("/fraud/review-queue")
            if not queue["count"]:
                return False, "очередь пуста"
            held = queue["items"][0]
            response = self.admin_post(f"/fraud/review/{held['id']}", json={"decision": "APPROVE", "note": "selfcheck"})
            return response.json["transaction"]["status"] == "COMPLETED", f"правило {', '.join(held['rules'])} → одобрено"

        self.check("очередь ручной проверки", review)
        self.check("отчёт по схемам и выгрузка разметки", lambda: (
            self.admin.get("/admin-api/fraud/schemes", headers=self.admin_auth).status_code == 200
            and self.admin.get("/admin-api/fraud/labels.csv", headers=self.admin_auth).status_code == 200, ""))

        def metrics():
            data = self.admin_get("/model/metrics")
            models = data["experiment"].get("models") or {}
            best = data["experiment"].get("best_model_selection", {}).get("best_model")
            return len(models) >= 3 and best in models, f"{len(models)} модели, лучшая — {best}"

        self.check("метрики моделей", metrics)

        def ledger():
            supply = self.admin_get("/money-supply")["money_supply"]
            return supply["invariant_ok"] and supply["ledger_ok"], ""

        self.check("денежная масса сходится", ledger)

        print("Тест-лаборатория:")
        if not config.LAB_ENABLED:
            print("  выключена (RBT_LAB=0) — пропущено")
            return
        for scenario in self.admin_get("/lab/scenarios")["scenarios"]:
            def run_scenario(scenario=scenario):
                steps = self.admin_post(f"/lab/scenarios/{scenario['id']}", json={}).json["run"]["steps"]
                # Push the clock past every rule window so scenarios do not overlap.
                self.admin_post("/lab/clock", json={"action": "advance", "hours": 48})
                statuses = [step["status"] for step in steps]
                stopped = any(status in ("REVIEW", "BLOCKED") for status in statuses)
                # The control client must pass untouched; every scheme must be stopped.
                ok = "ERROR" not in statuses and stopped != (scenario["id"] == "normal")
                return ok, " → ".join(statuses)

            title = scenario["title"].strip("«»")
            self.check(f"сценарий «{title}»", run_scenario)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    with tempfile.TemporaryDirectory() as folder:
        check = SelfCheck(Path(folder) / "selfcheck.db")
        check.run()
    total = check.passed + check.failed
    print()
    if check.failed:
        print(f"Не прошло {check.failed} из {total} проверок.")
        return 1
    print(f"Пройдено проверок: {total} из {total}. Рабочая база не изменялась.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
