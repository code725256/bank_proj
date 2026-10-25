"""Flask application that connects the bank UI, ledger and fraud model."""

from __future__ import annotations

from pathlib import Path
import re
import sqlite3

from flask import Flask, jsonify, request, send_from_directory

from . import clock, config
from .auth import TokenSigner, bearer_token
from .database import BankRepository
from .fraud_engine import RiskEngine
from .services import ApiError, BankService


LOCAL_DEMO_ORIGIN = re.compile(
    r"http://(?:127\.0\.0\.1|localhost)(?::([0-9]{1,5}))?", re.IGNORECASE
)


def is_allowed_demo_origin(origin):
    if origin == "null":
        return True
    match = LOCAL_DEMO_ORIGIN.fullmatch(str(origin or ""))
    if not match:
        return False
    return match.group(1) is None or 1 <= int(match.group(1)) <= 65535


# The model's score and reasons are for the bank's security staff only (admin
# panel). Showing them to a client would teach a fraudster which rule to dodge.
RISK_FIELDS = ("fraud_probability", "risk_score", "risk_level", "decision", "factors")
CLIENT_STATUS_MESSAGES = {
    "COMPLETED": "Перевод выполнен",
    "REVIEW": "Операция направлена на дополнительную проверку службой безопасности банка",
    "BLOCKED": "Операция отклонена службой безопасности банка",
    "REJECTED": "Операция отклонена после проверки службой безопасности банка",
}


def client_transaction(transaction):
    return {key: value for key, value in transaction.items() if key not in RISK_FIELDS}


def client_outcome(transaction, fraud):
    status = transaction.get("status")
    return {
        "status": status,
        "message": CLIENT_STATUS_MESSAGES.get(status, ""),
        "account_blocked": bool(fraud.get("account_blocked")),
    }


def install_common_handlers(app, prefix, methods):
    """CORS for local file:// and 127.0.0.1 pages, security headers, JSON errors."""

    @app.before_request
    def local_api_preflight():
        if request.method == "OPTIONS" and request.path.startswith(prefix):
            return "", 204
        return None

    @app.after_request
    def security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        if request.path.startswith(prefix):
            response.headers.setdefault("Cache-Control", "no-store")
            origin = request.headers.get("Origin")
            if is_allowed_demo_origin(origin):
                response.headers["Access-Control-Allow-Origin"] = origin
                response.vary.add("Origin")
                response.headers["Access-Control-Allow-Methods"] = methods
                response.headers["Access-Control-Allow-Headers"] = (
                    "Content-Type, Authorization, Idempotency-Key"
                )
                response.headers["Access-Control-Max-Age"] = "600"
                if (
                    request.headers.get("Access-Control-Request-Private-Network", "")
                    .strip()
                    .lower()
                    == "true"
                ):
                    response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response

    @app.errorhandler(ApiError)
    def handle_api_error(error):
        return (
            jsonify(
                {
                    "error": {
                        "code": error.code,
                        "message": error.message,
                        "details": error.details,
                    }
                }
            ),
            error.status,
        )

    @app.errorhandler(sqlite3.Error)
    def database_error(error):
        app.logger.exception("Database error")
        return (
            jsonify(
                {
                    "error": {
                        "code": "DATABASE_ERROR",
                        "message": "Не удалось выполнить банковскую операцию",
                    }
                }
            ),
            500,
        )


def create_app(test_config=None):
    app = Flask(__name__, static_folder=None)
    app.config.from_mapping(
        DATABASE_PATH=str(config.DATABASE_PATH),
        BEHAVIOR_MODEL_PATH=str(config.BEHAVIOR_MODEL_PATH),
        AUTO_TRAIN_MODEL=True,
        MAX_CONTENT_LENGTH=config.MAX_UPLOAD_BYTES,
        JSON_SORT_KEYS=False,
    )
    if test_config:
        app.config.update(test_config)

    repository = BankRepository(Path(app.config["DATABASE_PATH"]))
    risk_engine = RiskEngine(
        Path(app.config["BEHAVIOR_MODEL_PATH"]),
        auto_train=bool(app.config.get("AUTO_TRAIN_MODEL", True)),
    )
    service = BankService(repository, risk_engine)
    app.extensions["rbt_repository"] = repository
    app.extensions["rbt_risk_engine"] = risk_engine
    app.extensions["rbt_service"] = service

    install_common_handlers(app, "/api/", "GET, POST, PUT, OPTIONS")

    @app.before_request
    def sync_bank_clock():
        # The admin test lab may have moved the bank time; both servers share it.
        clock.sync(repository)

    tokens = TokenSigner(
        repository.secret("client_token_secret"),
        "rbt-client",
        config.CLIENT_TOKEN_MAX_AGE,
    )

    def current_account_id():
        account_id = tokens.verify(bearer_token(request))
        try:
            repository.account_row(account_id)
        except (LookupError, TypeError, ValueError) as exc:
            raise ApiError(401, "INVALID_TOKEN", "Счёт не найден. Войдите снова") from exc
        return int(account_id)

    @app.errorhandler(413)
    def upload_too_large(_error):
        return jsonify({"error": {"code": "FILE_TOO_LARGE", "message": "CSV больше 5 МБ"}}), 413

    @app.get("/")
    def index():
        return send_from_directory(config.SITE_DIR, "site.html")

    @app.get("/site.html")
    def site_html():
        return send_from_directory(config.SITE_DIR, "site.html")

    @app.get("/logo.png")
    def logo():
        return send_from_directory(config.SITE_DIR, "logo.png")

    @app.get("/api/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "service": "RBT Bank Anti-Fraud API",
                "model_version": risk_engine.version,
                "multi_user": True,
                "api_version": 2,
                # Lets the site show a banner while the admin runs a time test.
                "bank_time": clock.now().isoformat(),
                "test_time_offset_seconds": clock.offset_seconds(),
            }
        )

    @app.post("/api/auth/register")
    def register():
        account_data = service.register(request.get_json(silent=True))
        token = tokens.issue(account_data["id"])
        return jsonify({"token": token, "account": account_data}), 201

    @app.post("/api/auth/login")
    def login():
        payload = request.get_json(silent=True) or {}
        account_id = service.authenticate(payload.get("username"), payload.get("password"))
        return jsonify(
            {"token": tokens.issue(account_id), "account": service.get_account(account_id)}
        )

    @app.get("/api/auth/me")
    def me():
        return jsonify({"account": service.get_account(current_account_id())})

    @app.get("/api/account")
    def account():
        return jsonify({"account": service.get_account(current_account_id())})

    @app.put("/api/account/limits")
    def update_limits():
        raise ApiError(
            403,
            "LIMIT_MANAGED_BY_ADMIN",
            "Суточный лимит устанавливает администратор банка",
        )

    @app.get("/api/transactions")
    def transactions():
        try:
            limit = int(request.args.get("limit", 20))
        except ValueError as exc:
            raise ApiError(422, "INVALID_LIMIT", "limit должен быть целым числом") from exc
        if not 1 <= limit <= 100:
            raise ApiError(422, "INVALID_LIMIT", "limit должен быть от 1 до 100")
        rows = [
            client_transaction(row)
            for row in repository.list_transactions(current_account_id(), limit)
        ]
        return jsonify({"transactions": rows, "count": len(rows)})

    @app.get("/api/analytics/turnover")
    def turnover():
        data = service.get_turnover(current_account_id(), request.args.get("period", "30"))
        data.pop("risk_counts", None)
        for flow in data["flows"]:
            flow.pop("risk_level", None)
            flow.pop("risk_score", None)
        return jsonify(data)

    @app.post("/api/transfers")
    def transfer():
        payload = request.get_json(silent=True)
        transaction, account_data, fraud, duplicate = service.transfer(
            current_account_id(),
            payload,
            request.headers.get("Idempotency-Key"),
        )
        body = {
            "transaction": client_transaction(transaction),
            "account": account_data,
            "outcome": client_outcome(transaction, fraud),
            "idempotent_replay": duplicate,
        }
        if duplicate:
            status_code = 200
        elif transaction["status"] == "COMPLETED":
            status_code = 201
        elif transaction["status"] == "REVIEW":
            status_code = 202
        else:
            status_code = 200
        return jsonify(body), status_code

    return app
