"""Administrator API (port 8001): accounts, limits, money supply and antifraud."""

from __future__ import annotations

from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory

from . import clock, config
from .admin_service import AdminService
from .antifraud_admin import BATCH_SAMPLE_CSV, AntifraudService, LazyRiskEngine, read_batch_csv
from .app import install_common_handlers
from .auth import TokenSigner, bearer_token
from .database import BankRepository
from .lab import LabService
from .services import ApiError


def create_admin_app(test_config=None):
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
    service = AdminService(repository)
    antifraud = AntifraudService(
        repository,
        LazyRiskEngine(
            Path(app.config["BEHAVIOR_MODEL_PATH"]),
            auto_train=bool(app.config.get("AUTO_TRAIN_MODEL", True)),
        ),
    )
    app.extensions["rbt_repository"] = repository
    app.extensions["rbt_admin_service"] = service
    app.extensions["rbt_antifraud"] = antifraud
    lab = LabService(repository, antifraud.engine)
    lab_enabled = bool(app.config.get("LAB_ENABLED", config.LAB_ENABLED))

    install_common_handlers(app, "/admin-api/", "GET, POST, PUT, OPTIONS")

    @app.before_request
    def sync_bank_clock():
        # Bank time is shared with the client server through the database.
        clock.sync(repository)

    tokens = TokenSigner(
        repository.secret("admin_token_secret"),
        "rbt-admin",
        config.ADMIN_TOKEN_MAX_AGE,
    )

    def current_admin():
        return service.get_admin(tokens.verify(bearer_token(request)))

    def json_body():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise ApiError(400, "INVALID_JSON", "Ожидался JSON-объект")
        return payload

    @app.get("/")
    def index():
        return send_from_directory(config.ADMIN_DIR, "admin.html")

    @app.get("/site/logo.png")
    def logo():
        return send_from_directory(config.SITE_DIR, "logo.png")

    @app.get("/admin-api/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "service": "RBT Bank Admin API",
                "admin_api_version": 2,
                "lab_enabled": lab_enabled,
            }
        )

    # ------------------------------------------------------------- test lab
    def lab_admin():
        admin = current_admin()
        if not lab_enabled:
            raise ApiError(403, "LAB_DISABLED", "Тест-лаборатория отключена (RBT_LAB=0)")
        return admin

    @app.get("/admin-api/lab/clock")
    def lab_clock():
        current_admin()
        return jsonify({"clock": lab.clock_status(), "lab_enabled": lab_enabled})

    @app.post("/admin-api/lab/clock")
    def lab_move_clock():
        lab_admin()
        return jsonify({"clock": lab.move_clock(json_body())})

    @app.get("/admin-api/lab/scenarios")
    def lab_scenarios():
        lab_admin()
        return jsonify({"scenarios": lab.scenarios()})

    @app.post("/admin-api/lab/scenarios/<name>")
    def lab_run_scenario(name):
        lab_admin()
        return jsonify({"run": lab.run_scenario(name)})

    @app.post("/admin-api/lab/wipe-clients")
    def lab_wipe_clients():
        lab_admin()
        return jsonify({"result": lab.wipe_clients(json_body())})

    @app.post("/admin-api/lab/transfer")
    def lab_transfer():
        lab_admin()
        return jsonify({"step": lab.transfer_as(json_body())})

    @app.post("/admin-api/auth/login")
    def login():
        payload = request.get_json(silent=True) or {}
        admin = service.authenticate(payload.get("username"), payload.get("password"))
        return jsonify({"token": tokens.issue(admin["id"]), "admin": admin})

    @app.get("/admin-api/auth/me")
    def me():
        return jsonify({"admin": current_admin()})

    @app.get("/admin-api/summary")
    def summary():
        current_admin()
        return jsonify({"summary": service.summary(request.args.get("period", "30"))})

    @app.get("/admin-api/users")
    def users():
        current_admin()
        return jsonify(
            service.list_users(request.args.get("period", "30"), request.args.get("query", ""))
        )

    @app.get("/admin-api/users/<public_id>")
    def user(public_id):
        current_admin()
        return jsonify({"user": service.get_user(public_id, request.args.get("period", "30"))})

    @app.put("/admin-api/users/<public_id>/limit")
    def user_limit(public_id):
        current_admin()
        payload = json_body()
        if "daily_limit" not in payload:
            raise ApiError(400, "INVALID_JSON", "Укажите daily_limit")
        return jsonify({"user": service.set_limit(public_id, payload["daily_limit"])})

    @app.put("/admin-api/users/<public_id>/status")
    def user_status(public_id):
        admin = current_admin()
        payload = json_body()
        if "is_active" not in payload:
            raise ApiError(400, "INVALID_JSON", "Укажите is_active")
        return jsonify(
            {
                "user": service.set_status(
                    public_id, payload["is_active"], admin["username"], payload.get("reason")
                )
            }
        )

    @app.post("/admin-api/users/<public_id>/grant")
    def user_grant(public_id):
        current_admin()
        return jsonify({"user": service.grant(public_id, json_body())})

    # ------------------------------------------------------ antifraud center
    @app.errorhandler(413)
    def upload_too_large(_error):
        return jsonify({"error": {"code": "FILE_TOO_LARGE", "message": "CSV больше 5 МБ"}}), 413

    @app.get("/admin-api/fraud/overview")
    def fraud_overview():
        current_admin()
        return jsonify({"overview": antifraud.overview(request.args.get("period", "30"))})

    @app.get("/admin-api/fraud/review-queue")
    def review_queue():
        current_admin()
        return jsonify(antifraud.review_queue())

    @app.post("/admin-api/fraud/review/<transaction_id>")
    def resolve_review(transaction_id):
        admin = current_admin()
        return jsonify(
            {"transaction": antifraud.resolve(transaction_id, json_body(), admin["username"])}
        )

    @app.get("/admin-api/fraud/suspicious")
    def suspicious():
        current_admin()
        return jsonify(antifraud.suspicious(request.args.get("period", "30")))

    @app.get("/admin-api/fraud/schemes")
    def schemes():
        current_admin()
        return jsonify(antifraud.schemes(request.args.get("period", "30")))

    @app.post("/admin-api/fraud/analyze")
    def analyze_fraud():
        current_admin()
        return jsonify(antifraud.analyze(json_body()))

    @app.post("/admin-api/fraud/batch")
    def batch_fraud():
        current_admin()
        entries = read_batch_csv(request.files.get("file"))
        return jsonify(antifraud.analyze_batch(entries, request.form.get("public_account_id")))

    @app.get("/admin-api/fraud/sample.csv")
    def sample_csv():
        return Response(
            BATCH_SAMPLE_CSV,
            content_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": "attachment; filename=rbt_batch_sample.csv"},
        )

    @app.get("/admin-api/fraud/labels.csv")
    def labels_csv():
        current_admin()
        body, count = antifraud.labels_csv()
        return Response(
            "﻿" + body,  # BOM so Excel opens Cyrillic correctly
            content_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": "attachment; filename=rbt_review_labels.csv",
                "X-Label-Count": str(count),
            },
        )

    @app.get("/admin-api/model/metrics")
    def model_metrics():
        current_admin()
        return jsonify(antifraud.metrics())

    @app.get("/admin-api/money-supply")
    def money_supply():
        current_admin()
        return jsonify({"money_supply": service.money_supply()})

    @app.post("/admin-api/money-supply")
    def change_money_supply():
        admin = current_admin()
        return jsonify(
            {"money_supply": service.change_supply(json_body(), admin["username"])}
        )

    return app
