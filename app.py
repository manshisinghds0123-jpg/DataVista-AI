"""DataVista AI — Flask Application Factory & Production Entrypoint."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from flask import Flask
from flask_cors import CORS

from ai.gemini_client import GeminiClient
from config import get_config
from database.firebase_client import init_firebase
from database.repository import DataRepository
from routes.ai_routes import ai_bp
from routes.analytics_routes import analytics_bp
from routes.dashboard_routes import dashboard_bp
from routes.dataset_routes import dataset_bp
from routes.export_routes import export_bp
from routes.health_routes import health_bp
from services.analytics_service import AnalyticsService
from services.dashboard_service import DashboardService
from services.dataset_service import DatasetService
from services.export_service import ExportService
from utils.cache import AnalyticsCache
from utils.errors import register_error_handlers
from utils.json_encoder import DataVistaJSONProvider
from utils.logging_config import configure_logging

load_dotenv()


def create_app(
    env_name: Optional[str] = None,
    config_overrides: Optional[Dict[str, Any]] = None,
) -> Flask:
    """Create and configure the DataVista AI Flask application."""
    cfg_class = get_config(env_name)
    app = Flask(__name__)
    app.config.from_object(cfg_class)

    # Refresh optional environment variables dynamically so runtime changes work cleanly
    for env_key in (
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "FIREBASE_CREDENTIALS_JSON",
        "FIREBASE_CREDENTIAL_BASE64",
        "FIREBASE_CREDENTIALS_BASE64",
        "FIREBASE_CREDENTIAL_PATH",
        "FIREBASE_CREDENTIALS_PATH",
        "FIREBASE_PROJECT_ID",
        "FIREBASE_STORAGE_BUCKET",
    ):
        if env_key in os.environ:
            app.config[env_key] = os.environ[env_key].strip()

    if config_overrides:
        app.config.update(config_overrides)

    # Ensure MAX_CONTENT_LENGTH tracks any overridden MAX_UPLOAD_SIZE_MB
    if config_overrides and "MAX_UPLOAD_SIZE_MB" in config_overrides and "MAX_CONTENT_LENGTH" not in config_overrides:
        app.config["MAX_CONTENT_LENGTH"] = int(config_overrides["MAX_UPLOAD_SIZE_MB"]) * 1024 * 1024

    # Guarantee insecure dev authentication can NEVER be active in production
    if str(app.config.get("APP_ENV", "development")).lower() == "production":
        app.config["ALLOW_DEV_AUTH"] = False

    configure_logging(app.config.get("APP_ENV", "development"), app.config.get("DEBUG", False))
    app.json_provider_class = DataVistaJSONProvider
    app.json = DataVistaJSONProvider(app)

    # Configure CORS for Firestudio / React / Next.js frontend integration
    cors_origins = app.config.get("CORS_ORIGINS", ["http://localhost:3000"])
    CORS(
        app,
        resources={r"/api/*": {"origins": cors_origins}},
        supports_credentials=True,
        allow_headers=["Content-Type", "Authorization", "X-Dev-User-Id", "X-Dev-User-Email"],
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    )

    # Initialize infrastructure & services
    init_firebase(app.config)
    repository = DataRepository(app.config["LOCAL_STORAGE_DIR"])
    import logging as _logging

    _backend_info = repository.get_backend_info()
    _logging.getLogger(__name__).info(
        "DataVista AI initialized | env=%s | metadata=%s | storage=%s",
        app.config.get("APP_ENV", "development"),
        _backend_info["metadata_backend"],
        _backend_info["storage_backend"],
    )
    cache = AnalyticsCache(
        max_entries=int(app.config.get("CACHE_MAX_ENTRIES", 256)),
        ttl_seconds=int(app.config.get("CACHE_TTL_SECONDS", 900)),
    )
    gemini_client = GeminiClient(
        api_key=app.config.get("GEMINI_API_KEY"),
        model=app.config.get("GEMINI_MODEL", "gemini-4-hydrogen"),
        timeout_seconds=int(app.config.get("GEMINI_TIMEOUT_SECONDS", 30)),
    )

    dataset_service = DatasetService(repository, cache, app.config)
    analytics_service = AnalyticsService(dataset_service, repository, cache, gemini_client)
    dashboard_service = DashboardService(dataset_service, analytics_service, repository, app.config)
    export_service = ExportService(dataset_service, analytics_service, dashboard_service, repository)

    app.extensions["repository"] = repository
    app.extensions["cache"] = cache
    app.extensions["gemini_client"] = gemini_client
    app.extensions["dataset_service"] = dataset_service
    app.extensions["analytics_service"] = analytics_service
    app.extensions["dashboard_service"] = dashboard_service
    app.extensions["export_service"] = export_service

    # Register error handlers and REST API blueprints
    register_error_handlers(app)
    app.register_blueprint(health_bp)
    app.register_blueprint(dataset_bp)
    app.register_blueprint(analytics_bp)
    app.register_blueprint(ai_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(export_bp)

    return app


app = create_app()

if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "5000"))
    app.run(host=host, port=port, debug=app.config.get("DEBUG", False))
