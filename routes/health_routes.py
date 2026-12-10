"""Health and readiness check endpoints clearly exposing runtime and storage modes."""

from __future__ import annotations

import datetime as dt

from flask import Blueprint, current_app, jsonify

from database.firebase_client import get_firebase_status

health_bp = Blueprint("health", __name__)


def _determine_mode_summary() -> dict:
    app_env = str(current_app.config.get("APP_ENV", "development")).lower()
    fb_status = get_firebase_status()
    repo = current_app.extensions.get("repository")
    backend_info = repo.get_backend_info() if repo else {}

    is_prod = app_env == "production"
    dev_auth_active = bool(
        not is_prod
        and current_app.config.get("ALLOW_DEV_AUTH")
        and not fb_status["firebase_initialized"]
    )

    if is_prod:
        running_mode = "production"
        auth_mode = (
            "firebase_auth"
            if fb_status["firebase_initialized"]
            else "firebase_auth_required_unconfigured"
        )
    else:
        running_mode = "testing" if app_env == "testing" else "local_development"
        auth_mode = (
            "firebase_auth"
            if fb_status["firebase_initialized"]
            else ("local_dev_auth" if dev_auth_active else "auth_strict")
        )

    return {
        "app_env": app_env,
        "running_mode": running_mode,
        "auth_mode": auth_mode,
        "dev_auth_fallback_active": dev_auth_active,
        "firebase_auth_enabled": fb_status["firebase_initialized"],
        "metadata_backend": backend_info.get(
            "metadata_backend", fb_status["metadata_backend"]
        ),
        "storage_backend": backend_info.get(
            "storage_backend", fb_status["storage_backend"]
        ),
    }


@health_bp.get("/api/v1/health")
@health_bp.get("/health")
def health_check():
    mode = _determine_mode_summary()
    return (
        jsonify(
            {
                "success": True,
                "service": "DataVista AI Backend",
                "version": current_app.config.get("API_VERSION", "v1"),
                "environment": mode["app_env"],
                "running_mode": mode["running_mode"],
                "status": "healthy",
                "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
            }
        ),
        200,
    )


@health_bp.get("/api/v1/health/ready")
def readiness_check():
    gemini_client = current_app.extensions.get("gemini_client")
    mode = _determine_mode_summary()
    return (
        jsonify(
            {
                "success": True,
                "status": "ready",
                "running_mode": mode["running_mode"],
                "capabilities": {
                    "gemini_ai_configured": bool(
                        gemini_client and gemini_client.is_configured
                    ),
                    "gemini_model": gemini_client.model_name if gemini_client else None,
                    "auth_mode": mode["auth_mode"],
                    "firebase_auth_enabled": mode["firebase_auth_enabled"],
                    "metadata_backend": mode["metadata_backend"],
                    "storage_backend": mode["storage_backend"],
                    "dev_auth_fallback_active": mode["dev_auth_fallback_active"],
                },
            }
        ),
        200,
    )
