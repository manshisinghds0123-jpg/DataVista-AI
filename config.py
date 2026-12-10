"""Centralized environment-driven configuration for DataVista AI Backend."""

from __future__ import annotations

import os
import secrets
from pathlib import Path
from typing import List


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_csv_list(value: str | None, default: List[str]) -> List[str]:
    if not value or not value.strip():
        return default
    return [item.strip() for item in value.split(",") if item.strip()]


def _first_env(*names: str) -> str:
    for name in names:
        val = os.environ.get(name, "").strip()
        if val:
            return val
    return ""


class BaseConfig:
    """Base configuration shared across all environments."""

    APP_NAME: str = "DataVista AI"
    API_VERSION: str = "v1"
    APP_ENV: str = os.environ.get("APP_ENV", "development").strip().lower()
    DEBUG: bool = _parse_bool(os.environ.get("FLASK_DEBUG"), default=False)
    TESTING: bool = False

    SECRET_KEY: str = os.environ.get("SECRET_KEY") or secrets.token_hex(32)

    HOST: str = os.environ.get("HOST", "0.0.0.0")
    PORT: int = int(os.environ.get("PORT", "5000"))
    APP_URL: str = os.environ.get("APP_URL", "http://localhost:5000")

    # CORS configuration (never wildcard in production with credentials)
    CORS_ORIGINS: List[str] = _parse_csv_list(
        os.environ.get("CORS_ORIGINS"),
        default=["http://localhost:3000", "http://localhost:5173"],
    )

    # File Upload & Processing Limits
    MAX_UPLOAD_SIZE_MB: int = int(os.environ.get("MAX_UPLOAD_SIZE_MB", "50"))
    MAX_CONTENT_LENGTH: int = MAX_UPLOAD_SIZE_MB * 1024 * 1024
    ALLOWED_EXTENSIONS: frozenset[str] = frozenset({"csv", "xlsx", "xls", "json"})
    MAX_ROWS_FOR_FULL_COMPUTE: int = int(
        os.environ.get("MAX_ROWS_FOR_FULL_COMPUTE", "250000")
    )
    MAX_CHART_SAMPLE_POINTS: int = int(
        os.environ.get("MAX_CHART_SAMPLE_POINTS", "5000")
    )
    MAX_PREVIEW_PAGE_SIZE: int = 200
    DEFAULT_PREVIEW_PAGE_SIZE: int = 50

    # Caching
    CACHE_TTL_SECONDS: int = int(os.environ.get("CACHE_TTL_SECONDS", "900"))
    CACHE_MAX_ENTRIES: int = int(os.environ.get("CACHE_MAX_ENTRIES", "256"))

    # Local Development Storage (used automatically when Firebase is not configured)
    BASE_DIR: Path = Path(__file__).resolve().parent
    LOCAL_STORAGE_DIR: Path = Path(
        os.environ.get("LOCAL_STORAGE_DIR", str(BASE_DIR / "local_storage"))
    ).resolve()

    # Google Gemini API
    GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL: str = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen").strip()
    GEMINI_TIMEOUT_SECONDS: int = int(os.environ.get("GEMINI_TIMEOUT_SECONDS", "30"))

    # Optional Firebase Admin Configuration (Auth, Firestore, Storage)
    # Supports both singular and plural env var names seamlessly.
    FIREBASE_CREDENTIALS_JSON: str = _first_env("FIREBASE_CREDENTIALS_JSON")
    FIREBASE_CREDENTIAL_BASE64: str = _first_env(
        "FIREBASE_CREDENTIAL_BASE64", "FIREBASE_CREDENTIALS_BASE64"
    )
    FIREBASE_CREDENTIALS_BASE64: str = FIREBASE_CREDENTIAL_BASE64
    FIREBASE_CREDENTIAL_PATH: str = _first_env(
        "FIREBASE_CREDENTIAL_PATH", "FIREBASE_CREDENTIALS_PATH"
    )
    FIREBASE_CREDENTIALS_PATH: str = FIREBASE_CREDENTIAL_PATH
    FIREBASE_PROJECT_ID: str = _first_env("FIREBASE_PROJECT_ID")
    FIREBASE_STORAGE_BUCKET: str = _first_env("FIREBASE_STORAGE_BUCKET")

    # Development auth fallback (strictly disabled in production)
    ALLOW_DEV_AUTH: bool = (
        False
        if APP_ENV == "production"
        else _parse_bool(os.environ.get("ALLOW_DEV_AUTH"), default=True)
    )


class DevelopmentConfig(BaseConfig):
    APP_ENV = "development"
    ALLOW_DEV_AUTH = _parse_bool(os.environ.get("ALLOW_DEV_AUTH"), default=True)


class TestingConfig(BaseConfig):
    APP_ENV = "testing"
    TESTING = True
    ALLOW_DEV_AUTH = True
    CACHE_TTL_SECONDS = 60


class ProductionConfig(BaseConfig):
    APP_ENV = "production"
    DEBUG = False
    TESTING = False
    # Never allow insecure development authentication in production
    ALLOW_DEV_AUTH = False


CONFIG_MAP = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
}


def get_config(env_name: str | None = None) -> type[BaseConfig]:
    """Return the configuration class matching APP_ENV."""
    resolved = (env_name or os.environ.get("APP_ENV", "development")).strip().lower()
    return CONFIG_MAP.get(resolved, DevelopmentConfig)
