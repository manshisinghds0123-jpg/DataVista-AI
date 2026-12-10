"""Firebase Admin SDK initialization for Auth, Firestore, and Cloud Storage."""

from __future__ import annotations

import base64
import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_init_lock = threading.Lock()
_firebase_app: Any = None
_firestore_client: Any = None
_storage_bucket: Any = None
_init_attempted: bool = False
_init_error: Optional[str] = None


def _is_unset(value: Optional[str]) -> bool:
    if not value:
        return True
    cleaned = value.strip()
    return cleaned == "" or cleaned.startswith("MY_")


def _load_service_account_dict(config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    raw_b64 = (
        config.get("FIREBASE_CREDENTIAL_BASE64")
        or config.get("FIREBASE_CREDENTIALS_BASE64")
        or ""
    ).strip()
    if not _is_unset(raw_b64):
        decoded = base64.b64decode(raw_b64).decode("utf-8")
        return json.loads(decoded)

    raw_json = (config.get("FIREBASE_CREDENTIALS_JSON") or "").strip()
    if not _is_unset(raw_json):
        return json.loads(raw_json)

    cred_path = (
        config.get("FIREBASE_CREDENTIAL_PATH")
        or config.get("FIREBASE_CREDENTIALS_PATH")
        or ""
    ).strip()
    if not _is_unset(cred_path):
        path_obj = Path(cred_path)
        if not path_obj.is_file():
            raise FileNotFoundError("Configured FIREBASE_CREDENTIAL_PATH does not exist.")
        return json.loads(path_obj.read_text(encoding="utf-8"))

    return None


def init_firebase(config: Dict[str, Any]) -> None:
    """Initialize Firebase Admin SDK once when valid credentials are provided."""
    global _firebase_app, _firestore_client, _storage_bucket, _init_attempted, _init_error

    with _init_lock:
        if _init_attempted:
            return
        _init_attempted = True

        app_env = str(config.get("APP_ENV", "development")).lower()
        try:
            service_account = _load_service_account_dict(config)
            if service_account is None:
                if app_env == "production":
                    logger.warning(
                        "Firebase credentials are not configured in production mode; "
                        "protected endpoints will fail closed until valid credentials are supplied."
                    )
                else:
                    logger.info(
                        "Firebase credentials not provided (optional in %s mode); "
                        "activating local development storage and dev-mode auth.",
                        app_env,
                    )
                return

            import firebase_admin
            from firebase_admin import credentials, firestore, storage

            cred = credentials.Certificate(service_account)
            options: Dict[str, Any] = {}
            bucket_name = (config.get("FIREBASE_STORAGE_BUCKET") or "").strip()
            project_id = (
                config.get("FIREBASE_PROJECT_ID")
                or service_account.get("project_id")
                or ""
            ).strip()

            if not _is_unset(project_id):
                options["projectId"] = project_id
            if not _is_unset(bucket_name):
                options["storageBucket"] = bucket_name

            if firebase_admin._apps:
                _firebase_app = firebase_admin.get_app()
            else:
                _firebase_app = firebase_admin.initialize_app(cred, options or None)

            _firestore_client = firestore.client(app=_firebase_app)
            if not _is_unset(bucket_name):
                _storage_bucket = storage.bucket(name=bucket_name, app=_firebase_app)

            logger.info("Firebase Admin SDK initialized successfully.")
        except Exception as exc:
            _init_error = f"{type(exc).__name__}: {exc}"
            logger.error("Failed to initialize Firebase Admin SDK: %s", type(exc).__name__)


def is_firebase_enabled() -> bool:
    return _firebase_app is not None


def is_firestore_enabled() -> bool:
    return _firestore_client is not None


def is_storage_enabled() -> bool:
    return _storage_bucket is not None


def get_firestore_client() -> Any:
    return _firestore_client


def get_storage_bucket() -> Any:
    return _storage_bucket


def get_firebase_status() -> Dict[str, Any]:
    return {
        "firebase_initialized": is_firebase_enabled(),
        "firestore_enabled": is_firestore_enabled(),
        "storage_enabled": is_storage_enabled(),
        "storage_backend": "firebase_storage" if is_storage_enabled() else "local_filesystem",
        "metadata_backend": "firestore" if is_firestore_enabled() else "local_json_store",
        "init_error": _init_error,
    }


def reset_firebase_for_tests() -> None:
    """Reset module state during unit tests."""
    global _firebase_app, _firestore_client, _storage_bucket, _init_attempted, _init_error
    with _init_lock:
        _firebase_app = None
        _firestore_client = None
        _storage_bucket = None
        _init_attempted = False
        _init_error = None
