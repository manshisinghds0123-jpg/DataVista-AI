"""Firebase Authentication verifier with strict dev-mode isolation."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Optional

from flask import current_app, Request

from database.firebase_client import is_firebase_enabled
from utils.errors import ServiceUnavailableError, UnauthorizedError

logger = logging.getLogger(__name__)

_SAFE_UID_PATTERN = re.compile(r"^[A-Za-z0-9_.\-@]{2,128}$")


def _validate_uid(uid: str) -> str:
    cleaned = uid.strip()
    if not _SAFE_UID_PATTERN.match(cleaned):
        raise UnauthorizedError("Invalid user identifier format.")
    return cleaned


def extract_bearer_token(req: Request) -> Optional[str]:
    """Extract Bearer token from Authorization header if present."""
    auth_header = req.headers.get("Authorization", "").strip()
    if not auth_header:
        return None
    parts = auth_header.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise UnauthorizedError("Authorization header must use Bearer token format.")
    token = parts[1].strip()
    if not token:
        raise UnauthorizedError("Empty Bearer token provided.")
    return token


def authenticate_request(req: Request) -> Dict[str, Any]:
    """Verify caller identity via Firebase ID token or controlled dev-mode fallback."""
    app_env = current_app.config.get("APP_ENV", "development")
    allow_dev_auth = bool(current_app.config.get("ALLOW_DEV_AUTH", False))
    firebase_ready = is_firebase_enabled()

    token = extract_bearer_token(req)
    dev_user_id = req.headers.get("X-Dev-User-Id", "").strip()
    dev_user_email = req.headers.get("X-Dev-User-Email", "").strip()

    # 1. Production mode must strictly enforce Firebase Authentication
    if app_env == "production":
        if not firebase_ready:
            raise ServiceUnavailableError(
                "Authentication service is not configured for production."
            )
        if not token:
            raise UnauthorizedError("Authentication token is required.")
        return _verify_firebase_token(token)

    # 2. If Firebase is configured and a non-dev Bearer token is supplied, verify it
    if token and not token.startswith("dev:"):
        if not firebase_ready:
            if allow_dev_auth:
                raise UnauthorizedError(
                    "Firebase Auth is not initialized in this environment. "
                    "Use X-Dev-User-Id or 'Bearer dev:<uid>' in development mode."
                )
            raise ServiceUnavailableError("Firebase Authentication is not initialized.")
        return _verify_firebase_token(token)

    # 3. Controlled development / testing fallback
    if allow_dev_auth and app_env in {"development", "testing"}:
        if token and token.startswith("dev:"):
            uid = _validate_uid(token[4:])
            return {
                "uid": uid,
                "email": dev_user_email or f"{uid}@dev.datavista.local",
                "name": uid,
                "auth_mode": "dev_bearer",
            }
        if dev_user_id:
            uid = _validate_uid(dev_user_id)
            return {
                "uid": uid,
                "email": dev_user_email or f"{uid}@dev.datavista.local",
                "name": uid,
                "auth_mode": "dev_header",
            }

    raise UnauthorizedError("Authentication required. Provide a valid Bearer token.")


def _verify_firebase_token(id_token: str) -> Dict[str, Any]:
    """Verify a Firebase ID token using firebase_admin.auth."""
    try:
        from firebase_admin import auth as fb_auth

        decoded = fb_auth.verify_id_token(id_token, check_revoked=True)
        uid = _validate_uid(decoded["uid"])
        return {
            "uid": uid,
            "email": decoded.get("email", ""),
            "name": decoded.get("name", "") or decoded.get("email", uid),
            "email_verified": bool(decoded.get("email_verified", False)),
            "auth_mode": "firebase",
        }
    except UnauthorizedError:
        raise
    except Exception as exc:
        logger.warning("Firebase token verification failed: %s", type(exc).__name__)
        raise UnauthorizedError("Invalid or expired authentication token.") from exc
