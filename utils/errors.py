"""Structured API error classes and global Flask JSON error handlers."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from flask import Flask, jsonify
from werkzeug.exceptions import HTTPException

logger = logging.getLogger(__name__)


class APIError(Exception):
    """Base exception for structured REST API errors."""

    status_code: int = 400
    error_code: str = "BAD_REQUEST"

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        error_code: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if error_code is not None:
            self.error_code = error_code
        self.details = details or {}

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "success": False,
            "error": {
                "code": self.error_code,
                "message": self.message,
            },
        }
        if self.details:
            payload["error"]["details"] = self.details
        return payload


class BadRequestError(APIError):
    status_code = 400
    error_code = "BAD_REQUEST"


class UnauthorizedError(APIError):
    status_code = 401
    error_code = "UNAUTHORIZED"


class ForbiddenError(APIError):
    status_code = 403
    error_code = "FORBIDDEN"


class NotFoundError(APIError):
    status_code = 404
    error_code = "NOT_FOUND"


class ConflictError(APIError):
    status_code = 409
    error_code = "CONFLICT"


class PayloadTooLargeError(APIError):
    status_code = 413
    error_code = "PAYLOAD_TOO_LARGE"


class UnsupportedMediaTypeError(APIError):
    status_code = 415
    error_code = "UNSUPPORTED_MEDIA_TYPE"


class UnprocessableEntityError(APIError):
    status_code = 422
    error_code = "UNPROCESSABLE_ENTITY"


class ServiceUnavailableError(APIError):
    status_code = 503
    error_code = "SERVICE_UNAVAILABLE"


def register_error_handlers(app: Flask) -> None:
    """Register consistent JSON error handlers on the Flask app."""

    @app.errorhandler(APIError)
    def handle_api_error(exc: APIError):
        return jsonify(exc.to_dict()), exc.status_code

    @app.errorhandler(413)
    def handle_request_entity_too_large(_exc: HTTPException):
        max_mb = app.config.get("MAX_UPLOAD_SIZE_MB", 50)
        return (
            jsonify(
                {
                    "success": False,
                    "error": {
                        "code": "PAYLOAD_TOO_LARGE",
                        "message": f"Uploaded file exceeds the maximum allowed size of {max_mb} MB.",
                    },
                }
            ),
            413,
        )

    @app.errorhandler(HTTPException)
    def handle_http_exception(exc: HTTPException):
        code_name = (exc.name or "HTTP_ERROR").upper().replace(" ", "_")
        return (
            jsonify(
                {
                    "success": False,
                    "error": {
                        "code": code_name,
                        "message": exc.description or "An HTTP error occurred.",
                    },
                }
            ),
            exc.code or 500,
        )

    @app.errorhandler(Exception)
    def handle_unexpected_exception(exc: Exception):
        logger.exception("Unhandled internal error: %s", type(exc).__name__)
        return (
            jsonify(
                {
                    "success": False,
                    "error": {
                        "code": "INTERNAL_SERVER_ERROR",
                        "message": "An unexpected internal error occurred.",
                    },
                }
            ),
            500,
        )
