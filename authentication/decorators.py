"""Flask route decorators for authentication and resource ownership verification."""

from __future__ import annotations

from functools import wraps
from typing import Any, Callable, Dict, Optional

from flask import current_app, g, request

from authentication.firebase_auth import authenticate_request
from utils.errors import ForbiddenError, UnauthorizedError


def _sync_user_profile(user: Dict[str, Any]) -> None:
    repo = current_app.extensions.get("repository")
    if repo is not None:
        repo.upsert_user_profile(user)


def require_auth(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Require valid user authentication and attach user context to flask.g."""

    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        user = authenticate_request(request)
        g.current_user = user
        _sync_user_profile(user)
        return fn(*args, **kwargs)

    return wrapper


def optional_auth(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Attempt authentication if headers are supplied, otherwise continue anonymously."""

    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        has_header = bool(
            request.headers.get("Authorization") or request.headers.get("X-Dev-User-Id")
        )
        if not has_header:
            g.current_user = None
            return fn(*args, **kwargs)
        try:
            user = authenticate_request(request)
            g.current_user = user
            _sync_user_profile(user)
        except UnauthorizedError:
            g.current_user = None
        return fn(*args, **kwargs)

    return wrapper


def get_current_user_id() -> str:
    """Return authenticated user's UID or raise UnauthorizedError."""
    user = getattr(g, "current_user", None)
    if not user or not user.get("uid"):
        raise UnauthorizedError("Authentication required.")
    return str(user["uid"])


def verify_ownership(
    resource: Dict[str, Any],
    user_id: Optional[str],
    *,
    allow_public: bool = False,
    share_token: Optional[str] = None,
) -> None:
    """Ensure the caller owns the resource or holds valid public/share access."""
    owner_id = resource.get("owner_id")
    if user_id and owner_id == user_id:
        return

    if allow_public:
        if resource.get("is_public") is True:
            return
        expected_token = resource.get("share_token")
        if share_token and expected_token and share_token == expected_token:
            return

    if not user_id:
        raise UnauthorizedError("Authentication required to access this resource.")
    raise ForbiddenError("You do not have permission to access this resource.")
