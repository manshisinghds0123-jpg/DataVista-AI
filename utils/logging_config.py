"""Structured logging configuration with secret and token redaction."""

from __future__ import annotations

import logging
import re
from typing import Iterable


class SecretRedactingFilter(logging.Filter):
    """Redacts API keys, bearer tokens, and private credentials from log records."""

    _PATTERNS: Iterable[tuple[re.Pattern[str], str]] = (
        (re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), r"\1[REDACTED]"),
        (re.compile(r"(AIza[0-9A-Za-z\-_]{16,})"), "[REDACTED_API_KEY]"),
        (re.compile(r"(sk-[A-Za-z0-9]{16,})"), "[REDACTED_SECRET]"),
        (
            re.compile(r"(-----BEGIN PRIVATE KEY-----).*?(-----END PRIVATE KEY-----)", re.DOTALL),
            r"\1[REDACTED]\2",
        ),
    )

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        for pattern, replacement in self._PATTERNS:
            msg = pattern.sub(replacement, msg)
        record.msg = msg
        record.args = ()
        return True


def configure_logging(app_env: str = "development", debug: bool = False) -> None:
    """Configure root logging level and formatting cleanly."""
    level = logging.DEBUG if debug else logging.INFO
    root = logging.getLogger()
    root.setLevel(level)

    if not root.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
        handler.setFormatter(formatter)
        handler.addFilter(SecretRedactingFilter())
        root.addHandler(handler)
    else:
        for handler in root.handlers:
            handler.addFilter(SecretRedactingFilter())

    # Reduce noise from third-party libraries in non-debug modes
    if not debug:
        logging.getLogger("werkzeug").setLevel(logging.WARNING if app_env == "testing" else logging.INFO)
        logging.getLogger("urllib3").setLevel(logging.WARNING)
