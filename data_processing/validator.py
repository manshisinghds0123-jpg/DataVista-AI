"""Security and format validation for uploaded datasets."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import FrozenSet

from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from utils.errors import (
    BadRequestError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
)

ALLOWED_MIME_TYPES: dict[str, set[str]] = {
    "csv": {
        "text/csv",
        "application/csv",
        "text/plain",
        "application/vnd.ms-excel",
        "application/octet-stream",
    },
    "xlsx": {
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/zip",
        "application/octet-stream",
    },
    "xls": {
        "application/vnd.ms-excel",
        "application/octet-stream",
    },
    "json": {
        "application/json",
        "text/json",
        "text/plain",
        "application/octet-stream",
    },
}

_BINARY_DISALLOWED_SIGNATURES = (
    b"%PDF-",
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
    b"\x7fELF",
    b"MZ",
)


@dataclass(frozen=True)
class ValidatedUpload:
    filename: str
    extension: str
    mime_type: str
    raw_bytes: bytes
    size_bytes: int


def sanitize_upload_filename(original_name: str) -> str:
    """Sanitize uploaded filename to prevent path traversal or control chars."""
    base = os.path.basename(original_name or "dataset")
    cleaned = secure_filename(base)
    if not cleaned:
        cleaned = "dataset"
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned[:150]


def validate_uploaded_file(
    file_storage: FileStorage,
    allowed_extensions: FrozenSet[str],
    max_size_bytes: int,
) -> ValidatedUpload:
    """Validate file existence, filename, extension, size, MIME type, and magic bytes."""
    if file_storage is None or not file_storage.filename:
        raise BadRequestError("No dataset file was provided.")

    safe_name = sanitize_upload_filename(file_storage.filename)
    if "." not in safe_name:
        raise UnsupportedMediaTypeError(
            "Uploaded file must include a valid extension (.csv, .xlsx, .xls, .json)."
        )

    ext = safe_name.rsplit(".", 1)[1].lower()
    if ext not in allowed_extensions:
        raise UnsupportedMediaTypeError(
            f"Unsupported file extension '.{ext}'. Supported formats: {', '.join(sorted(allowed_extensions))}."
        )

    raw_bytes = file_storage.read()
    size_bytes = len(raw_bytes)
    if size_bytes == 0:
        raise BadRequestError("Uploaded file is empty (0 bytes).")

    if size_bytes > max_size_bytes:
        max_mb = max_size_bytes // (1024 * 1024)
        raise PayloadTooLargeError(
            f"Uploaded file ({size_bytes} bytes) exceeds the {max_mb} MB limit."
        )

    mime_type = (file_storage.mimetype or "application/octet-stream").split(";")[0].strip().lower()
    allowed_mimes = ALLOWED_MIME_TYPES.get(ext, set())
    if mime_type and allowed_mimes and mime_type not in allowed_mimes:
        raise UnsupportedMediaTypeError(
            f"MIME type '{mime_type}' is not valid for '.{ext}' files."
        )

    _validate_magic_bytes(ext, raw_bytes)

    return ValidatedUpload(
        filename=safe_name,
        extension=ext,
        mime_type=mime_type,
        raw_bytes=raw_bytes,
        size_bytes=size_bytes,
    )


def _validate_magic_bytes(ext: str, raw_bytes: bytes) -> None:
    head = raw_bytes[:16]

    if ext == "xlsx":
        if not head.startswith(b"PK\x03\x04"):
            raise BadRequestError(
                "Invalid .xlsx file: file header does not match OpenXML ZIP signature."
            )
        return

    if ext == "xls":
        # Legacy BIFF OLE2 or XML-based Excel 2003
        if not (head.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1") or head.lstrip().startswith(b"<")):
            raise BadRequestError(
                "Invalid .xls file: file header does not match Excel workbook signature."
            )
        return

    # Text-based formats (.csv, .json) must not carry executable/image/archive headers
    if head.startswith(b"PK\x03\x04") or any(head.startswith(sig) for sig in _BINARY_DISALLOWED_SIGNATURES):
        raise UnsupportedMediaTypeError(
            f"File content appears to be binary and does not match '.{ext}' text format."
        )

    if ext == "json":
        stripped = raw_bytes.lstrip(b"\xef\xbb\xbf \t\r\n")
        if not stripped or stripped[:1] not in {b"{", b"["}:
            raise BadRequestError("Invalid JSON file: content must start with '{' or '['.")
