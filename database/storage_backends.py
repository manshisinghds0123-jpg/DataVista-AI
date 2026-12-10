"""Modular storage backend adapters for local development and Firebase production."""

from __future__ import annotations

import json
import os
import re
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

from utils.errors import BadRequestError

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_.\-@]{1,128}$")


def assert_safe_segment(value: str, label: str = "identifier") -> str:
    """Validate identifier/path segment to block traversal and unsafe characters."""
    if not value or not _SAFE_SEGMENT_RE.match(value) or ".." in value:
        raise BadRequestError(f"Invalid {label}.")
    return value


def confined_path(root: Path, *parts: str) -> Path:
    """Resolve a path strictly inside root directory."""
    root_resolved = root.resolve()
    candidate = root_resolved.joinpath(*parts).resolve()
    if os.path.commonpath([str(root_resolved), str(candidate)]) != str(root_resolved):
        raise BadRequestError("Invalid storage path.")
    if candidate == root_resolved:
        raise BadRequestError("Invalid storage target.")
    return candidate


# ---------------------------------------------------------------------------
# Metadata Stores (Firestore vs Local JSON Store)
# ---------------------------------------------------------------------------
class MetadataStore(ABC):
    backend_name: str

    @abstractmethod
    def write_doc(self, collection: str, doc_id: str, data: Dict[str, Any]) -> None: ...

    @abstractmethod
    def read_doc(self, collection: str, doc_id: str) -> Optional[Dict[str, Any]]: ...

    @abstractmethod
    def delete_doc(self, collection: str, doc_id: str) -> bool: ...

    @abstractmethod
    def query_docs(self, collection: str, field: str, value: Any) -> List[Dict[str, Any]]: ...


class LocalJsonMetadataStore(MetadataStore):
    """Thread-safe local JSON document store for development without Firebase."""

    backend_name = "local_json_store"

    def __init__(self, meta_dir: Path) -> None:
        self._meta_dir = Path(meta_dir).resolve()
        self._meta_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def write_doc(self, collection: str, doc_id: str, data: Dict[str, Any]) -> None:
        assert_safe_segment(collection, "collection")
        assert_safe_segment(doc_id, "document id")
        with self._lock:
            col_dir = confined_path(self._meta_dir, collection)
            col_dir.mkdir(parents=True, exist_ok=True)
            doc_path = confined_path(col_dir, f"{doc_id}.json")
            doc_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def read_doc(self, collection: str, doc_id: str) -> Optional[Dict[str, Any]]:
        assert_safe_segment(collection, "collection")
        assert_safe_segment(doc_id, "document id")
        with self._lock:
            col_dir = confined_path(self._meta_dir, collection)
            doc_path = confined_path(col_dir, f"{doc_id}.json")
            if not doc_path.is_file():
                return None
            return json.loads(doc_path.read_text(encoding="utf-8"))

    def delete_doc(self, collection: str, doc_id: str) -> bool:
        assert_safe_segment(collection, "collection")
        assert_safe_segment(doc_id, "document id")
        with self._lock:
            col_dir = confined_path(self._meta_dir, collection)
            doc_path = confined_path(col_dir, f"{doc_id}.json")
            if doc_path.is_file():
                doc_path.unlink()
                return True
            return False

    def query_docs(self, collection: str, field: str, value: Any) -> List[Dict[str, Any]]:
        assert_safe_segment(collection, "collection")
        results: List[Dict[str, Any]] = []
        with self._lock:
            col_dir = confined_path(self._meta_dir, collection)
            if not col_dir.is_dir():
                return []
            for file_path in sorted(col_dir.glob("*.json")):
                try:
                    data = json.loads(file_path.read_text(encoding="utf-8"))
                    if data.get(field) == value:
                        results.append(data)
                except Exception:
                    continue
        return results


class FirestoreMetadataStore(MetadataStore):
    """Cloud Firestore document store for production / Firebase-enabled environments."""

    backend_name = "firestore"

    def __init__(self, firestore_client: Any) -> None:
        self._db = firestore_client

    def write_doc(self, collection: str, doc_id: str, data: Dict[str, Any]) -> None:
        assert_safe_segment(collection, "collection")
        assert_safe_segment(doc_id, "document id")
        self._db.collection(collection).document(doc_id).set(data)

    def read_doc(self, collection: str, doc_id: str) -> Optional[Dict[str, Any]]:
        assert_safe_segment(collection, "collection")
        assert_safe_segment(doc_id, "document id")
        snap = self._db.collection(collection).document(doc_id).get()
        return snap.to_dict() if snap.exists else None

    def delete_doc(self, collection: str, doc_id: str) -> bool:
        assert_safe_segment(collection, "collection")
        assert_safe_segment(doc_id, "document id")
        ref = self._db.collection(collection).document(doc_id)
        if not ref.get().exists:
            return False
        ref.delete()
        return True

    def query_docs(self, collection: str, field: str, value: Any) -> List[Dict[str, Any]]:
        assert_safe_segment(collection, "collection")
        snaps = self._db.collection(collection).where(field, "==", value).stream()
        return [s.to_dict() for s in snaps if s.exists]


# ---------------------------------------------------------------------------
# Blob / Dataset File Stores (Firebase Storage vs Local Filesystem)
# ---------------------------------------------------------------------------
class BlobStore(ABC):
    backend_name: str

    @abstractmethod
    def save_blob(self, object_path: str, payload: bytes, content_type: str) -> None: ...

    @abstractmethod
    def load_blob(self, object_path: str) -> Optional[bytes]: ...

    @abstractmethod
    def delete_prefix(self, prefix: str) -> None: ...


class LocalFilesystemBlobStore(BlobStore):
    """Path-confined local filesystem storage for uploaded datasets and cleaned snapshots."""

    backend_name = "local_filesystem"

    def __init__(self, files_dir: Path) -> None:
        self._files_dir = Path(files_dir).resolve()
        self._files_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _resolve_object(self, object_path: str) -> Path:
        parts = [p for p in object_path.split("/") if p]
        for p in parts:
            assert_safe_segment(p, "path segment")
        return confined_path(self._files_dir, *parts)

    def save_blob(self, object_path: str, payload: bytes, content_type: str) -> None:
        target = self._resolve_object(object_path)
        with self._lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)

    def load_blob(self, object_path: str) -> Optional[bytes]:
        target = self._resolve_object(object_path)
        with self._lock:
            if not target.is_file():
                return None
            return target.read_bytes()

    def delete_prefix(self, prefix: str) -> None:
        target_dir = self._resolve_object(prefix)
        with self._lock:
            if target_dir.is_dir():
                for child in target_dir.rglob("*"):
                    if child.is_file():
                        child.unlink()
                for child in sorted(target_dir.rglob("*"), reverse=True):
                    if child.is_dir():
                        child.rmdir()
                target_dir.rmdir()


class FirebaseCloudBlobStore(BlobStore):
    """Firebase Cloud Storage adapter for persistent dataset storage."""

    backend_name = "firebase_storage"

    def __init__(self, storage_bucket: Any) -> None:
        self._bucket = storage_bucket

    def save_blob(self, object_path: str, payload: bytes, content_type: str) -> None:
        blob = self._bucket.blob(object_path)
        blob.upload_from_string(payload, content_type=content_type)

    def load_blob(self, object_path: str) -> Optional[bytes]:
        blob = self._bucket.blob(object_path)
        if not blob.exists():
            return None
        return blob.download_as_bytes()

    def delete_prefix(self, prefix: str) -> None:
        blobs = self._bucket.list_blobs(prefix=prefix)
        for b in blobs:
            b.delete()
