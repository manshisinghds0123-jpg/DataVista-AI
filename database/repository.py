"""Unified repository delegating cleanly to active MetadataStore and BlobStore backends."""

from __future__ import annotations

import datetime as dt
import io
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from database.firebase_client import get_firestore_client, get_storage_bucket
from database.storage_backends import (
    BlobStore,
    FirebaseCloudBlobStore,
    FirestoreMetadataStore,
    LocalFilesystemBlobStore,
    LocalJsonMetadataStore,
    MetadataStore,
    assert_safe_segment,
)
from utils.errors import BadRequestError
from utils.json_encoder import sanitize_for_json


def _utcnow_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


class DataRepository:
    """Repository abstracting local development persistence and Firebase cloud persistence."""

    def __init__(
        self,
        local_storage_dir: Path,
        metadata_store: Optional[MetadataStore] = None,
        blob_store: Optional[BlobStore] = None,
    ) -> None:
        self._base_dir = Path(local_storage_dir).resolve()
        self._local_meta = LocalJsonMetadataStore(self._base_dir / "metadata")
        self._local_blobs = LocalFilesystemBlobStore(self._base_dir / "files")
        self._custom_meta = metadata_store
        self._custom_blobs = blob_store

    @property
    def metadata_store(self) -> MetadataStore:
        if self._custom_meta is not None:
            return self._custom_meta
        db = get_firestore_client()
        if db is not None:
            return FirestoreMetadataStore(db)
        return self._local_meta

    @property
    def blob_store(self) -> BlobStore:
        if self._custom_blobs is not None:
            return self._custom_blobs
        bucket = get_storage_bucket()
        if bucket is not None:
            return FirebaseCloudBlobStore(bucket)
        return self._local_blobs

    def get_backend_info(self) -> Dict[str, str]:
        return {
            "metadata_backend": self.metadata_store.backend_name,
            "storage_backend": self.blob_store.backend_name,
        }

    # ------------------------------------------------------------------
    # User Profiles
    # ------------------------------------------------------------------
    def upsert_user_profile(self, user: Dict[str, Any]) -> Dict[str, Any]:
        uid = assert_safe_segment(user["uid"], "user id")
        existing = self.metadata_store.read_doc("users", uid) or {}
        now = _utcnow_iso()
        profile = sanitize_for_json(
            {
                "uid": uid,
                "email": user.get("email") or existing.get("email", ""),
                "name": user.get("name") or existing.get("name", uid),
                "auth_mode": user.get("auth_mode", existing.get("auth_mode", "firebase")),
                "created_at": existing.get("created_at", now),
                "last_seen_at": now,
            }
        )
        self.metadata_store.write_doc("users", uid, profile)
        return profile

    def get_user_profile(self, uid: str) -> Optional[Dict[str, Any]]:
        return self.metadata_store.read_doc("users", uid)

    # ------------------------------------------------------------------
    # Datasets (Metadata + Raw Original + Cleaned Version)
    # ------------------------------------------------------------------
    def save_dataset_record(self, record: Dict[str, Any]) -> None:
        self.metadata_store.write_doc(
            "datasets", record["dataset_id"], sanitize_for_json(record)
        )

    def get_dataset_record(self, dataset_id: str) -> Optional[Dict[str, Any]]:
        return self.metadata_store.read_doc("datasets", dataset_id)

    def list_user_datasets(self, owner_id: str) -> List[Dict[str, Any]]:
        docs = self.metadata_store.query_docs("datasets", "owner_id", owner_id)
        docs.sort(key=lambda d: d.get("created_at", ""), reverse=True)
        return docs

    def delete_dataset_record(self, owner_id: str, dataset_id: str) -> bool:
        assert_safe_segment(owner_id, "owner id")
        assert_safe_segment(dataset_id, "dataset id")
        self.blob_store.delete_prefix(f"datasets/{owner_id}/{dataset_id}")
        self.metadata_store.delete_doc("conversations", f"{owner_id}__{dataset_id}")
        return self.metadata_store.delete_doc("datasets", dataset_id)

    def save_raw_upload(
        self, owner_id: str, dataset_id: str, filename: str, raw_bytes: bytes
    ) -> str:
        assert_safe_segment(owner_id, "owner id")
        assert_safe_segment(dataset_id, "dataset id")
        safe_name = re.sub(r"[^A-Za-z0-9_.\-]", "_", filename)[:100] or "dataset.bin"
        object_path = f"datasets/{owner_id}/{dataset_id}/raw_{safe_name}"
        self.blob_store.save_blob(object_path, raw_bytes, "application/octet-stream")
        return object_path

    def load_raw_upload(self, object_path: str) -> Optional[bytes]:
        return self.blob_store.load_blob(object_path)

    def save_dataframe_version(
        self,
        owner_id: str,
        dataset_id: str,
        version: str,
        df: pd.DataFrame,
    ) -> None:
        """Persist DataFrame cleanly as gzipped CSV + dtype schema JSON (no pickle)."""
        assert_safe_segment(owner_id, "owner id")
        assert_safe_segment(dataset_id, "dataset id")
        if version not in {"raw", "cleaned"}:
            raise BadRequestError("Dataset version must be 'raw' or 'cleaned'.")

        csv_buf = io.BytesIO()
        df.to_csv(csv_buf, index=False, compression="gzip")

        schema_meta = {
            "columns": list(df.columns),
            "dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
        }
        base_prefix = f"datasets/{owner_id}/{dataset_id}"
        self.blob_store.save_blob(
            f"{base_prefix}/{version}.csv.gz", csv_buf.getvalue(), "application/gzip"
        )
        self.blob_store.save_blob(
            f"{base_prefix}/{version}.schema.json",
            json.dumps(schema_meta).encode("utf-8"),
            "application/json",
        )

    def load_dataframe_version(
        self, owner_id: str, dataset_id: str, version: str = "cleaned"
    ) -> Optional[pd.DataFrame]:
        assert_safe_segment(owner_id, "owner id")
        assert_safe_segment(dataset_id, "dataset id")
        if version not in {"raw", "cleaned"}:
            raise BadRequestError("Dataset version must be 'raw' or 'cleaned'.")

        base_prefix = f"datasets/{owner_id}/{dataset_id}"
        data_bytes = self.blob_store.load_blob(f"{base_prefix}/{version}.csv.gz")
        if data_bytes is None:
            if version == "cleaned":
                data_bytes = self.blob_store.load_blob(f"{base_prefix}/raw.csv.gz")
                version = "raw"
            if data_bytes is None:
                return None

        schema_bytes = self.blob_store.load_blob(f"{base_prefix}/{version}.schema.json")
        schema_meta = json.loads(schema_bytes.decode("utf-8")) if schema_bytes else {}
        dtypes_map: Dict[str, str] = schema_meta.get("dtypes", {})

        df = pd.read_csv(io.BytesIO(data_bytes), compression="gzip", keep_default_na=True)

        for col, dtype_str in dtypes_map.items():
            if col not in df.columns:
                continue
            if "datetime" in dtype_str:
                df[col] = pd.to_datetime(df[col], errors="coerce")
            elif dtype_str == "bool":
                df[col] = df[col].astype("bool")
            elif dtype_str == "boolean":
                df[col] = df[col].astype("boolean")
            elif dtype_str.startswith(("int", "Int", "float", "Float")):
                df[col] = pd.to_numeric(df[col], errors="coerce")

        return df

    # ------------------------------------------------------------------
    # Dashboards
    # ------------------------------------------------------------------
    def save_dashboard(self, dashboard: Dict[str, Any]) -> None:
        self.metadata_store.write_doc(
            "dashboards", dashboard["dashboard_id"], sanitize_for_json(dashboard)
        )

    def get_dashboard(self, dashboard_id: str) -> Optional[Dict[str, Any]]:
        return self.metadata_store.read_doc("dashboards", dashboard_id)

    def get_dashboard_by_share_token(self, share_token: str) -> Optional[Dict[str, Any]]:
        matches = self.metadata_store.query_docs("dashboards", "share_token", share_token)
        return matches[0] if matches else None

    def list_user_dashboards(self, owner_id: str) -> List[Dict[str, Any]]:
        docs = self.metadata_store.query_docs("dashboards", "owner_id", owner_id)
        docs.sort(key=lambda d: d.get("updated_at", d.get("created_at", "")), reverse=True)
        return docs

    def delete_dashboard(self, dashboard_id: str) -> bool:
        return self.metadata_store.delete_doc("dashboards", dashboard_id)

    # ------------------------------------------------------------------
    # Reports
    # ------------------------------------------------------------------
    def save_report_record(self, report: Dict[str, Any]) -> None:
        self.metadata_store.write_doc(
            "reports", report["report_id"], sanitize_for_json(report)
        )

    def list_user_reports(self, owner_id: str) -> List[Dict[str, Any]]:
        docs = self.metadata_store.query_docs("reports", "owner_id", owner_id)
        docs.sort(key=lambda r: r.get("created_at", ""), reverse=True)
        return docs

    # ------------------------------------------------------------------
    # AI Conversation History (Isolated per User + Dataset)
    # ------------------------------------------------------------------
    def get_conversation(self, owner_id: str, dataset_id: str) -> List[Dict[str, Any]]:
        doc_id = f"{assert_safe_segment(owner_id, 'owner')}__{assert_safe_segment(dataset_id, 'dataset')}"
        doc = self.metadata_store.read_doc("conversations", doc_id)
        return list(doc.get("messages", [])) if doc else []

    def append_conversation_turn(
        self,
        owner_id: str,
        dataset_id: str,
        question: str,
        answer: str,
        evidence: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        doc_id = f"{assert_safe_segment(owner_id, 'owner')}__{assert_safe_segment(dataset_id, 'dataset')}"
        existing = self.metadata_store.read_doc("conversations", doc_id) or {
            "owner_id": owner_id,
            "dataset_id": dataset_id,
            "messages": [],
        }
        messages = list(existing.get("messages", []))
        now = _utcnow_iso()
        messages.append({"role": "user", "content": question, "timestamp": now})
        messages.append(
            {
                "role": "assistant",
                "content": answer,
                "evidence": sanitize_for_json(evidence),
                "timestamp": now,
            }
        )
        messages = messages[-30:]
        existing["messages"] = messages
        existing["updated_at"] = now
        self.metadata_store.write_doc(
            "conversations", doc_id, sanitize_for_json(existing)
        )
        return messages

    def clear_conversation(self, owner_id: str, dataset_id: str) -> bool:
        doc_id = f"{assert_safe_segment(owner_id, 'owner')}__{assert_safe_segment(dataset_id, 'dataset')}"
        return self.metadata_store.delete_doc("conversations", doc_id)
