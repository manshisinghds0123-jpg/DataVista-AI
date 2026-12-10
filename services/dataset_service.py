"""Dataset lifecycle service: upload, multi-sheet Excel, profiling, pagination preview, and non-destructive cleaning."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any, Dict, List, Optional

import pandas as pd
from werkzeug.datastructures import FileStorage

from authentication.decorators import verify_ownership
from data_processing.cleaner import apply_cleaning_plan, generate_cleaning_suggestions
from data_processing.loader import list_excel_sheets, load_dataset_bytes
from data_processing.profiler import profile_dataframe
from data_processing.validator import validate_uploaded_file
from database.repository import DataRepository
from utils.cache import AnalyticsCache
from utils.errors import BadRequestError, NotFoundError, PayloadTooLargeError
from utils.json_encoder import sanitize_for_json


def _utcnow_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


class DatasetService:
    def __init__(
        self,
        repository: DataRepository,
        cache: AnalyticsCache,
        config: Dict[str, Any],
    ) -> None:
        self._repo = repository
        self._cache = cache
        self._config = config

    def _get_owned_record(self, user_id: str, dataset_id: str) -> Dict[str, Any]:
        record = self._repo.get_dataset_record(dataset_id)
        if not record:
            raise NotFoundError(f"Dataset '{dataset_id}' was not found.")
        verify_ownership(record, user_id)
        return record

    def load_owned_dataframe(
        self, user_id: str, dataset_id: str, version: str = "cleaned"
    ) -> tuple[Dict[str, Any], pd.DataFrame]:
        record = self._get_owned_record(user_id, dataset_id)
        df = self._repo.load_dataframe_version(user_id, dataset_id, version=version)
        if df is None:
            raise NotFoundError(f"Data payload for dataset '{dataset_id}' ({version}) was not found.")
        return record, df

    def upload_dataset(
        self,
        user_id: str,
        file_storage: FileStorage,
        *,
        sheet_name: Optional[str] = None,
        title: Optional[str] = None,
    ) -> Dict[str, Any]:
        validated = validate_uploaded_file(
            file_storage,
            allowed_extensions=self._config["ALLOWED_EXTENSIONS"],
            max_size_bytes=self._config["MAX_CONTENT_LENGTH"],
        )

        loaded = load_dataset_bytes(
            validated.raw_bytes,
            validated.extension,
            sheet_name=sheet_name,
        )

        max_rows = int(self._config.get("MAX_ROWS_FOR_FULL_COMPUTE", 250000))
        if len(loaded.dataframe) > max_rows:
            raise PayloadTooLargeError(
                f"Dataset contains {len(loaded.dataframe):,} rows, which exceeds the configured limit of {max_rows:,} rows."
            )

        dataset_id = f"ds_{uuid.uuid4().hex[:12]}"
        raw_blob_path = self._repo.save_raw_upload(
            user_id, dataset_id, validated.filename, validated.raw_bytes
        )

        # Preserve original raw DataFrame AND initialize cleaned DataFrame separately
        self._repo.save_dataframe_version(user_id, dataset_id, "raw", loaded.dataframe)
        self._repo.save_dataframe_version(user_id, dataset_id, "cleaned", loaded.dataframe)

        profile = profile_dataframe(loaded.dataframe)
        suggestions = generate_cleaning_suggestions(loaded.dataframe, profile)

        now = _utcnow_iso()
        record = sanitize_for_json(
            {
                "dataset_id": dataset_id,
                "owner_id": user_id,
                "title": (title or validated.filename).strip(),
                "original_filename": validated.filename,
                "format": validated.extension,
                "mime_type": validated.mime_type,
                "size_bytes": validated.size_bytes,
                "encoding": loaded.encoding,
                "delimiter": loaded.delimiter,
                "sheet_names": loaded.sheet_names,
                "selected_sheet": loaded.selected_sheet,
                "duplicate_column_headers": loaded.duplicate_column_headers,
                "load_warnings": loaded.warnings,
                "raw_blob_path": raw_blob_path,
                "version_tag": 1,
                "has_cleaned_changes": False,
                "cleaning_history": [],
                "row_count": profile["summary"]["row_count"],
                "column_count": profile["summary"]["column_count"],
                "quality_score": profile["quality"]["overall_score"],
                "profile": profile,
                "cleaning_suggestions": suggestions,
                "created_at": now,
                "updated_at": now,
            }
        )
        self._repo.save_dataset_record(record)
        return record

    def list_datasets(
        self, user_id: str, page: int = 1, page_size: int = 20
    ) -> Dict[str, Any]:
        all_docs = self._repo.list_user_datasets(user_id)
        page = max(1, page)
        page_size = max(1, min(100, page_size))
        total = len(all_docs)
        start = (page - 1) * page_size
        items = []
        for doc in all_docs[start : start + page_size]:
            items.append(
                {
                    "dataset_id": doc["dataset_id"],
                    "title": doc.get("title"),
                    "original_filename": doc.get("original_filename"),
                    "format": doc.get("format"),
                    "size_bytes": doc.get("size_bytes"),
                    "row_count": doc.get("row_count"),
                    "column_count": doc.get("column_count"),
                    "quality_score": doc.get("quality_score"),
                    "selected_sheet": doc.get("selected_sheet"),
                    "sheet_names": doc.get("sheet_names", []),
                    "has_cleaned_changes": doc.get("has_cleaned_changes", False),
                    "created_at": doc.get("created_at"),
                    "updated_at": doc.get("updated_at"),
                }
            )
        return sanitize_for_json(
            {
                "items": items,
                "pagination": {
                    "page": page,
                    "page_size": page_size,
                    "total_items": total,
                    "total_pages": max(1, (total + page_size - 1) // page_size),
                },
            }
        )

    def get_dataset_details(self, user_id: str, dataset_id: str) -> Dict[str, Any]:
        return self._get_owned_record(user_id, dataset_id)

    def list_sheets(self, user_id: str, dataset_id: str) -> Dict[str, Any]:
        record = self._get_owned_record(user_id, dataset_id)
        if record.get("format") not in {"xlsx", "xls"}:
            return {
                "dataset_id": dataset_id,
                "is_excel": False,
                "sheet_names": [],
                "selected_sheet": None,
            }
        raw_bytes = self._repo.load_raw_upload(record["raw_blob_path"])
        if raw_bytes is None:
            raise NotFoundError("Original Excel workbook could not be found.")
        sheets = list_excel_sheets(raw_bytes, record["format"])
        return {
            "dataset_id": dataset_id,
            "is_excel": True,
            "sheet_names": sheets,
            "selected_sheet": record.get("selected_sheet"),
        }

    def select_sheet(
        self, user_id: str, dataset_id: str, sheet_name: str
    ) -> Dict[str, Any]:
        record = self._get_owned_record(user_id, dataset_id)
        if record.get("format") not in {"xlsx", "xls"}:
            raise BadRequestError("Sheet selection is only supported for Excel workbooks.")
        raw_bytes = self._repo.load_raw_upload(record["raw_blob_path"])
        if raw_bytes is None:
            raise NotFoundError("Original Excel workbook could not be found.")

        loaded = load_dataset_bytes(raw_bytes, record["format"], sheet_name=sheet_name)
        self._repo.save_dataframe_version(user_id, dataset_id, "raw", loaded.dataframe)
        self._repo.save_dataframe_version(user_id, dataset_id, "cleaned", loaded.dataframe)

        profile = profile_dataframe(loaded.dataframe)
        suggestions = generate_cleaning_suggestions(loaded.dataframe, profile)

        record["selected_sheet"] = loaded.selected_sheet
        record["sheet_names"] = loaded.sheet_names
        record["version_tag"] = int(record.get("version_tag", 1)) + 1
        record["has_cleaned_changes"] = False
        record["cleaning_history"] = []
        record["row_count"] = profile["summary"]["row_count"]
        record["column_count"] = profile["summary"]["column_count"]
        record["quality_score"] = profile["quality"]["overall_score"]
        record["profile"] = profile
        record["cleaning_suggestions"] = suggestions
        record["updated_at"] = _utcnow_iso()

        self._repo.save_dataset_record(record)
        self._cache.invalidate_prefix(f"{user_id}:{dataset_id}:")
        return sanitize_for_json(record)

    def preview_dataset(
        self,
        user_id: str,
        dataset_id: str,
        *,
        version: str = "cleaned",
        page: int = 1,
        page_size: int = 50,
    ) -> Dict[str, Any]:
        if version not in {"raw", "cleaned"}:
            raise BadRequestError("Parameter 'version' must be 'raw' or 'cleaned'.")
        record, df = self.load_owned_dataframe(user_id, dataset_id, version=version)

        max_ps = int(self._config.get("MAX_PREVIEW_PAGE_SIZE", 200))
        page = max(1, page)
        page_size = max(1, min(max_ps, page_size))
        total_rows = int(len(df))
        start = (page - 1) * page_size
        slice_df = df.iloc[start : start + page_size]

        return sanitize_for_json(
            {
                "dataset_id": dataset_id,
                "version": version,
                "columns": [str(c) for c in df.columns.tolist()],
                "rows": slice_df.to_dict(orient="records"),
                "pagination": {
                    "page": page,
                    "page_size": page_size,
                    "total_rows": total_rows,
                    "total_pages": max(1, (total_rows + page_size - 1) // page_size),
                },
                "has_cleaned_changes": record.get("has_cleaned_changes", False),
            }
        )

    def get_profile(
        self, user_id: str, dataset_id: str, version: str = "cleaned"
    ) -> Dict[str, Any]:
        record = self._get_owned_record(user_id, dataset_id)
        if version == "raw":
            _, raw_df = self.load_owned_dataframe(user_id, dataset_id, version="raw")
            raw_profile = profile_dataframe(raw_df)
            raw_suggestions = generate_cleaning_suggestions(raw_df, raw_profile)
            return sanitize_for_json(
                {
                    "dataset_id": dataset_id,
                    "version": "raw",
                    "profile": raw_profile,
                    "cleaning_suggestions": raw_suggestions,
                    "cleaning_history": record.get("cleaning_history", []),
                }
            )
        return sanitize_for_json(
            {
                "dataset_id": dataset_id,
                "version": "cleaned",
                "profile": record.get("profile"),
                "cleaning_suggestions": record.get("cleaning_suggestions", []),
                "cleaning_history": record.get("cleaning_history", []),
                "has_cleaned_changes": record.get("has_cleaned_changes", False),
            }
        )

    def get_quality_report(
        self, user_id: str, dataset_id: str, version: str = "cleaned"
    ) -> Dict[str, Any]:
        profile_bundle = self.get_profile(user_id, dataset_id, version=version)
        profile = profile_bundle["profile"]
        summary = profile.get("summary", {})
        columns_with_issues = [
            {
                "column": c["name"],
                "semantic_type": c["semantic_type"],
                "missing_count": c["missing_count"],
                "missing_pct": c["missing_pct"],
                "quality_flags": c.get("quality_flags", []),
            }
            for c in profile.get("columns", [])
            if c.get("quality_flags") or c.get("missing_count", 0) > 0
        ]
        return sanitize_for_json(
            {
                "dataset_id": dataset_id,
                "version": version,
                "quality": profile.get("quality", {}),
                "summary": {
                    "row_count": summary.get("row_count", 0),
                    "column_count": summary.get("column_count", 0),
                    "missing_cells": summary.get("missing_cells", 0),
                    "missing_pct": summary.get("missing_pct", 0),
                    "duplicate_rows": summary.get("duplicate_rows", 0),
                    "duplicate_rows_pct": summary.get("duplicate_rows_pct", 0),
                    "duplicate_column_groups": summary.get("duplicate_column_groups", []),
                },
                "columns_with_issues": columns_with_issues,
                "cleaning_suggestions": profile_bundle.get("cleaning_suggestions", []),
                "cleaning_history": profile_bundle.get("cleaning_history", []),
            }
        )

    def preview_cleaning(
        self,
        user_id: str,
        dataset_id: str,
        operations: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Dry-run cleaning operations and preview impact without mutating stored data."""
        record, current_df = self.load_owned_dataframe(user_id, dataset_id, version="cleaned")
        before_profile = record.get("profile") or profile_dataframe(current_df)
        preview_df, audit_entries = apply_cleaning_plan(current_df, operations)
        after_profile = profile_dataframe(preview_df)

        return sanitize_for_json(
            {
                "dataset_id": dataset_id,
                "preview_only": True,
                "planned_operations": audit_entries,
                "before": {
                    "row_count": before_profile["summary"]["row_count"],
                    "column_count": before_profile["summary"]["column_count"],
                    "missing_cells": before_profile["summary"]["missing_cells"],
                    "duplicate_rows": before_profile["summary"]["duplicate_rows"],
                    "quality_score": before_profile["quality"]["overall_score"],
                },
                "after": {
                    "row_count": after_profile["summary"]["row_count"],
                    "column_count": after_profile["summary"]["column_count"],
                    "missing_cells": after_profile["summary"]["missing_cells"],
                    "duplicate_rows": after_profile["summary"]["duplicate_rows"],
                    "quality_score": after_profile["quality"]["overall_score"],
                },
                "sample_columns": [str(c) for c in preview_df.columns.tolist()],
                "sample_rows": preview_df.head(25).to_dict(orient="records"),
            }
        )

    def apply_cleaning(
        self,
        user_id: str,
        dataset_id: str,
        operations: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        record, current_df = self.load_owned_dataframe(user_id, dataset_id, version="cleaned")
        cleaned_df, audit_entries = apply_cleaning_plan(current_df, operations)

        # Save cleaned version separately — original 'raw' remains untouched
        self._repo.save_dataframe_version(user_id, dataset_id, "cleaned", cleaned_df)
        new_profile = profile_dataframe(cleaned_df)
        new_suggestions = generate_cleaning_suggestions(cleaned_df, new_profile)

        history = list(record.get("cleaning_history", []))
        history.extend(audit_entries)

        record["version_tag"] = int(record.get("version_tag", 1)) + 1
        record["has_cleaned_changes"] = True
        record["cleaning_history"] = history
        record["row_count"] = new_profile["summary"]["row_count"]
        record["column_count"] = new_profile["summary"]["column_count"]
        record["quality_score"] = new_profile["quality"]["overall_score"]
        record["profile"] = new_profile
        record["cleaning_suggestions"] = new_suggestions
        record["updated_at"] = _utcnow_iso()

        self._repo.save_dataset_record(record)
        self._cache.invalidate_prefix(f"{user_id}:{dataset_id}:")

        return sanitize_for_json(
            {
                "dataset_id": dataset_id,
                "applied_operations": audit_entries,
                "cleaning_history": history,
                "profile": new_profile,
                "cleaning_suggestions": new_suggestions,
            }
        )

    def reset_to_raw(self, user_id: str, dataset_id: str) -> Dict[str, Any]:
        record, raw_df = self.load_owned_dataframe(user_id, dataset_id, version="raw")
        self._repo.save_dataframe_version(user_id, dataset_id, "cleaned", raw_df)
        profile = profile_dataframe(raw_df)
        suggestions = generate_cleaning_suggestions(raw_df, profile)

        record["version_tag"] = int(record.get("version_tag", 1)) + 1
        record["has_cleaned_changes"] = False
        record["cleaning_history"] = []
        record["row_count"] = profile["summary"]["row_count"]
        record["column_count"] = profile["summary"]["column_count"]
        record["quality_score"] = profile["quality"]["overall_score"]
        record["profile"] = profile
        record["cleaning_suggestions"] = suggestions
        record["updated_at"] = _utcnow_iso()

        self._repo.save_dataset_record(record)
        self._cache.invalidate_prefix(f"{user_id}:{dataset_id}:")
        return sanitize_for_json(
            {
                "dataset_id": dataset_id,
                "reset": True,
                "profile": profile,
                "cleaning_suggestions": suggestions,
            }
        )

    def delete_dataset(self, user_id: str, dataset_id: str) -> None:
        self._get_owned_record(user_id, dataset_id)
        deleted = self._repo.delete_dataset_record(user_id, dataset_id)
        if not deleted:
            raise NotFoundError(f"Dataset '{dataset_id}' was not found.")
        self._cache.invalidate_prefix(f"{user_id}:{dataset_id}:")
