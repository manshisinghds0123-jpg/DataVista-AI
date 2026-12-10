"""Extensible dataset loader supporting CSV (auto-encoding/delimiter), multi-sheet Excel, and structured JSON."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import chardet
import pandas as pd

from utils.errors import BadRequestError, UnprocessableEntityError


@dataclass
class LoadedDataset:
    dataframe: pd.DataFrame
    format: str
    encoding: Optional[str] = None
    delimiter: Optional[str] = None
    sheet_names: List[str] = field(default_factory=list)
    selected_sheet: Optional[str] = None
    duplicate_column_headers: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def detect_text_encoding(raw_bytes: bytes) -> str:
    """Detect text encoding reliably using BOM checks and chardet."""
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"

    sample = raw_bytes[: min(len(raw_bytes), 131072)]
    detected = chardet.detect(sample)
    enc = (detected.get("encoding") or "utf-8").lower()
    confidence = float(detected.get("confidence") or 0.0)

    if enc == "ascii" or confidence < 0.55:
        for candidate in ("utf-8", "cp1252", "latin-1"):
            try:
                sample.decode(candidate)
                return candidate
            except UnicodeDecodeError:
                continue
    return enc


def _sniff_csv_delimiter(sample_text: str) -> str:
    lines = [ln for ln in sample_text.splitlines()[:20] if ln.strip()]
    if not lines:
        return ","
    snippet = "\n".join(lines)
    try:
        dialect = csv.Sniffer().sniff(snippet, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        counts = {sep: lines[0].count(sep) for sep in (",", ";", "\t", "|")}
        best_sep = max(counts, key=counts.get)
        return best_sep if counts[best_sep] > 0 else ","


def _disambiguate_columns(raw_columns: List[Any]) -> tuple[List[str], List[str]]:
    """Ensure unique, non-empty string column names while tracking original duplicates."""
    seen: Dict[str, int] = {}
    duplicates: List[str] = []
    final_cols: List[str] = []

    for idx, col in enumerate(raw_columns):
        name = str(col).strip() if col is not None and str(col).strip() != "" else f"column_{idx + 1}"
        if name.startswith("Unnamed:"):
            name = f"column_{idx + 1}"
        if name in seen:
            seen[name] += 1
            duplicates.append(name)
            final_cols.append(f"{name}_{seen[name]}")
        else:
            seen[name] = 0
            final_cols.append(name)
    return final_cols, duplicates


def _finalize_dataframe(
    df: pd.DataFrame,
    warnings: List[str],
) -> tuple[pd.DataFrame, List[str]]:
    if df is None or df.empty and len(df.columns) == 0:
        raise BadRequestError("Dataset contains no columns or rows.")

    if len(df) == 0:
        raise BadRequestError("Dataset contains headers only and 0 data rows.")

    # Drop completely empty unnamed trailing rows if any
    df = df.dropna(how="all").reset_index(drop=True)
    if len(df) == 0:
        raise BadRequestError("Dataset contains only empty rows.")

    new_cols, dup_headers = _disambiguate_columns(list(df.columns))
    if dup_headers:
        warnings.append(
            f"Duplicate column headers detected and renamed: {', '.join(sorted(set(dup_headers)))}."
        )
    df.columns = new_cols
    return df, dup_headers


def load_csv(raw_bytes: bytes, **_kwargs: Any) -> LoadedDataset:
    encoding = detect_text_encoding(raw_bytes)
    try:
        text = raw_bytes.decode(encoding)
    except UnicodeDecodeError:
        encoding = "latin-1"
        text = raw_bytes.decode("latin-1", errors="replace")

    if not text.strip():
        raise BadRequestError("CSV file contains no readable data.")

    delimiter = _sniff_csv_delimiter(text)
    warnings: List[str] = []

    try:
        # Read without mangling duplicate column names automatically via header inspection first
        df = pd.read_csv(
            io.StringIO(text),
            sep=delimiter,
            keep_default_na=True,
            na_values=["", "NA", "N/A", "null", "NULL", "None", "nan", "NaN", "?"],
        )
    except pd.errors.EmptyDataError as exc:
        raise BadRequestError("CSV file is empty or cannot be parsed.") from exc
    except Exception as exc:
        raise UnprocessableEntityError(f"Failed to parse CSV file: {exc}") from exc

    # Re-read raw header row if pandas appended .1/.2 so we can accurately report duplicate headers
    try:
        first_row = next(csv.reader(io.StringIO(text), delimiter=delimiter))
        if len(first_row) == len(df.columns):
            df.columns = first_row
    except Exception:
        pass

    df, dup_headers = _finalize_dataframe(df, warnings)
    return LoadedDataset(
        dataframe=df,
        format="csv",
        encoding=encoding,
        delimiter=delimiter,
        duplicate_column_headers=dup_headers,
        warnings=warnings,
    )


def list_excel_sheets(raw_bytes: bytes, extension: str) -> List[str]:
    engine = "openpyxl" if extension == "xlsx" else "xlrd"
    try:
        excel_file = pd.ExcelFile(io.BytesIO(raw_bytes), engine=engine)
        return list(excel_file.sheet_names)
    except Exception as exc:
        raise UnprocessableEntityError(f"Corrupted or unreadable Excel workbook: {exc}") from exc


def load_excel(
    raw_bytes: bytes,
    extension: str = "xlsx",
    sheet_name: Optional[str] = None,
    **_kwargs: Any,
) -> LoadedDataset:
    engine = "openpyxl" if extension == "xlsx" else "xlrd"
    try:
        excel_file = pd.ExcelFile(io.BytesIO(raw_bytes), engine=engine)
    except Exception as exc:
        raise UnprocessableEntityError(f"Corrupted or unreadable Excel workbook: {exc}") from exc

    sheet_names = list(excel_file.sheet_names)
    if not sheet_names:
        raise BadRequestError("Excel workbook contains no worksheets.")

    target_sheet = sheet_name or sheet_names[0]
    if target_sheet not in sheet_names:
        raise BadRequestError(
            f"Requested sheet '{target_sheet}' not found. Available sheets: {', '.join(sheet_names)}."
        )

    try:
        df = excel_file.parse(sheet_name=target_sheet)
    except Exception as exc:
        raise UnprocessableEntityError(
            f"Failed to read sheet '{target_sheet}': {exc}"
        ) from exc

    warnings: List[str] = []
    df, dup_headers = _finalize_dataframe(df, warnings)
    return LoadedDataset(
        dataframe=df,
        format=extension,
        sheet_names=sheet_names,
        selected_sheet=target_sheet,
        duplicate_column_headers=dup_headers,
        warnings=warnings,
    )


def _extract_json_records(parsed: Any) -> pd.DataFrame:
    if isinstance(parsed, list):
        if not parsed:
            raise BadRequestError("JSON array is empty.")
        if all(isinstance(item, dict) for item in parsed):
            return pd.json_normalize(parsed, sep=".")
        return pd.DataFrame({"value": parsed})

    if isinstance(parsed, dict):
        if not parsed:
            raise BadRequestError("JSON object is empty.")

        # Look for common record-array wrappers first
        for key in ("data", "records", "rows", "items", "results", "entries", "dataset"):
            candidate = parsed.get(key)
            if isinstance(candidate, list) and candidate:
                if all(isinstance(item, dict) for item in candidate):
                    return pd.json_normalize(candidate, sep=".")
                return pd.DataFrame({key: candidate})

        # Any key holding a non-empty list of dicts
        for key, val in parsed.items():
            if isinstance(val, list) and val and all(isinstance(item, dict) for item in val):
                return pd.json_normalize(val, sep=".")

        # Column-oriented dict {"colA": [...], "colB": [...]}
        list_values = [v for v in parsed.values() if isinstance(v, list)]
        if list_values and len(list_values) == len(parsed):
            lengths = {len(v) for v in list_values}
            if len(lengths) == 1:
                return pd.DataFrame(parsed)

        # Single flat record object
        return pd.json_normalize([parsed], sep=".")

    raise BadRequestError("JSON root must be an array of objects or a structured object.")


def load_json(raw_bytes: bytes, **_kwargs: Any) -> LoadedDataset:
    encoding = detect_text_encoding(raw_bytes)
    try:
        text = raw_bytes.decode(encoding)
    except UnicodeDecodeError:
        encoding = "utf-8"
        text = raw_bytes.decode("utf-8", errors="replace")

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise BadRequestError(f"Malformed JSON file: {exc.msg} (line {exc.lineno}).") from exc

    df = _extract_json_records(parsed)
    warnings: List[str] = []
    df, dup_headers = _finalize_dataframe(df, warnings)
    return LoadedDataset(
        dataframe=df,
        format="json",
        encoding=encoding,
        duplicate_column_headers=dup_headers,
        warnings=warnings,
    )


LoaderFn = Callable[..., LoadedDataset]

LOADER_REGISTRY: Dict[str, LoaderFn] = {
    "csv": load_csv,
    "xlsx": lambda raw_bytes, **kw: load_excel(raw_bytes, extension="xlsx", **kw),
    "xls": lambda raw_bytes, **kw: load_excel(raw_bytes, extension="xls", **kw),
    "json": load_json,
}


def load_dataset_bytes(
    raw_bytes: bytes,
    extension: str,
    sheet_name: Optional[str] = None,
) -> LoadedDataset:
    """Dispatch dataset loading via extensible format registry."""
    ext = extension.lower().lstrip(".")
    loader = LOADER_REGISTRY.get(ext)
    if loader is None:
        raise BadRequestError(f"No dataset loader registered for format '.{ext}'.")
    return loader(raw_bytes, sheet_name=sheet_name)
