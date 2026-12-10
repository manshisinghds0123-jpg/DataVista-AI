"""Domain-independent intelligent data profiling and quality scoring engine."""

from __future__ import annotations

import datetime as dt
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.json_encoder import sanitize_for_json

_BOOL_LITERALS = {"true", "false", "yes", "no", "y", "n", "1", "0", "t", "f"}
_GEO_HINTS: Dict[str, Tuple[str, ...]] = {
    "country": ("country", "nation", "country_code", "iso_alpha", "iso3", "iso2"),
    "state": ("state", "province", "region_code", "state_code"),
    "city": ("city", "town", "municipality"),
    "latitude": ("lat", "latitude"),
    "longitude": ("lon", "lng", "long", "longitude"),
    "postal_code": ("zip", "zipcode", "postal", "postal_code", "postcode"),
}
_ID_NAME_HINTS = ("id", "uuid", "guid", "code", "sku", "order_no", "invoice_no", "account_no")
_CURRENCY_OR_NUMBER_RE = re.compile(r"^[\s$€£¥₹+-]*[\d,]+(\.\d+)?[\s%]*$")


def _detect_geo_role(col_name: str, series: pd.Series) -> Optional[str]:
    lower = col_name.strip().lower().replace("-", "_").replace(" ", "_")
    for role, keywords in _GEO_HINTS.items():
        if lower in keywords or any(lower.endswith(f"_{kw}") or lower.startswith(f"{kw}_") for kw in keywords):
            if role == "latitude":
                num = pd.to_numeric(series, errors="coerce").dropna()
                if len(num) > 0 and (num.between(-90, 90).mean() > 0.9):
                    return role
                return None
            if role == "longitude":
                num = pd.to_numeric(series, errors="coerce").dropna()
                if len(num) > 0 and (num.between(-180, 180).mean() > 0.9):
                    return role
                return None
            return role
    return None


def _looks_like_date_series(non_null: pd.Series) -> Tuple[bool, Optional[pd.Series]]:
    if len(non_null) == 0:
        return False, None
    sample = non_null.astype(str).str.strip()
    if len(sample) > 500:
        sample = sample.sample(500, random_state=42)

    # Reject pure numbers like "2023" or "12345" from being misclassified as epoch timestamps
    if sample.str.fullmatch(r"[+-]?\d+(\.\d+)?").mean() > 0.8:
        return False, None

    try:
        parsed_sample = pd.to_datetime(sample, errors="coerce", format="mixed")
    except Exception:
        parsed_sample = pd.to_datetime(sample, errors="coerce")

    success_rate = float(parsed_sample.notna().mean())
    if success_rate >= 0.80:
        try:
            full_parsed = pd.to_datetime(non_null.astype(str).str.strip(), errors="coerce", format="mixed")
        except Exception:
            full_parsed = pd.to_datetime(non_null.astype(str).str.strip(), errors="coerce")
        return True, full_parsed
    return False, None


def _looks_like_numeric_strings(non_null: pd.Series) -> Tuple[bool, float]:
    if len(non_null) == 0:
        return False, 0.0
    sample = non_null.astype(str).str.strip()
    if len(sample) > 500:
        sample = sample.sample(500, random_state=42)
    cleaned = (
        sample.str.replace(r"[$€£¥₹,\s%]", "", regex=True)
    )
    parsed = pd.to_numeric(cleaned, errors="coerce")
    ratio = float(parsed.notna().mean())
    return ratio >= 0.80, ratio


def _infer_semantic_type(col_name: str, series: pd.Series) -> Tuple[str, Optional[str], Dict[str, Any]]:
    """Infer domain-independent semantic type without modifying the underlying Series."""
    extra_hints: Dict[str, Any] = {}
    geo_role = _detect_geo_role(col_name, series)

    if pd.api.types.is_bool_dtype(series):
        return "boolean", geo_role, extra_hints

    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime", geo_role, extra_hints

    non_null = series.dropna()
    n_non_null = len(non_null)

    if pd.api.types.is_numeric_dtype(series):
        if n_non_null > 0:
            uniq = non_null.nunique(dropna=True)
            lower_name = col_name.lower().strip()
            # Binary 0/1 check only when not explicitly named as a metric
            if uniq <= 2 and set(non_null.unique()).issubset({0, 1, 0.0, 1.0}):
                if any(hint in lower_name for hint in ("is_", "has_", "flag", "active", "churn", "converted", "readmitted")):
                    return "boolean", geo_role, extra_hints
            if uniq == n_non_null and n_non_null >= 20 and pd.api.types.is_integer_dtype(series):
                if any(lower_name == h or lower_name.endswith(f"_{h}") for h in _ID_NAME_HINTS):
                    return "identifier", geo_role, extra_hints
        return "numeric", geo_role, extra_hints

    if n_non_null == 0:
        return "categorical", geo_role, extra_hints

    str_vals = non_null.astype(str).str.strip()
    lower_vals = str_vals.str.lower()
    unique_lower = set(lower_vals.unique())

    if unique_lower.issubset(_BOOL_LITERALS) and len(unique_lower) <= 2:
        return "boolean", geo_role, extra_hints

    is_date, _parsed_dates = _looks_like_date_series(non_null)
    if is_date:
        extra_hints["date_stored_as_string"] = True
        return "datetime", geo_role, extra_hints

    is_num_str, num_ratio = _looks_like_numeric_strings(non_null)
    if is_num_str:
        extra_hints["numeric_stored_as_string"] = True
        extra_hints["numeric_parse_ratio"] = round(num_ratio, 4)

    uniq_count = int(str_vals.nunique(dropna=True))
    uniq_ratio = uniq_count / max(1, n_non_null)
    avg_len = float(str_vals.str.len().mean())
    lower_name = col_name.lower().strip()

    if geo_role in {"country", "state", "city", "postal_code"}:
        return "geographic", geo_role, extra_hints

    if uniq_ratio > 0.90 and n_non_null >= 20:
        if any(lower_name == h or lower_name.endswith(f"_{h}") for h in _ID_NAME_HINTS):
            return "identifier", geo_role, extra_hints
        if avg_len > 35:
            return "text", geo_role, extra_hints
        return "identifier", geo_role, extra_hints

    if avg_len > 60 or (uniq_count > 50 and avg_len > 25):
        return "text", geo_role, extra_hints

    return "categorical", geo_role, extra_hints


def _detect_duplicate_columns(df: pd.DataFrame) -> List[List[str]]:
    """Detect groups of columns with identical series values."""
    if df.shape[1] < 2:
        return []
    signatures: Dict[int, List[str]] = {}
    for col in df.columns:
        # Fast hash of column values
        hashed = int(pd.util.hash_pandas_object(df[col], index=False).sum())
        signatures.setdefault(hashed, []).append(str(col))

    duplicate_groups: List[List[str]] = []
    for cols in signatures.values():
        if len(cols) > 1:
            base = df[cols[0]]
            matched = [cols[0]]
            for other in cols[1:]:
                if base.equals(df[other]):
                    matched.append(other)
            if len(matched) > 1:
                duplicate_groups.append(matched)
    return duplicate_groups


def _infer_date_granularity(dt_series: pd.Series) -> str:
    clean = dt_series.dropna().sort_values().drop_duplicates()
    if len(clean) < 3:
        return "insufficient_data"
    diffs = clean.diff().dropna().dt.total_seconds() / 86400.0
    if len(diffs) == 0:
        return "insufficient_data"
    med_days = float(diffs.median())
    if med_days < 0.9:
        return "sub_daily"
    if med_days <= 1.5:
        return "daily"
    if 5.5 <= med_days <= 8.5:
        return "weekly"
    if 26 <= med_days <= 32:
        return "monthly"
    if 85 <= med_days <= 95:
        return "quarterly"
    if 350 <= med_days <= 380:
        return "yearly"
    return "irregular"


def profile_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """Build a comprehensive statistical and data-quality profile of the DataFrame."""
    row_count, col_count = df.shape
    total_cells = max(1, row_count * col_count)
    total_missing = int(df.isna().sum().sum())
    missing_pct_overall = round((total_missing / total_cells) * 100.0, 2)

    duplicate_rows_count = int(df.duplicated().sum())
    duplicate_rows_pct = round((duplicate_rows_count / max(1, row_count)) * 100.0, 2)
    duplicate_column_groups = _detect_duplicate_columns(df)

    memory_mb = round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 4)

    columns_profile: List[Dict[str, Any]] = []
    type_counts: Dict[str, int] = {
        "numeric": 0,
        "categorical": 0,
        "datetime": 0,
        "boolean": 0,
        "text": 0,
        "identifier": 0,
        "geographic": 0,
    }
    numeric_cols: List[str] = []
    categorical_cols: List[str] = []
    datetime_cols: List[str] = []
    geo_cols: List[str] = []
    issue_penalty = 0.0

    for col in df.columns:
        col_str = str(col)
        series = df[col]
        missing_count = int(series.isna().sum())
        missing_pct = round((missing_count / max(1, row_count)) * 100.0, 2)
        non_null = series.dropna()
        unique_count = int(non_null.nunique(dropna=True))
        unique_pct = round((unique_count / max(1, len(non_null))) * 100.0, 2)

        semantic_type, geo_role, hints = _infer_semantic_type(col_str, series)
        type_counts[semantic_type] = type_counts.get(semantic_type, 0) + 1

        if semantic_type == "numeric":
            numeric_cols.append(col_str)
        elif semantic_type in {"categorical", "boolean"}:
            categorical_cols.append(col_str)
        elif semantic_type == "datetime":
            datetime_cols.append(col_str)
        elif semantic_type == "geographic":
            geo_cols.append(col_str)
            categorical_cols.append(col_str)

        quality_flags: List[str] = []
        if missing_pct >= 50:
            quality_flags.append("high_missingness")
            issue_penalty += 3.0
        elif missing_count > 0:
            quality_flags.append("has_missing_values")
            issue_penalty += min(1.5, missing_pct / 20.0)

        if unique_count <= 1 and row_count > 1:
            quality_flags.append("constant_or_empty")
            issue_penalty += 1.5

        col_info: Dict[str, Any] = {
            "name": col_str,
            "pandas_dtype": str(series.dtype),
            "semantic_type": semantic_type,
            "geo_role": geo_role,
            "non_null_count": int(len(non_null)),
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "unique_count": unique_count,
            "unique_pct": unique_pct,
            "quality_flags": quality_flags,
        }

        if hints.get("numeric_stored_as_string"):
            quality_flags.append("numeric_stored_as_string")
            issue_penalty += 1.5
        if hints.get("date_stored_as_string"):
            quality_flags.append("date_stored_as_string")

        # Numeric statistics
        if semantic_type == "numeric" and len(non_null) > 0:
            num_s = pd.to_numeric(non_null, errors="coerce").dropna()
            if len(num_s) > 0:
                q25 = float(num_s.quantile(0.25))
                q75 = float(num_s.quantile(0.75))
                iqr = q75 - q25
                lower_fence = q25 - 1.5 * iqr
                upper_fence = q75 + 1.5 * iqr
                outliers = int(((num_s < lower_fence) | (num_s > upper_fence)).sum()) if iqr > 0 else 0
                if outliers > 0:
                    quality_flags.append("potential_outliers")
                col_info["stats"] = {
                    "min": round(float(num_s.min()), 6),
                    "max": round(float(num_s.max()), 6),
                    "mean": round(float(num_s.mean()), 6),
                    "median": round(float(num_s.median()), 6),
                    "std": round(float(num_s.std(ddof=1)) if len(num_s) > 1 else 0.0, 6),
                    "sum": round(float(num_s.sum()), 6),
                    "q25": round(q25, 6),
                    "q75": round(q75, 6),
                    "iqr": round(iqr, 6),
                    "skewness": round(float(num_s.skew()) if len(num_s) > 2 else 0.0, 4),
                    "outlier_count": outliers,
                    "zero_count": int((num_s == 0).sum()),
                    "negative_count": int((num_s < 0).sum()),
                }

        # Categorical / Boolean / Geographic frequency distribution
        elif semantic_type in {"categorical", "boolean", "geographic"} and len(non_null) > 0:
            raw_strs = non_null.astype(str)
            trimmed_strs = raw_strs.str.strip()
            if not raw_strs.equals(trimmed_strs):
                quality_flags.append("leading_or_trailing_whitespace")
                issue_penalty += 1.0

            if trimmed_strs.nunique() != trimmed_strs.str.lower().nunique():
                quality_flags.append("inconsistent_casing")
                issue_penalty += 1.0

            vc = trimmed_strs.value_counts(dropna=True).head(15)
            col_info["top_values"] = [
                {
                    "value": str(idx),
                    "count": int(cnt),
                    "percentage": round((int(cnt) / len(non_null)) * 100.0, 2),
                }
                for idx, cnt in vc.items()
            ]

        # Datetime summary
        elif semantic_type == "datetime" and len(non_null) > 0:
            if pd.api.types.is_datetime64_any_dtype(series):
                dt_s = series.dropna()
            else:
                try:
                    dt_s = pd.to_datetime(non_null.astype(str).str.strip(), errors="coerce", format="mixed").dropna()
                except Exception:
                    dt_s = pd.to_datetime(non_null.astype(str).str.strip(), errors="coerce").dropna()

            if len(dt_s) > 0:
                min_d = dt_s.min()
                max_d = dt_s.max()
                span_days = int((max_d - min_d).days)
                col_info["date_range"] = {
                    "min": min_d.isoformat(),
                    "max": max_d.isoformat(),
                    "span_days": span_days,
                    "granularity": _infer_date_granularity(dt_s),
                }

        # Text / Identifier summary
        elif len(non_null) > 0:
            str_s = non_null.astype(str)
            lengths = str_s.str.len()
            col_info["text_stats"] = {
                "avg_length": round(float(lengths.mean()), 2),
                "max_length": int(lengths.max()),
                "sample_values": [str(v) for v in str_s.head(5).tolist()],
            }

        columns_profile.append(col_info)

    # Relationships discovery (numeric-numeric correlations + cat-numeric variance hints)
    relationships: List[Dict[str, Any]] = []
    if len(numeric_cols) >= 2:
        num_df = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
        corr = num_df.corr(method="pearson")
        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                c1, c2 = numeric_cols[i], numeric_cols[j]
                val = corr.loc[c1, c2]
                if pd.notna(val) and abs(float(val)) >= 0.45:
                    relationships.append(
                        {
                            "type": "numeric_correlation",
                            "column_a": c1,
                            "column_b": c2,
                            "pearson_r": round(float(val), 4),
                            "strength": "strong" if abs(float(val)) >= 0.7 else "moderate",
                            "direction": "positive" if float(val) > 0 else "negative",
                        }
                    )
        relationships.sort(key=lambda r: abs(r["pearson_r"]), reverse=True)

    # Data quality score (0-100)
    completeness_score = max(0.0, 100.0 - missing_pct_overall * 1.5)
    uniqueness_score = max(0.0, 100.0 - duplicate_rows_pct * 2.0 - len(duplicate_column_groups) * 5.0)
    consistency_score = max(0.0, 100.0 - min(40.0, issue_penalty))
    overall_quality = round(
        0.45 * completeness_score + 0.25 * uniqueness_score + 0.30 * consistency_score, 1
    )

    return sanitize_for_json(
        {
            "summary": {
                "row_count": int(row_count),
                "column_count": int(col_count),
                "total_cells": int(total_cells),
                "missing_cells": total_missing,
                "missing_pct": missing_pct_overall,
                "duplicate_rows": duplicate_rows_count,
                "duplicate_rows_pct": duplicate_rows_pct,
                "duplicate_column_groups": duplicate_column_groups,
                "memory_mb": memory_mb,
                "type_breakdown": type_counts,
                "numeric_columns": numeric_cols,
                "categorical_columns": categorical_cols,
                "datetime_columns": datetime_cols,
                "geographic_columns": geo_cols,
            },
            "quality": {
                "overall_score": overall_quality,
                "completeness_score": round(completeness_score, 1),
                "uniqueness_score": round(uniqueness_score, 1),
                "consistency_score": round(consistency_score, 1),
                "grade": (
                    "Excellent"
                    if overall_quality >= 90
                    else "Good"
                    if overall_quality >= 75
                    else "Fair"
                    if overall_quality >= 55
                    else "Needs Cleaning"
                ),
            },
            "columns": columns_profile,
            "relationships": relationships[:15],
        }
    )
