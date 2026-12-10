"""Non-destructive data cleaning suggestion generator and transformation pipeline."""

from __future__ import annotations

import datetime as dt
import re
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from utils.errors import BadRequestError
from utils.json_encoder import sanitize_for_json


def generate_cleaning_suggestions(
    df: pd.DataFrame, profile: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Inspect dataset and profile to recommend safe, user-approved cleaning operations."""
    suggestions: List[Dict[str, Any]] = []
    summary = profile.get("summary", {})

    dup_rows = int(summary.get("duplicate_rows", 0))
    if dup_rows > 0:
        suggestions.append(
            {
                "id": "sug_remove_duplicates",
                "operation": "remove_duplicates",
                "column": None,
                "severity": "medium" if dup_rows < 10 else "high",
                "title": f"Remove {dup_rows} duplicate row(s)",
                "description": (
                    f"Detected {dup_rows} exact duplicate rows ({summary.get('duplicate_rows_pct', 0)}%). "
                    "Removing duplicates prevents double-counting in totals and averages."
                ),
                "affected_count": dup_rows,
                "recommended_auto_select": True,
                "params": {},
            }
        )

    dup_col_groups = summary.get("duplicate_column_groups", [])
    for idx, group in enumerate(dup_col_groups):
        suggestions.append(
            {
                "id": f"sug_dup_cols_{idx}",
                "operation": "drop_columns",
                "column": group[1],
                "severity": "low",
                "title": f"Remove redundant duplicate column '{group[1]}'",
                "description": f"Column '{group[1]}' contains identical values to '{group[0]}'.",
                "affected_count": len(df),
                "recommended_auto_select": False,
                "params": {"columns": group[1:]},
            }
        )

    for col_info in profile.get("columns", []):
        col = col_info["name"]
        flags = set(col_info.get("quality_flags", []))
        sem_type = col_info.get("semantic_type")
        missing_count = int(col_info.get("missing_count", 0))
        missing_pct = float(col_info.get("missing_pct", 0.0))

        if "leading_or_trailing_whitespace" in flags:
            suggestions.append(
                {
                    "id": f"sug_trim_{col}",
                    "operation": "trim_whitespace",
                    "column": col,
                    "severity": "low",
                    "title": f"Trim extra whitespace in '{col}'",
                    "description": f"Values in '{col}' have leading or trailing spaces that can split identical categories.",
                    "affected_count": int(col_info.get("non_null_count", 0)),
                    "recommended_auto_select": True,
                    "params": {"columns": [col]},
                }
            )

        if "inconsistent_casing" in flags:
            suggestions.append(
                {
                    "id": f"sug_case_{col}",
                    "operation": "normalize_case",
                    "column": col,
                    "severity": "medium",
                    "title": f"Standardize inconsistent capitalization in '{col}'",
                    "description": (
                        f"'{col}' contains values differing only by letter case (e.g., 'Retail' vs 'retail'). "
                        "Standardizing to Title Case merges split groups."
                    ),
                    "affected_count": int(col_info.get("non_null_count", 0)),
                    "recommended_auto_select": True,
                    "params": {"column": col, "case": "title"},
                }
            )

        if "numeric_stored_as_string" in flags:
            suggestions.append(
                {
                    "id": f"sug_coerce_num_{col}",
                    "operation": "coerce_numeric",
                    "column": col,
                    "severity": "high",
                    "title": f"Convert '{col}' from text to numeric",
                    "description": (
                        f"'{col}' is stored as text (likely containing currency symbols, commas, or '%') "
                        "but parses cleanly as numeric values."
                    ),
                    "affected_count": int(col_info.get("non_null_count", 0)),
                    "recommended_auto_select": True,
                    "params": {"column": col},
                }
            )

        if "date_stored_as_string" in flags:
            suggestions.append(
                {
                    "id": f"sug_parse_date_{col}",
                    "operation": "parse_dates",
                    "column": col,
                    "severity": "high",
                    "title": f"Parse '{col}' into standardized datetime format",
                    "description": f"Converting '{col}' to true datetime unlocks trend and time-series analysis.",
                    "affected_count": int(col_info.get("non_null_count", 0)),
                    "recommended_auto_select": True,
                    "params": {"column": col},
                }
            )

        if missing_count > 0:
            if missing_pct >= 70.0:
                suggestions.append(
                    {
                        "id": f"sug_drop_col_{col}",
                        "operation": "drop_columns",
                        "column": col,
                        "severity": "high",
                        "title": f"Consider dropping '{col}' ({missing_pct}% missing)",
                        "description": f"'{col}' is missing {missing_pct}% of its values and may distort analysis.",
                        "affected_count": missing_count,
                        "recommended_auto_select": False,
                        "params": {"columns": [col]},
                    }
                )
            elif sem_type == "numeric":
                skew = abs(float(col_info.get("stats", {}).get("skewness", 0.0)))
                strategy = "median" if skew > 1.0 else "mean"
                suggestions.append(
                    {
                        "id": f"sug_impute_{col}",
                        "operation": "fill_missing",
                        "column": col,
                        "severity": "medium",
                        "title": f"Fill {missing_count} missing value(s) in '{col}' using {strategy}",
                        "description": (
                            f"Using {strategy} preserves dataset rows without altering central tendency."
                        ),
                        "affected_count": missing_count,
                        "recommended_auto_select": False,
                        "params": {"column": col, "strategy": strategy},
                    }
                )
            elif sem_type in {"categorical", "boolean", "geographic"}:
                suggestions.append(
                    {
                        "id": f"sug_impute_{col}",
                        "operation": "fill_missing",
                        "column": col,
                        "severity": "low",
                        "title": f"Fill {missing_count} missing value(s) in '{col}' with 'Unknown' or mode",
                        "description": "Explicitly labeling or imputing missing categories avoids silent row drops.",
                        "affected_count": missing_count,
                        "recommended_auto_select": False,
                        "params": {"column": col, "strategy": "constant", "fill_value": "Unknown"},
                    }
                )

        if "potential_outliers" in flags and sem_type == "numeric":
            outlier_cnt = int(col_info.get("stats", {}).get("outlier_count", 0))
            suggestions.append(
                {
                    "id": f"sug_outliers_{col}",
                    "operation": "cap_outliers_iqr",
                    "column": col,
                    "severity": "low",
                    "title": f"Review or cap {outlier_cnt} IQR outlier(s) in '{col}'",
                    "description": (
                        f"Detected {outlier_cnt} extreme values outside 1.5*IQR in '{col}'. "
                        "Only cap if these are data-entry errors rather than legitimate extremes."
                    ),
                    "affected_count": outlier_cnt,
                    "recommended_auto_select": False,
                    "params": {"column": col, "factor": 1.5},
                }
            )

    return sanitize_for_json(suggestions)


def apply_cleaning_plan(
    df: pd.DataFrame,
    operations: List[Dict[str, Any]],
) -> tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Apply an explicit list of cleaning operations to a copy of the DataFrame."""
    if not isinstance(operations, list) or not operations:
        raise BadRequestError("At least one cleaning operation must be specified.")

    cleaned = df.copy(deep=True)
    audit_log: List[Dict[str, Any]] = []
    timestamp = dt.datetime.now(dt.timezone.utc).isoformat()

    for op_spec in operations:
        if not isinstance(op_spec, dict) or not op_spec.get("operation"):
            raise BadRequestError("Each cleaning step must specify an 'operation' field.")

        op_name = str(op_spec["operation"]).strip()
        params = dict(op_spec.get("params") or {})
        if op_spec.get("column") and "column" not in params:
            params["column"] = op_spec["column"]

        rows_before, cols_before = cleaned.shape

        if op_name == "remove_duplicates":
            subset = params.get("subset")
            if subset:
                _validate_columns_exist(cleaned, subset)
            cleaned = cleaned.drop_duplicates(subset=subset).reset_index(drop=True)
            removed = rows_before - len(cleaned)
            audit_log.append(
                {
                    "operation": op_name,
                    "timestamp": timestamp,
                    "details": f"Removed {removed} duplicate row(s).",
                    "rows_before": rows_before,
                    "rows_after": len(cleaned),
                }
            )

        elif op_name == "trim_whitespace":
            target_cols = params.get("columns") or (
                [params["column"]] if params.get("column") else list(cleaned.select_dtypes(include=["object", "string"]).columns)
            )
            _validate_columns_exist(cleaned, target_cols)
            changed_cols: List[str] = []
            for col in target_cols:
                if pd.api.types.is_object_dtype(cleaned[col]) or pd.api.types.is_string_dtype(cleaned[col]):
                    mask = cleaned[col].notna()
                    cleaned.loc[mask, col] = cleaned.loc[mask, col].astype(str).str.strip()
                    changed_cols.append(col)
            audit_log.append(
                {
                    "operation": op_name,
                    "columns": changed_cols,
                    "timestamp": timestamp,
                    "details": f"Trimmed leading/trailing whitespace in {len(changed_cols)} column(s).",
                }
            )

        elif op_name == "normalize_case":
            col = params.get("column")
            _validate_columns_exist(cleaned, [col])
            mode = str(params.get("case", "title")).lower()
            mask = cleaned[col].notna()
            s = cleaned.loc[mask, col].astype(str).str.strip()
            if mode == "lower":
                cleaned.loc[mask, col] = s.str.lower()
            elif mode == "upper":
                cleaned.loc[mask, col] = s.str.upper()
            else:
                cleaned.loc[mask, col] = s.str.title()
            audit_log.append(
                {
                    "operation": op_name,
                    "column": col,
                    "case": mode,
                    "timestamp": timestamp,
                    "details": f"Normalized casing ({mode}) in '{col}'.",
                }
            )

        elif op_name == "coerce_numeric":
            col = params.get("column")
            _validate_columns_exist(cleaned, [col])
            before_na = int(cleaned[col].isna().sum())
            stripped = (
                cleaned[col]
                .astype(str)
                .str.replace(r"[$€£¥₹,\s%]", "", regex=True)
            )
            stripped = stripped.where(cleaned[col].notna(), np.nan)
            converted = pd.to_numeric(stripped, errors="coerce")
            after_na = int(converted.isna().sum())
            cleaned[col] = converted
            audit_log.append(
                {
                    "operation": op_name,
                    "column": col,
                    "timestamp": timestamp,
                    "newly_unparseable_count": max(0, after_na - before_na),
                    "details": f"Converted '{col}' to numeric dtype ({cleaned[col].dtype}).",
                }
            )

        elif op_name == "parse_dates":
            col = params.get("column")
            _validate_columns_exist(cleaned, [col])
            before_na = int(cleaned[col].isna().sum())
            try:
                converted = pd.to_datetime(cleaned[col], errors="coerce", format="mixed")
            except Exception:
                converted = pd.to_datetime(cleaned[col], errors="coerce")
            after_na = int(converted.isna().sum())
            cleaned[col] = converted
            audit_log.append(
                {
                    "operation": op_name,
                    "column": col,
                    "timestamp": timestamp,
                    "unparseable_count": max(0, after_na - before_na),
                    "details": f"Parsed '{col}' as datetime.",
                }
            )

        elif op_name == "fill_missing":
            col = params.get("column")
            _validate_columns_exist(cleaned, [col])
            strategy = str(params.get("strategy", "median")).lower()
            missing_before = int(cleaned[col].isna().sum())

            if strategy == "drop_rows":
                cleaned = cleaned.dropna(subset=[col]).reset_index(drop=True)
            elif strategy in {"mean", "median"}:
                num_s = pd.to_numeric(cleaned[col], errors="coerce")
                fill_val = float(num_s.mean()) if strategy == "mean" else float(num_s.median())
                if pd.isna(fill_val):
                    raise BadRequestError(f"Cannot compute {strategy} for '{col}' because all values are missing or non-numeric.")
                cleaned[col] = num_s.fillna(fill_val)
            elif strategy == "mode":
                modes = cleaned[col].mode(dropna=True)
                if len(modes) == 0:
                    raise BadRequestError(f"Cannot compute mode for empty column '{col}'.")
                cleaned[col] = cleaned[col].fillna(modes.iloc[0])
            elif strategy == "constant":
                fill_val = params.get("fill_value", "Unknown")
                cleaned[col] = cleaned[col].fillna(fill_val)
            elif strategy == "ffill":
                cleaned[col] = cleaned[col].ffill()
            else:
                raise BadRequestError(f"Unsupported fill_missing strategy '{strategy}'.")

            audit_log.append(
                {
                    "operation": op_name,
                    "column": col,
                    "strategy": strategy,
                    "timestamp": timestamp,
                    "missing_resolved": missing_before - int(cleaned[col].isna().sum()) if strategy != "drop_rows" else missing_before,
                    "details": f"Applied missing-value strategy '{strategy}' on '{col}'.",
                }
            )

        elif op_name == "drop_columns":
            cols = params.get("columns") or ([params["column"]] if params.get("column") else [])
            _validate_columns_exist(cleaned, cols)
            if len(cols) >= cleaned.shape[1]:
                raise BadRequestError("Cannot drop all columns from the dataset.")
            cleaned = cleaned.drop(columns=cols)
            audit_log.append(
                {
                    "operation": op_name,
                    "columns": cols,
                    "timestamp": timestamp,
                    "cols_before": cols_before,
                    "cols_after": cleaned.shape[1],
                    "details": f"Dropped column(s): {', '.join(cols)}.",
                }
            )

        elif op_name == "cap_outliers_iqr":
            col = params.get("column")
            _validate_columns_exist(cleaned, [col])
            factor = float(params.get("factor", 1.5))
            num_s = pd.to_numeric(cleaned[col], errors="coerce")
            q25 = float(num_s.quantile(0.25))
            q75 = float(num_s.quantile(0.75))
            iqr = q75 - q25
            if iqr > 0:
                lower = q25 - factor * iqr
                upper = q75 + factor * iqr
                capped_count = int(((num_s < lower) | (num_s > upper)).sum())
                cleaned[col] = num_s.clip(lower=lower, upper=upper)
            else:
                capped_count = 0
            audit_log.append(
                {
                    "operation": op_name,
                    "column": col,
                    "factor": factor,
                    "capped_count": capped_count,
                    "timestamp": timestamp,
                    "details": f"Capped {capped_count} outlier value(s) in '{col}' using {factor}*IQR.",
                }
            )

        else:
            raise BadRequestError(f"Unsupported cleaning operation '{op_name}'.")

    return cleaned, sanitize_for_json(audit_log)


def _validate_columns_exist(df: pd.DataFrame, columns: List[Any]) -> None:
    if not columns:
        raise BadRequestError("Target column(s) must be provided for this operation.")
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise BadRequestError(f"Unknown column(s): {', '.join(str(c) for c in missing)}.")
