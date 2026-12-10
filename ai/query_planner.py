"""Safe, deterministic analytical query planner and executor for 'Ask Your Data' (zero arbitrary code execution)."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import pandas as pd

from analytics.descriptive import compute_groupby_analysis
from analytics.timeseries import analyze_time_series, detect_primary_date_column
from utils.json_encoder import sanitize_for_json

_ALLOWED_INTENTS = {
    "overview",
    "top_categories",
    "extremes",
    "compare_categories",
    "trend",
    "correlations",
    "anomalies",
    "data_quality",
    "unanswerable",
}


def _match_columns_in_question(question: str, columns: List[str]) -> List[str]:
    q_lower = question.lower()
    matched: List[str] = []
    # Match exact or normalized underscores/spaces, longest names first
    for col in sorted(columns, key=lambda c: len(c), reverse=True):
        c_lower = col.lower()
        c_spaced = c_lower.replace("_", " ")
        if re.search(rf"\b{re.escape(c_lower)}\b", q_lower) or re.search(
            rf"\b{re.escape(c_spaced)}\b", q_lower
        ):
            matched.append(col)
    return matched


def _detect_unanswerable_topic(question: str, columns: List[str]) -> Optional[str]:
    """Detect when a user clearly asks for metrics/entities absent from the dataset."""
    q_lower = question.lower()
    cols_text = " ".join(c.lower().replace("_", " ") for c in columns)

    domain_checks = [
        ("weather or temperature forecast", ("weather", "rainfall", "humidity", "forecast weather")),
        ("stock market ticker prices", ("stock price", "nasdaq", "nyse", "ticker")),
        ("customer email or phone contact details", ("email address", "phone number", "ssn", "social security")),
        ("competitor external pricing", ("competitor", "market share external")),
    ]
    for label, keywords in domain_checks:
        if any(kw in q_lower for kw in keywords):
            # Only flag unanswerable if none of those words appear in dataset columns
            if not any(tok in cols_text for kw in keywords for tok in kw.split()):
                return label
    return None


def build_deterministic_plan(
    question: str,
    profile: Dict[str, Any],
) -> Dict[str, Any]:
    """Classify user question into a safe allowlisted analytical operation."""
    q_lower = question.lower().strip()
    summary = profile.get("summary", {})
    all_cols = [c["name"] for c in profile.get("columns", [])]
    numeric_cols = list(summary.get("numeric_columns", []))
    categorical_cols = list(summary.get("categorical_columns", []))
    datetime_cols = list(summary.get("datetime_columns", []))

    unanswerable_reason = _detect_unanswerable_topic(question, all_cols)
    if unanswerable_reason:
        return {
            "intent": "unanswerable",
            "reason": f"The uploaded dataset does not contain columns related to {unanswerable_reason}.",
            "matched_columns": [],
        }

    matched_cols = _match_columns_in_question(question, all_cols)
    matched_num = [c for c in matched_cols if c in numeric_cols]
    matched_cat = [c for c in matched_cols if c in categorical_cols]
    matched_dt = [c for c in matched_cols if c in datetime_cols]

    # Intent routing
    if any(w in q_lower for w in ("missing", "duplicate", "quality", "clean", "null", "empty")):
        intent = "data_quality"
    elif any(w in q_lower for w in ("anomaly", "anomalies", "outlier", "unusual", "spike", "weird", "suspicious")):
        intent = "anomalies"
    elif any(w in q_lower for w in ("correlat", "relationship", "related", "impact", "driver", "associated")):
        intent = "correlations"
    elif any(w in q_lower for w in ("trend", "over time", "changed", "growth", "month", "year", "daily", "weekly", "history")):
        intent = "trend"
    elif any(w in q_lower for w in ("compare", "difference", "versus", "vs", "between")):
        intent = "compare_categories"
    elif any(w in q_lower for w in ("highest", "lowest", "max", "min", "maximum", "minimum", "largest", "smallest")):
        intent = "extremes"
    elif any(w in q_lower for w in ("best", "top", "worst", "perform", "which category", "which product", "which region", "attention", "rank")):
        intent = "top_categories"
    else:
        intent = "overview"

    return {
        "intent": intent,
        "matched_columns": matched_cols,
        "metric_column": matched_num[0] if matched_num else (numeric_cols[0] if numeric_cols else None),
        "dimension_column": matched_cat[0] if matched_cat else (categorical_cols[0] if categorical_cols else None),
        "date_column": matched_dt[0] if matched_dt else (datetime_cols[0] if datetime_cols else None),
        "aggregation": "mean" if any(w in q_lower for w in ("average", "mean", "avg")) else "sum",
    }


def execute_query_plan(
    df: pd.DataFrame,
    profile: Dict[str, Any],
    analysis: Dict[str, Any],
    plan: Dict[str, Any],
) -> Dict[str, Any]:
    """Execute the validated query plan using exact Python/Pandas/SciPy computations."""
    intent = plan.get("intent", "overview")
    if intent not in _ALLOWED_INTENTS:
        intent = "overview"

    summary = profile.get("summary", {})
    all_cols = [c["name"] for c in profile.get("columns", [])]
    numeric_cols = list(summary.get("numeric_columns", []))
    categorical_cols = list(summary.get("categorical_columns", []))
    datetime_cols = list(summary.get("datetime_columns", []))

    if intent == "unanswerable":
        return sanitize_for_json(
            {
                "answerable": False,
                "intent": "unanswerable",
                "reason": plan.get("reason", "Question falls outside the columns present in this dataset."),
                "available_columns": all_cols,
            }
        )

    metric = plan.get("metric_column")
    if metric not in df.columns:
        metric = numeric_cols[0] if numeric_cols else None

    dimension = plan.get("dimension_column")
    if dimension not in df.columns:
        dimension = categorical_cols[0] if categorical_cols else None

    date_col = plan.get("date_column")
    if date_col not in df.columns:
        date_col = detect_primary_date_column(df, datetime_cols)

    agg_fn = plan.get("aggregation", "sum")
    if agg_fn not in {"sum", "mean", "median", "min", "max"}:
        agg_fn = "sum"

    evidence: Dict[str, Any] = {
        "answerable": True,
        "intent": intent,
        "dataset_rows": int(len(df)),
        "dataset_columns": int(df.shape[1]),
        "available_columns": all_cols,
    }

    if intent == "data_quality":
        evidence["quality"] = profile.get("quality", {})
        evidence["missing_cells"] = summary.get("missing_cells", 0)
        evidence["missing_pct"] = summary.get("missing_pct", 0)
        evidence["duplicate_rows"] = summary.get("duplicate_rows", 0)
        evidence["columns_with_issues"] = [
            {
                "column": c["name"],
                "missing_count": c["missing_count"],
                "missing_pct": c["missing_pct"],
                "flags": c["quality_flags"],
            }
            for c in profile.get("columns", [])
            if c.get("quality_flags")
        ]

    elif intent == "extremes":
        target_metrics = [m for m in ([metric] + numeric_cols[:3]) if m and m in df.columns]
        # Deduplicate preserving order
        seen = set()
        ordered_metrics = [m for m in target_metrics if not (m in seen or seen.add(m))]
        extremes_list = []
        for m in ordered_metrics[:3]:
            s = pd.to_numeric(df[m], errors="coerce").dropna()
            if len(s) == 0:
                continue
            max_idx = s.idxmax()
            min_idx = s.idxmin()
            extremes_list.append(
                {
                    "column": m,
                    "max_value": round(float(s.loc[max_idx]), 4),
                    "max_row_sample": df.loc[max_idx].head(6).to_dict(),
                    "min_value": round(float(s.loc[min_idx]), 4),
                    "min_row_sample": df.loc[min_idx].head(6).to_dict(),
                    "mean": round(float(s.mean()), 4),
                    "median": round(float(s.median()), 4),
                }
            )
        evidence["extremes"] = extremes_list

    elif intent in {"top_categories", "compare_categories"}:
        if dimension:
            metrics = [m for m in ([metric] + numeric_cols[:2]) if m]
            seen = set()
            metrics = [m for m in metrics if not (m in seen or seen.add(m))]
            evidence["group_breakdown"] = compute_groupby_analysis(
                df, dimension, metrics, agg_fn=agg_fn, top_n=12
            )
        else:
            evidence["answerable"] = False
            evidence["reason"] = "This dataset has no categorical dimension columns to compare."
        if analysis.get("comparative_analysis"):
            evidence["statistical_comparisons"] = analysis["comparative_analysis"][:3]

    elif intent == "trend":
        if date_col:
            metrics = [m for m in ([metric] + numeric_cols[:2]) if m]
            seen = set()
            metrics = [m for m in metrics if not (m in seen or seen.add(m))]
            evidence["time_series"] = analyze_time_series(df, date_col, metrics)
        else:
            evidence["answerable"] = False
            evidence["reason"] = "This dataset does not contain a detectable date/time column for trend analysis."

    elif intent == "correlations":
        corr = analysis.get("correlations", {})
        if corr.get("significant_pairs"):
            evidence["correlations"] = corr["significant_pairs"][:10]
        else:
            evidence["answerable"] = False
            evidence["reason"] = "At least 2 varying numeric columns are required for correlation analysis."

    elif intent == "anomalies":
        evidence["anomalies"] = analysis.get("anomalies", {})

    else:  # overview
        evidence["quality"] = profile.get("quality", {})
        evidence["numeric_summary"] = analysis.get("numeric_summary", [])[:5]
        evidence["categorical_summary"] = analysis.get("categorical_summary", [])[:4]
        evidence["top_correlations"] = analysis.get("correlations", {}).get("significant_pairs", [])[:5]
        if analysis.get("time_series", {}).get("available"):
            evidence["time_series_summary"] = [
                {
                    "metric": s["metric"],
                    "trend_direction": s["trend_direction"],
                    "overall_change_pct": s["overall_change_pct"],
                    "peak_period": s["peak_period"],
                    "peak_value": s["peak_value"],
                }
                for s in analysis["time_series"].get("series", [])[:3]
            ]
        if analysis.get("group_breakdowns"):
            evidence["top_group_breakdown"] = analysis["group_breakdowns"][0]

    return sanitize_for_json(evidence)
