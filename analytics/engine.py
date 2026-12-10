"""Unified analytics engine orchestrating descriptive, time-series, anomaly, and conditional ML analyses."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from analytics.advanced import compute_feature_importance, run_forecast, run_segmentation
from analytics.anomaly import detect_anomalies
from analytics.descriptive import (
    compute_categorical_summary,
    compute_comparative_analysis,
    compute_correlations,
    compute_distributions,
    compute_groupby_analysis,
    compute_numeric_summary,
)
from analytics.timeseries import analyze_time_series, detect_primary_date_column
from utils.json_encoder import sanitize_for_json


def _rank_metrics_by_goal(
    numeric_cols: List[str], goal: Optional[str]
) -> List[str]:
    if not goal or not numeric_cols:
        return numeric_cols
    goal_tokens = {tok for tok in goal.lower().replace("_", " ").split() if len(tok) > 2}
    scored = []
    for idx, col in enumerate(numeric_cols):
        col_tokens = set(col.lower().replace("_", " ").split())
        overlap = len(goal_tokens & col_tokens)
        scored.append((-overlap, idx, col))
    scored.sort()
    return [item[2] for item in scored]


def run_full_analysis(
    df: pd.DataFrame,
    profile: Dict[str, Any],
    goal: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute a comprehensive domain-independent analytical suite on the dataset."""
    summary = profile.get("summary", {})
    numeric_cols = _rank_metrics_by_goal(list(summary.get("numeric_columns", [])), goal)
    categorical_cols = list(summary.get("categorical_columns", []))
    datetime_cols = list(summary.get("datetime_columns", []))

    numeric_summary = compute_numeric_summary(df, numeric_cols)
    categorical_summary = compute_categorical_summary(df, categorical_cols)
    correlations = compute_correlations(df, numeric_cols)
    distributions = compute_distributions(df, numeric_cols)
    comparisons = compute_comparative_analysis(df, categorical_cols, numeric_cols)

    # Top group-by breakdowns for key categorical dimensions
    group_breakdowns: List[Dict[str, Any]] = []
    for cat in categorical_cols[:3]:
        if cat in df.columns and 2 <= df[cat].nunique(dropna=True) <= 30:
            group_breakdowns.append(
                compute_groupby_analysis(df, cat, numeric_cols[:3], agg_fn="sum", top_n=12)
            )

    # Time-series analysis if date column exists
    primary_date = detect_primary_date_column(df, datetime_cols)
    if primary_date:
        time_series = analyze_time_series(df, primary_date, numeric_cols[:4])
    else:
        time_series = {"available": False, "reason": "No datetime column detected."}

    # Anomaly detection
    anomalies = detect_anomalies(df, numeric_cols)

    # Conditional advanced analytics
    segmentation = run_segmentation(df, numeric_cols) if len(numeric_cols) >= 2 and len(df) >= 20 else {
        "suitable": False,
        "reason": "Requires >= 20 rows and >= 2 numeric columns.",
    }
    forecast = (
        run_forecast(df, datetime_cols, numeric_cols, date_col=primary_date)
        if primary_date and numeric_cols
        else {"suitable": False, "reason": "Requires datetime and numeric columns."}
    )
    feature_importance = (
        compute_feature_importance(df, numeric_cols[0], numeric_cols, categorical_cols)
        if numeric_cols and len(df) >= 25
        else {"suitable": False, "reason": "Requires >= 25 rows and at least one numeric target."}
    )

    method_selection_rationale: List[Dict[str, Any]] = [
        {
            "method": "Descriptive Statistics & Distributions",
            "selected": bool(numeric_cols or categorical_cols),
            "reason": f"Profiled {len(numeric_cols)} numeric and {len(categorical_cols)} categorical column(s).",
        },
        {
            "method": "Correlation Matrix (Pearson & Spearman)",
            "selected": len(correlations.get("columns", [])) >= 2,
            "reason": (
                f"Evaluated linear and rank correlations across {len(correlations.get('columns', []))} non-constant numeric columns."
                if len(correlations.get("columns", [])) >= 2
                else "Skipped because fewer than 2 non-constant numeric columns exist."
            ),
        },
        {
            "method": "Group Comparisons (One-Way ANOVA)",
            "selected": bool(comparisons),
            "reason": (
                f"Tested variance across {len(comparisons)} categorical-by-numeric combination(s) with 2–20 groups."
                if comparisons
                else "Skipped because no low/medium-cardinality categorical column paired with a numeric metric."
            ),
        },
        {
            "method": "Time-Series Trend & Growth Analysis",
            "selected": bool(time_series.get("available")),
            "reason": (
                f"Selected datetime column '{primary_date}' at '{time_series.get('frequency')}' frequency across {time_series.get('period_count')} periods."
                if time_series.get("available")
                else time_series.get("reason", "No suitable datetime column detected.")
            ),
        },
        {
            "method": "Anomaly Detection (IQR/Z-Score & IsolationForest)",
            "selected": bool(anomalies.get("available")),
            "reason": (
                "Applied univariate IQR/Z-score checks"
                + (" and multivariate IsolationForest." if anomalies.get("multivariate", {}).get("available") else " (multivariate skipped due to sample size or feature count).")
                if anomalies.get("available")
                else anomalies.get("reason", "No numeric columns available.")
            ),
        },
        {
            "method": "K-Means Segmentation",
            "selected": bool(segmentation.get("suitable")),
            "reason": (
                f"Selected {segmentation.get('cluster_count')} clusters via silhouette optimization (score={segmentation.get('silhouette_score')})."
                if segmentation.get("suitable")
                else segmentation.get("reason", "Suitability criteria not met.")
            ),
        },
        {
            "method": "Time-Series Forecasting",
            "selected": bool(forecast.get("suitable")),
            "reason": (
                f"Fitted linear trend projection on '{forecast.get('metric')}' across {len(forecast.get('historical_periods', []))} periods."
                if forecast.get("suitable")
                else forecast.get("reason", "Suitability criteria not met.")
            ),
        },
        {
            "method": "Feature Importance (RandomForest)",
            "selected": bool(feature_importance.get("suitable")),
            "reason": (
                f"Estimated predictive feature associations for target '{feature_importance.get('target_column')}'."
                if feature_importance.get("suitable")
                else feature_importance.get("reason", "Suitability criteria not met.")
            ),
        },
    ]

    return sanitize_for_json(
        {
            "dataset_shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
            "goal": goal,
            "method_selection_rationale": method_selection_rationale,
            "numeric_summary": numeric_summary,
            "categorical_summary": categorical_summary,
            "correlations": correlations,
            "distributions": distributions,
            "group_breakdowns": group_breakdowns,
            "comparative_analysis": comparisons,
            "time_series": time_series,
            "anomalies": anomalies,
            "advanced": {
                "segmentation": segmentation,
                "forecast": forecast,
                "feature_importance": feature_importance,
            },
        }
    )
