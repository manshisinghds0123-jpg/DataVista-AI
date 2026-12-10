"""Domain-independent KPI builder calculating exact summary cards from dataset values."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from utils.json_encoder import sanitize_for_json

_AVERAGE_ONLY_HINTS = (
    "age", "rate", "ratio", "pct", "percent", "percentage", "score", "bmi",
    "temperature", "temp", "price", "avg", "average", "margin", "latitude", "longitude",
)
_CURRENCY_HINTS = ("revenue", "sales", "profit", "cost", "budget", "salary", "income", "price", "amount", "spend")
_PERCENT_HINTS = ("pct", "percent", "percentage", "rate", "ratio", "margin", "ctr", "roi")


def _infer_format_hint(col_name: str) -> str:
    lower = col_name.lower()
    if any(h in lower for h in _PERCENT_HINTS):
        return "percentage"
    if any(h in lower for h in _CURRENCY_HINTS):
        return "currency_or_number"
    return "number"


def _prefer_average(col_name: str) -> bool:
    lower = col_name.lower()
    return any(h in lower for h in _AVERAGE_ONLY_HINTS)


def build_kpis(
    df: pd.DataFrame,
    profile: Dict[str, Any],
    analysis: Dict[str, Any],
    total_unfiltered_rows: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Build up to 6 domain-relevant KPI cards strictly from computed Python figures."""
    kpis: List[Dict[str, Any]] = []
    row_count = int(len(df))

    # 1. Total Records KPI
    subtitle = (
        f"Filtered from {total_unfiltered_rows:,} total records"
        if total_unfiltered_rows and total_unfiltered_rows != row_count
        else f"{df.shape[1]} columns profiled"
    )
    kpis.append(
        {
            "kpi_id": "kpi_total_records",
            "title": "Total Records",
            "value": row_count,
            "formatted_value": f"{row_count:,}",
            "unit": "rows",
            "format_hint": "integer",
            "subtitle": subtitle,
            "trend": None,
        }
    )

    # 2. Top numerical KPIs (up to 3)
    numeric_summaries = analysis.get("numeric_summary", [])
    ts = analysis.get("time_series", {})
    ts_series_map = {
        s["metric"]: s for s in ts.get("series", []) if isinstance(s, dict) and s.get("metric")
    } if ts.get("available") else {}

    for idx, stat in enumerate(numeric_summaries[:3]):
        col = stat["column"]
        use_avg = _prefer_average(col)
        val = stat["mean"] if use_avg else stat["sum"]
        agg_label = "Average" if use_avg else "Total"

        ts_info = ts_series_map.get(col)
        trend = None
        if ts_info and ts_info.get("latest_period_growth_pct") is not None:
            g = float(ts_info["latest_period_growth_pct"])
            trend = {
                "change_pct": g,
                "direction": "up" if g > 0 else "down" if g < 0 else "flat",
                "comparison": "latest period vs prior",
            }

        kpis.append(
            {
                "kpi_id": f"kpi_metric_{idx + 1}",
                "title": f"{agg_label} {col}",
                "column": col,
                "aggregation": "mean" if use_avg else "sum",
                "value": round(float(val), 2),
                "formatted_value": f"{val:,.2f}",
                "format_hint": _infer_format_hint(col),
                "subtitle": f"Mean: {stat['mean']:,.2f} | Median: {stat['median']:,.2f}",
                "trend": trend,
            }
        )

    # 3. Top Performing Category KPI
    cat_summaries = analysis.get("categorical_summary", [])
    if cat_summaries:
        top_cat = cat_summaries[0]
        if top_cat.get("dominant_category") is not None:
            kpis.append(
                {
                    "kpi_id": "kpi_top_category",
                    "title": f"Top {top_cat['column']}",
                    "column": top_cat["column"],
                    "value": top_cat["dominant_category"],
                    "formatted_value": str(top_cat["dominant_category"]),
                    "format_hint": "text",
                    "subtitle": f"{top_cat['dominant_share_pct']}% of {top_cat['non_null_count']:,} records ({top_cat['unique_categories']} unique)",
                    "trend": None,
                }
            )

    # 4. Data Quality Score KPI
    quality = profile.get("quality", {})
    if quality:
        score = quality.get("overall_score", 0)
        kpis.append(
            {
                "kpi_id": "kpi_data_quality",
                "title": "Data Quality Score",
                "value": score,
                "formatted_value": f"{score}/100",
                "format_hint": "score",
                "subtitle": f"Grade: {quality.get('grade', 'Unknown')} | Missing: {profile.get('summary', {}).get('missing_pct', 0)}%",
                "trend": None,
            }
        )

    return sanitize_for_json(kpis[:6])
