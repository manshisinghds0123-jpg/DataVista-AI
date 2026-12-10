"""Automatic dashboard generator, filter metadata extractor, and dynamic filter engine."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any, Dict, List, Optional

import pandas as pd

from analytics.engine import run_full_analysis
from dashboard.chart_builder import (
    build_box_plot,
    build_category_bar_chart,
    build_correlation_heatmap,
    build_donut_chart,
    build_geo_chart,
    build_histogram_chart,
    build_scatter_chart,
    build_summary_table_widget,
    build_time_series_chart,
)
from dashboard.kpi_builder import build_kpis
from data_processing.profiler import profile_dataframe
from utils.errors import BadRequestError
from utils.json_encoder import sanitize_for_json


def _build_available_filters(df: pd.DataFrame, profile: Dict[str, Any]) -> Dict[str, Any]:
    filters: Dict[str, Any] = {
        "date_ranges": [],
        "categorical": [],
        "numeric_ranges": [],
    }

    for col_info in profile.get("columns", []):
        col = col_info["name"]
        sem = col_info.get("semantic_type")
        if sem == "datetime" and col_info.get("date_range"):
            filters["date_ranges"].append(
                {
                    "column": col,
                    "min": col_info["date_range"]["min"],
                    "max": col_info["date_range"]["max"],
                }
            )
        elif sem in {"categorical", "boolean", "geographic"}:
            nunique = int(col_info.get("unique_count", 0))
            if 2 <= nunique <= 50 and col in df.columns:
                vc = df[col].dropna().astype(str).str.strip().value_counts().head(50)
                filters["categorical"].append(
                    {
                        "column": col,
                        "options": [
                            {"value": str(k), "count": int(v)} for k, v in vc.items()
                        ],
                    }
                )
        elif sem == "numeric" and col_info.get("stats"):
            filters["numeric_ranges"].append(
                {
                    "column": col,
                    "min": col_info["stats"]["min"],
                    "max": col_info["stats"]["max"],
                }
            )

    return sanitize_for_json(filters)


def apply_filters_to_dataframe(
    df: pd.DataFrame,
    filter_spec: Dict[str, Any],
) -> pd.DataFrame:
    """Filter and sort a DataFrame safely using validated filter parameters."""
    if not filter_spec:
        return df

    filtered = df.copy()

    # Date range filter(s)
    date_filters = filter_spec.get("date_range")
    if isinstance(date_filters, dict):
        date_filters = [date_filters]
    if isinstance(date_filters, list):
        for df_item in date_filters:
            col = df_item.get("column")
            if not col or col not in filtered.columns:
                raise BadRequestError(f"Invalid date filter column '{col}'.")
            dt_col = pd.to_datetime(filtered[col], errors="coerce")
            start = df_item.get("start")
            end = df_item.get("end")
            mask = pd.Series(True, index=filtered.index)
            if start:
                mask &= dt_col >= pd.to_datetime(start)
            if end:
                mask &= dt_col <= pd.to_datetime(end)
            filtered = filtered[mask]

    # Categorical filters: {"Category": ["Electronics", "Books"]} or [{"column": ..., "values": [...]}]
    cat_filters = filter_spec.get("categorical")
    if isinstance(cat_filters, dict):
        for col, vals in cat_filters.items():
            if col not in filtered.columns:
                raise BadRequestError(f"Invalid categorical filter column '{col}'.")
            if isinstance(vals, list) and vals:
                allowed = {str(v).strip() for v in vals}
                filtered = filtered[filtered[col].fillna("Missing").astype(str).str.strip().isin(allowed)]
    elif isinstance(cat_filters, list):
        for item in cat_filters:
            col = item.get("column")
            vals = item.get("values") or []
            if not col or col not in filtered.columns:
                raise BadRequestError(f"Invalid categorical filter column '{col}'.")
            if vals:
                allowed = {str(v).strip() for v in vals}
                filtered = filtered[filtered[col].fillna("Missing").astype(str).str.strip().isin(allowed)]

    # Numeric range filters
    num_filters = filter_spec.get("numeric_range")
    if isinstance(num_filters, dict):
        num_filters = [num_filters]
    if isinstance(num_filters, list):
        for nf in num_filters:
            col = nf.get("column")
            if not col or col not in filtered.columns:
                raise BadRequestError(f"Invalid numeric filter column '{col}'.")
            num_s = pd.to_numeric(filtered[col], errors="coerce")
            if nf.get("min") is not None:
                filtered = filtered[num_s >= float(nf["min"])]
            if nf.get("max") is not None:
                filtered = filtered[num_s <= float(nf["max"])]

    # Sorting
    sort_spec = filter_spec.get("sort")
    if isinstance(sort_spec, dict) and sort_spec.get("column"):
        col = sort_spec["column"]
        if col not in filtered.columns:
            raise BadRequestError(f"Invalid sort column '{col}'.")
        ascending = str(sort_spec.get("order", "desc")).lower() == "asc"
        filtered = filtered.sort_values(by=col, ascending=ascending, na_position="last")

    return filtered.reset_index(drop=True)


def generate_dashboard_config(
    df: pd.DataFrame,
    profile: Optional[Dict[str, Any]] = None,
    analysis: Optional[Dict[str, Any]] = None,
    *,
    dataset_id: str,
    owner_id: str,
    goal: Optional[str] = None,
    title: Optional[str] = None,
    max_sample_points: int = 5000,
    total_unfiltered_rows: Optional[int] = None,
) -> Dict[str, Any]:
    """Automatically generate an executive-grade dashboard configuration from actual data."""
    resolved_profile = profile or profile_dataframe(df)
    resolved_analysis = analysis or run_full_analysis(df, resolved_profile, goal=goal)

    summary = resolved_profile.get("summary", {})
    numeric_cols: List[str] = [
        s["column"] for s in resolved_analysis.get("numeric_summary", [])
    ] or list(summary.get("numeric_columns", []))
    categorical_cols: List[str] = list(summary.get("categorical_columns", []))
    # Prefer informative low/mid cardinality categories for visual clarity
    best_cats = sorted(
        [c for c in categorical_cols if c in df.columns and 2 <= df[c].nunique(dropna=True) <= 25],
        key=lambda c: abs(df[c].nunique(dropna=True) - 6),
    )

    kpis = build_kpis(
        df,
        resolved_profile,
        resolved_analysis,
        total_unfiltered_rows=total_unfiltered_rows,
    )

    charts: List[Dict[str, Any]] = []
    primary_metric = numeric_cols[0] if numeric_cols else None
    secondary_metric = numeric_cols[1] if len(numeric_cols) > 1 else None
    primary_cat = best_cats[0] if best_cats else None
    secondary_cat = best_cats[1] if len(best_cats) > 1 else None

    # 1. Time-series line & area charts when time data exists
    ts = resolved_analysis.get("time_series", {})
    if ts.get("available"):
        line_chart = build_time_series_chart(ts, chart_type="line", metric_index=0)
        if line_chart:
            charts.append(line_chart)
        if len(ts.get("series", [])) > 1:
            area_chart = build_time_series_chart(ts, chart_type="area", metric_index=1)
            if area_chart:
                charts.append(area_chart)

    # 2. Primary ranked bar chart
    if primary_cat:
        bar1 = build_category_bar_chart(
            df,
            primary_cat,
            metric_col=primary_metric,
            agg_fn="sum",
            chart_id="chart_bar_primary",
        )
        if bar1:
            charts.append(bar1)

    # 3. Secondary comparative bar chart or donut chart
    if secondary_cat:
        donut = build_donut_chart(df, secondary_cat, metric_col=primary_metric)
        if donut:
            charts.append(donut)
        else:
            bar2 = build_category_bar_chart(
                df,
                secondary_cat,
                metric_col=secondary_metric or primary_metric,
                agg_fn="mean" if secondary_metric else "sum",
                chart_id="chart_bar_secondary",
            )
            if bar2:
                charts.append(bar2)
    elif primary_cat:
        donut = build_donut_chart(df, primary_cat, metric_col=primary_metric)
        if donut:
            charts.append(donut)

    # 4. Geographic map when geographic columns exist
    geo_chart = build_geo_chart(df, resolved_profile, metric_col=primary_metric)
    if geo_chart:
        charts.append(geo_chart)

    # 5. Scatter plot for strongest correlated pair (or top 2 numeric metrics)
    sig_pairs = resolved_analysis.get("correlations", {}).get("significant_pairs", [])
    if sig_pairs:
        top_pair = sig_pairs[0]
        scatter = build_scatter_chart(
            df,
            top_pair["column_a"],
            top_pair["column_b"],
            color_col=primary_cat,
            max_points=min(max_sample_points, 2000),
        )
        if scatter:
            charts.append(scatter)
    elif len(numeric_cols) >= 2:
        scatter = build_scatter_chart(
            df,
            numeric_cols[0],
            numeric_cols[1],
            color_col=primary_cat,
            max_points=min(max_sample_points, 2000),
        )
        if scatter:
            charts.append(scatter)

    # 6. Correlation heatmap when >= 3 numeric metrics exist
    if len(numeric_cols) >= 3:
        heatmap = build_correlation_heatmap(resolved_analysis.get("correlations", {}))
        if heatmap:
            charts.append(heatmap)

    # 7. Distribution histogram
    if primary_metric:
        hist = build_histogram_chart(df, primary_metric)
        if hist:
            charts.append(hist)

    # 8. Box plot for category spread & outliers
    if primary_cat and primary_metric:
        box = build_box_plot(df, primary_cat, primary_metric)
        if box:
            charts.append(box)

    # 9. Summary table widget
    charts.append(build_summary_table_widget(df, primary_cat, numeric_cols))

    # Assign responsive 12-column grid layout positions and group into logical sections
    section_buckets: Dict[str, Dict[str, Any]] = {
        "trends_and_time": {
            "section_id": "trends_and_time",
            "title": "Trends & Time-Series Performance",
            "chart_ids": [],
        },
        "category_and_segment_analysis": {
            "section_id": "category_and_segment_analysis",
            "title": "Category & Segment Breakdown",
            "chart_ids": [],
        },
        "geographic_insights": {
            "section_id": "geographic_insights",
            "title": "Geographic Distribution",
            "chart_ids": [],
        },
        "relationships_and_distributions": {
            "section_id": "relationships_and_distributions",
            "title": "Relationships, Spread & Distributions",
            "chart_ids": [],
        },
        "detailed_records": {
            "section_id": "detailed_records",
            "title": "Summary Table",
            "chart_ids": [],
        },
    }

    for idx, chart in enumerate(charts):
        width = 12 if chart["chart_type"] in {"table", "heatmap"} else 6
        chart["layout_grid"] = {"order": idx, "col_span": width}
        ctype = chart["chart_type"]
        if ctype in {"line", "area"}:
            sec_key = "trends_and_time"
        elif ctype in {"bar", "donut", "pie"}:
            sec_key = "category_and_segment_analysis"
        elif ctype in {"choropleth", "scattergeo"}:
            sec_key = "geographic_insights"
        elif ctype == "table":
            sec_key = "detailed_records"
        else:
            sec_key = "relationships_and_distributions"
        chart["section_id"] = sec_key
        section_buckets[sec_key]["chart_ids"].append(chart["chart_id"])

    sections = [sec for sec in section_buckets.values() if sec["chart_ids"]]

    now = dt.datetime.now(dt.timezone.utc).isoformat()
    dashboard_id = f"dash_{uuid.uuid4().hex[:12]}"

    return sanitize_for_json(
        {
            "dashboard_id": dashboard_id,
            "dataset_id": dataset_id,
            "owner_id": owner_id,
            "title": title or (f"DataVista Insights: {goal}" if goal else "Automated Executive Dashboard"),
            "goal": goal,
            "is_public": False,
            "share_token": None,
            "created_at": now,
            "updated_at": now,
            "row_count": int(len(df)),
            "kpis": kpis,
            "sections": sections,
            "charts": charts,
            "filters": _build_available_filters(df, resolved_profile),
        }
    )


def build_custom_chart(
    df: pd.DataFrame,
    profile: Dict[str, Any],
    chart_type: str,
    x_column: Optional[str] = None,
    y_column: Optional[str] = None,
    color_column: Optional[str] = None,
    agg_fn: str = "sum",
    max_points: int = 2000,
) -> Dict[str, Any]:
    """Generate a single custom Plotly chart specification on demand."""
    ctype = chart_type.lower().strip()
    if ctype == "bar":
        if not x_column:
            raise BadRequestError("'x_column' is required for bar chart.")
        res = build_category_bar_chart(df, x_column, metric_col=y_column, agg_fn=agg_fn, chart_id="custom_bar")
    elif ctype in {"pie", "donut"}:
        if not x_column:
            raise BadRequestError("'x_column' is required for pie/donut chart.")
        res = build_donut_chart(df, x_column, metric_col=y_column)
    elif ctype == "scatter":
        if not x_column or not y_column:
            raise BadRequestError("'x_column' and 'y_column' are required for scatter plot.")
        res = build_scatter_chart(df, x_column, y_column, color_col=color_column, max_points=max_points)
    elif ctype == "histogram":
        col = x_column or y_column
        if not col:
            raise BadRequestError("'x_column' is required for histogram.")
        res = build_histogram_chart(df, col)
    elif ctype == "box":
        if not x_column or not y_column:
            raise BadRequestError("'x_column' and 'y_column' are required for box plot.")
        res = build_box_plot(df, x_column, y_column)
    elif ctype in {"line", "area"}:
        from analytics.timeseries import analyze_time_series

        if not x_column:
            raise BadRequestError("'x_column' (date column) is required for line/area chart.")
        metrics = [y_column] if y_column else list(profile.get("summary", {}).get("numeric_columns", []))[:1]
        ts = analyze_time_series(df, x_column, metrics)
        res = build_time_series_chart(ts, chart_type=ctype, metric_index=0)
    else:
        raise BadRequestError(f"Unsupported custom chart type '{chart_type}'.")

    if not res:
        raise BadRequestError(
            f"Unable to build '{chart_type}' chart with the selected columns on current data."
        )
    return sanitize_for_json(res)
