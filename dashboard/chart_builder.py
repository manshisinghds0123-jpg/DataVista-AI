"""Plotly-compatible structured JSON chart specification builder."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from utils.json_encoder import sanitize_for_json

_PALETTE = [
    "#2563EB",
    "#0D9488",
    "#D97706",
    "#DC2626",
    "#7C3AED",
    "#059669",
    "#DB2777",
    "#4F46E5",
]


def _fig_to_spec(fig: go.Figure) -> Dict[str, Any]:
    raw = fig.to_plotly_json()
    return sanitize_for_json(
        {
            "data": raw.get("data", []),
            "layout": raw.get("layout", {}),
            "config": {"responsive": True, "displaylogo": False},
        }
    )


def build_time_series_chart(
    ts_analysis: Dict[str, Any],
    chart_type: str = "line",
    metric_index: int = 0,
) -> Optional[Dict[str, Any]]:
    if not ts_analysis.get("available"):
        return None
    series_list = ts_analysis.get("series", [])
    if not series_list or metric_index >= len(series_list):
        return None

    s = series_list[metric_index]
    metric = s["metric"]
    date_col = ts_analysis["date_column"]
    periods = s["periods"]
    values = s["values"]

    fig = go.Figure()
    trace_kwargs: Dict[str, Any] = {
        "x": periods,
        "y": values,
        "mode": "lines+markers",
        "name": metric,
        "line": {"color": _PALETTE[metric_index % len(_PALETTE)], "width": 2.5},
        "marker": {"size": 6},
    }
    if chart_type == "area":
        trace_kwargs["fill"] = "tozeroy"

    fig.add_trace(go.Scatter(**trace_kwargs))
    fig.update_layout(
        title=f"{metric} Over Time ({ts_analysis['frequency']})",
        xaxis_title=date_col,
        yaxis_title=metric,
        template="plotly_white",
        hovermode="x unified",
    )

    return {
        "chart_id": f"chart_ts_{chart_type}_{metric_index}",
        "chart_type": chart_type,
        "title": f"{metric} Trend Over Time",
        "subtitle": f"Trend: {s['trend_direction']} (R²={s['trend_r_squared']})",
        "x_column": date_col,
        "y_column": metric,
        "cross_filter": {"filter_column": date_col, "filter_type": "date_range"},
        "drill_down": {"enabled": True, "dimension": date_col, "metric": metric},
        "plotly_spec": _fig_to_spec(fig),
    }


def build_category_bar_chart(
    df: pd.DataFrame,
    cat_col: str,
    metric_col: Optional[str] = None,
    agg_fn: str = "sum",
    top_n: int = 12,
    chart_id: str = "chart_bar_primary",
) -> Optional[Dict[str, Any]]:
    if cat_col not in df.columns:
        return None

    work = df[[cat_col] + ([metric_col] if metric_col and metric_col in df.columns else [])].copy()
    work[cat_col] = work[cat_col].fillna("Missing").astype(str).str.strip()

    if metric_col and metric_col in work.columns:
        work[metric_col] = pd.to_numeric(work[metric_col], errors="coerce")
        grouped = (
            work.dropna(subset=[metric_col])
            .groupby(cat_col)[metric_col]
            .agg(agg_fn if agg_fn in {"sum", "mean", "median", "count"} else "sum")
            .sort_values(ascending=False)
            .head(top_n)
        )
        y_title = f"{agg_fn.title()} of {metric_col}"
        title = f"{metric_col} by {cat_col}"
    else:
        grouped = work[cat_col].value_counts().head(top_n)
        y_title = "Record Count"
        title = f"Records by {cat_col}"

    if len(grouped) < 2:
        return None

    x_vals = [str(k) for k in grouped.index.tolist()]
    y_vals = [round(float(v), 4) for v in grouped.values.tolist()]

    fig = go.Figure(
        data=[
            go.Bar(
                x=x_vals,
                y=y_vals,
                marker_color=_PALETTE[0],
                text=[f"{v:,.2f}" if isinstance(v, float) and not v.is_integer() else f"{int(v):,}" for v in y_vals],
                textposition="auto",
            )
        ]
    )
    fig.update_layout(
        title=title,
        xaxis_title=cat_col,
        yaxis_title=y_title,
        template="plotly_white",
    )

    return {
        "chart_id": chart_id,
        "chart_type": "bar",
        "title": title,
        "subtitle": f"Top {len(x_vals)} categories",
        "x_column": cat_col,
        "y_column": metric_col or "record_count",
        "cross_filter": {"filter_column": cat_col, "filter_type": "categorical"},
        "drill_down": {"enabled": True, "dimension": cat_col, "metric": metric_col or "record_count"},
        "plotly_spec": _fig_to_spec(fig),
    }


def build_donut_chart(
    df: pd.DataFrame,
    cat_col: str,
    metric_col: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if cat_col not in df.columns:
        return None
    nunique = int(df[cat_col].dropna().nunique())
    if nunique < 2 or nunique > 8:
        return None

    s_cat = df[cat_col].fillna("Missing").astype(str).str.strip()
    if metric_col and metric_col in df.columns:
        num = pd.to_numeric(df[metric_col], errors="coerce")
        valid = num.notna() & (num > 0)
        if int(valid.sum()) < 2:
            return None
        grouped = num[valid].groupby(s_cat[valid]).sum().sort_values(ascending=False)
        title = f"{metric_col} Share by {cat_col}"
    else:
        grouped = s_cat.value_counts()
        title = f"Distribution by {cat_col}"

    if len(grouped) < 2:
        return None

    fig = go.Figure(
        data=[
            go.Pie(
                labels=[str(k) for k in grouped.index.tolist()],
                values=[round(float(v), 4) for v in grouped.values.tolist()],
                hole=0.48,
                marker={"colors": _PALETTE[: len(grouped)]},
                textinfo="label+percent",
            )
        ]
    )
    fig.update_layout(title=title, template="plotly_white")

    return {
        "chart_id": f"chart_donut_{cat_col}",
        "chart_type": "donut",
        "title": title,
        "subtitle": f"Share across {len(grouped)} groups",
        "x_column": cat_col,
        "y_column": metric_col or "record_count",
        "cross_filter": {"filter_column": cat_col, "filter_type": "categorical"},
        "drill_down": {"enabled": True, "dimension": cat_col, "metric": metric_col or "record_count"},
        "plotly_spec": _fig_to_spec(fig),
    }


def build_scatter_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: Optional[str] = None,
    max_points: int = 2000,
) -> Optional[Dict[str, Any]]:
    if x_col not in df.columns or y_col not in df.columns or x_col == y_col:
        return None

    cols = [x_col, y_col] + ([color_col] if color_col and color_col in df.columns else [])
    sub = df[cols].copy()
    sub[x_col] = pd.to_numeric(sub[x_col], errors="coerce")
    sub[y_col] = pd.to_numeric(sub[y_col], errors="coerce")
    sub = sub.dropna(subset=[x_col, y_col])
    if len(sub) < 5:
        return None

    sampled = False
    if len(sub) > max_points:
        sub = sub.sample(max_points, random_state=42)
        sampled = True

    fig = go.Figure()
    if color_col and color_col in sub.columns and sub[color_col].nunique() <= 8:
        for idx, (grp_name, grp_df) in enumerate(sub.groupby(sub[color_col].fillna("Missing").astype(str))):
            fig.add_trace(
                go.Scatter(
                    x=grp_df[x_col].tolist(),
                    y=grp_df[y_col].tolist(),
                    mode="markers",
                    name=str(grp_name),
                    marker={"size": 7, "opacity": 0.75, "color": _PALETTE[idx % len(_PALETTE)]},
                )
            )
    else:
        fig.add_trace(
            go.Scatter(
                x=sub[x_col].tolist(),
                y=sub[y_col].tolist(),
                mode="markers",
                name=f"{y_col} vs {x_col}",
                marker={"size": 7, "opacity": 0.75, "color": _PALETTE[1]},
            )
        )

    fig.update_layout(
        title=f"{y_col} vs {x_col}",
        xaxis_title=x_col,
        yaxis_title=y_col,
        template="plotly_white",
    )

    return {
        "chart_id": f"chart_scatter_{x_col}_{y_col}",
        "chart_type": "scatter",
        "title": f"{y_col} vs {x_col}",
        "subtitle": f"Showing {len(sub):,} points" + (" (sampled)" if sampled else ""),
        "x_column": x_col,
        "y_column": y_col,
        "cross_filter": {"filter_column": color_col, "filter_type": "categorical"} if color_col else None,
        "drill_down": {"enabled": False},
        "plotly_spec": _fig_to_spec(fig),
    }


def build_histogram_chart(df: pd.DataFrame, col: str) -> Optional[Dict[str, Any]]:
    if col not in df.columns:
        return None
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    if len(s) < 5 or s.nunique() < 2:
        return None

    counts, edges = np.histogram(s.values, bins=min(20, max(5, int(s.nunique()))))
    bin_labels = [f"{edges[i]:.2f}–{edges[i+1]:.2f}" for i in range(len(counts))]

    fig = go.Figure(
        data=[
            go.Bar(
                x=bin_labels,
                y=counts.tolist(),
                marker_color=_PALETTE[2],
                name=col,
            )
        ]
    )
    fig.update_layout(
        title=f"Distribution of {col}",
        xaxis_title=col,
        yaxis_title="Frequency",
        template="plotly_white",
    )

    return {
        "chart_id": f"chart_hist_{col}",
        "chart_type": "histogram",
        "title": f"Distribution of {col}",
        "subtitle": f"Mean={s.mean():,.2f}, Median={s.median():,.2f}",
        "x_column": col,
        "y_column": "frequency",
        "cross_filter": {"filter_column": col, "filter_type": "numeric_range"},
        "drill_down": {"enabled": False},
        "plotly_spec": _fig_to_spec(fig),
    }


def build_correlation_heatmap(corr_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    cols = corr_data.get("columns", [])
    matrix = corr_data.get("pearson_matrix", [])
    if len(cols) < 2 or not matrix:
        return None

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=cols,
            y=cols,
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            text=matrix,
            texttemplate="%{text:.2f}",
        )
    )
    fig.update_layout(
        title="Numeric Correlation Matrix (Pearson r)",
        template="plotly_white",
    )

    return {
        "chart_id": "chart_corr_heatmap",
        "chart_type": "heatmap",
        "title": "Feature Correlation Heatmap",
        "subtitle": f"Pearson correlation across {len(cols)} numeric variables",
        "cross_filter": None,
        "drill_down": {"enabled": False},
        "plotly_spec": _fig_to_spec(fig),
    }


def build_box_plot(
    df: pd.DataFrame,
    cat_col: str,
    metric_col: str,
) -> Optional[Dict[str, Any]]:
    if cat_col not in df.columns or metric_col not in df.columns:
        return None
    sub = df[[cat_col, metric_col]].copy()
    sub[metric_col] = pd.to_numeric(sub[metric_col], errors="coerce")
    sub = sub.dropna()
    if len(sub) < 8:
        return None

    top_cats = sub[cat_col].astype(str).value_counts().head(8).index.tolist()
    if len(top_cats) < 2:
        return None

    fig = go.Figure()
    for idx, cat_val in enumerate(top_cats):
        vals = sub.loc[sub[cat_col].astype(str) == cat_val, metric_col].tolist()
        fig.add_trace(
            go.Box(
                y=vals,
                name=str(cat_val),
                marker_color=_PALETTE[idx % len(_PALETTE)],
                boxmean=True,
            )
        )
    fig.update_layout(
        title=f"{metric_col} Spread by {cat_col}",
        xaxis_title=cat_col,
        yaxis_title=metric_col,
        template="plotly_white",
    )

    return {
        "chart_id": f"chart_box_{cat_col}_{metric_col}",
        "chart_type": "box",
        "title": f"{metric_col} Spread & Outliers by {cat_col}",
        "subtitle": f"Comparing quartiles across {len(top_cats)} categories",
        "x_column": cat_col,
        "y_column": metric_col,
        "cross_filter": {"filter_column": cat_col, "filter_type": "categorical"},
        "drill_down": {"enabled": True, "dimension": cat_col, "metric": metric_col},
        "plotly_spec": _fig_to_spec(fig),
    }


def build_geo_chart(
    df: pd.DataFrame,
    profile: Dict[str, Any],
    metric_col: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Build geographic choropleth or scattergeo chart when suitable location columns exist."""
    cols_meta = profile.get("columns", [])
    country_col = next((c["name"] for c in cols_meta if c.get("geo_role") == "country"), None)
    lat_col = next((c["name"] for c in cols_meta if c.get("geo_role") == "latitude"), None)
    lon_col = next((c["name"] for c in cols_meta if c.get("geo_role") == "longitude"), None)

    if country_col and country_col in df.columns:
        s_country = df[country_col].dropna().astype(str).str.strip()
        if metric_col and metric_col in df.columns:
            num = pd.to_numeric(df[metric_col], errors="coerce")
            grouped = num.groupby(s_country).sum().dropna()
            title = f"{metric_col} by Country"
        else:
            grouped = s_country.value_counts()
            title = "Record Count by Country"

        if len(grouped) < 2:
            return None

        fig = go.Figure(
            data=go.Choropleth(
                locations=[str(k) for k in grouped.index.tolist()],
                locationmode="country names",
                z=[round(float(v), 4) for v in grouped.values.tolist()],
                colorscale="Blues",
                colorbar_title=metric_col or "Count",
            )
        )
        fig.update_layout(title=title, geo={"showframe": False, "projection_type": "natural earth"})
        return {
            "chart_id": "chart_geo_choropleth",
            "chart_type": "choropleth",
            "title": title,
            "subtitle": f"Geographic distribution across {len(grouped)} countries",
            "x_column": country_col,
            "y_column": metric_col or "record_count",
            "cross_filter": {"filter_column": country_col, "filter_type": "categorical"},
            "drill_down": {"enabled": True, "dimension": country_col, "metric": metric_col or "record_count"},
            "plotly_spec": _fig_to_spec(fig),
        }

    if lat_col and lon_col and lat_col in df.columns and lon_col in df.columns:
        sub = df[[lat_col, lon_col]].apply(pd.to_numeric, errors="coerce").dropna().head(1000)
        if len(sub) < 2:
            return None
        fig = go.Figure(
            data=go.Scattergeo(
                lat=sub[lat_col].tolist(),
                lon=sub[lon_col].tolist(),
                mode="markers",
                marker={"size": 6, "color": _PALETTE[0], "opacity": 0.7},
            )
        )
        fig.update_layout(title="Geographic Coordinate Distribution")
        return {
            "chart_id": "chart_geo_points",
            "chart_type": "scattergeo",
            "title": "Geographic Distribution",
            "subtitle": f"{len(sub):,} plotted coordinates",
            "cross_filter": None,
            "drill_down": {"enabled": False},
            "plotly_spec": _fig_to_spec(fig),
        }

    return None


def build_summary_table_widget(
    df: pd.DataFrame,
    cat_col: Optional[str],
    numeric_cols: List[str],
) -> Dict[str, Any]:
    """Build a structured data table widget (grouped summary or top records)."""
    if cat_col and cat_col in df.columns and numeric_cols:
        metrics = [m for m in numeric_cols[:3] if m in df.columns]
        work = df[[cat_col] + metrics].copy()
        work[cat_col] = work[cat_col].fillna("Missing").astype(str)
        for m in metrics:
            work[m] = pd.to_numeric(work[m], errors="coerce")
        grouped = work.groupby(cat_col)[metrics].agg(["sum", "mean"]).head(15)
        columns = [cat_col]
        for m in metrics:
            columns.extend([f"{m} (Sum)", f"{m} (Avg)"])
        rows = []
        for idx, row in grouped.iterrows():
            rec: Dict[str, Any] = {cat_col: str(idx)}
            for m in metrics:
                rec[f"{m} (Sum)"] = round(float(row[(m, "sum")]), 2) if pd.notna(row[(m, "sum")]) else None
                rec[f"{m} (Avg)"] = round(float(row[(m, "mean")]), 2) if pd.notna(row[(m, "mean")]) else None
            rows.append(rec)
        return sanitize_for_json(
            {
                "chart_id": "chart_summary_table",
                "chart_type": "table",
                "title": f"Performance Summary by {cat_col}",
                "subtitle": f"Aggregated metrics across {len(rows)} categories",
                "columns": columns,
                "rows": rows,
                "cross_filter": {"filter_column": cat_col, "filter_type": "categorical"},
            }
        )

    preview = df.head(20)
    return sanitize_for_json(
        {
            "chart_id": "chart_records_table",
            "chart_type": "table",
            "title": "Dataset Sample Records",
            "subtitle": f"Showing top {len(preview)} rows",
            "columns": [str(c) for c in preview.columns.tolist()],
            "rows": preview.to_dict(orient="records"),
            "cross_filter": None,
        }
    )
