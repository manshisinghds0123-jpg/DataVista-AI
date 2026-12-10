"""Time-series aggregation, trend detection, and period-over-period growth analysis."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from utils.json_encoder import sanitize_for_json


def detect_primary_date_column(
    df: pd.DataFrame, datetime_cols: List[str]
) -> Optional[str]:
    """Pick the datetime column with the widest non-null coverage."""
    best_col: Optional[str] = None
    best_score = -1.0

    for col in datetime_cols:
        if col not in df.columns:
            continue
        parsed = _parse_dt(df[col]).dropna()
        if len(parsed) < 3:
            continue
        coverage = len(parsed) / max(1, len(df))
        nunique = parsed.nunique()
        if nunique < 2:
            continue
        score = coverage * min(1.0, nunique / 10.0)
        if score > best_score:
            best_score = score
            best_col = col
    return best_col


def _parse_dt(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    try:
        return pd.to_datetime(series, errors="coerce", format="mixed")
    except Exception:
        return pd.to_datetime(series, errors="coerce")


def choose_frequency(dt_series: pd.Series, requested_freq: Optional[str] = None) -> str:
    if requested_freq in {"D", "W", "ME", "QE", "YE"}:
        return requested_freq
    span_days = int((dt_series.max() - dt_series.min()).days)
    if span_days <= 45:
        return "D"
    if span_days <= 210:
        return "W"
    if span_days <= 1100:
        return "ME"
    if span_days <= 3000:
        return "QE"
    return "YE"


def analyze_time_series(
    df: pd.DataFrame,
    date_col: str,
    metric_cols: List[str],
    freq: Optional[str] = None,
) -> Dict[str, Any]:
    """Aggregate time-series metrics, calculate growth rates, and test linear trend significance."""
    if date_col not in df.columns:
        return {"available": False, "reason": f"Date column '{date_col}' not found."}

    dt_series = _parse_dt(df[date_col])
    valid_mask = dt_series.notna()
    if int(valid_mask.sum()) < 3:
        return {"available": False, "reason": "Insufficient valid date records."}

    usable_metrics = [m for m in metric_cols if m in df.columns and m != date_col]
    work = pd.DataFrame({"__dt__": dt_series[valid_mask]})
    for m in usable_metrics:
        work[m] = pd.to_numeric(df.loc[valid_mask, m], errors="coerce")

    chosen_freq = choose_frequency(work["__dt__"], freq)
    work = work.set_index("__dt__").sort_index()

    agg_dict: Dict[str, Any] = {}
    for m in usable_metrics:
        agg_dict[m] = "sum"

    if usable_metrics:
        resampled = work.resample(chosen_freq).agg(agg_dict)
        resampled["record_count"] = work.resample(chosen_freq).size()
    else:
        resampled = work.resample(chosen_freq).size().to_frame(name="record_count")

    # Drop completely empty periods with 0 records
    resampled = resampled[resampled["record_count"] > 0]
    if len(resampled) < 2:
        return {"available": False, "reason": "Fewer than 2 distinct time periods available."}

    period_labels = [idx.strftime("%Y-%m-%d") for idx in resampled.index]
    series_list: List[Dict[str, Any]] = []
    target_cols = usable_metrics[:4] if usable_metrics else ["record_count"]

    for col in target_cols:
        vals = resampled[col].astype(float)
        pct_changes = vals.pct_change().replace([np.inf, -np.inf], np.nan) * 100.0
        x = np.arange(len(vals), dtype=float)
        slope, intercept, r_val, p_val, _ = stats.linregress(x, vals.values)

        first_val = float(vals.iloc[0])
        last_val = float(vals.iloc[-1])
        overall_change_pct = (
            round(((last_val - first_val) / abs(first_val)) * 100.0, 2)
            if first_val != 0
            else None
        )
        latest_growth = pct_changes.iloc[-1]

        peak_idx = vals.idxmax()
        trough_idx = vals.idxmin()

        direction = (
            "flat"
            if abs(float(r_val)) < 0.15 or float(p_val) >= 0.25
            else ("upward" if float(slope) > 0 else "downward")
        )

        series_list.append(
            {
                "metric": col,
                "periods": period_labels,
                "values": [round(float(v), 4) for v in vals.tolist()],
                "period_growth_pct": [
                    round(float(g), 2) if pd.notna(g) else None for g in pct_changes.tolist()
                ],
                "latest_period_growth_pct": round(float(latest_growth), 2)
                if pd.notna(latest_growth)
                else None,
                "overall_change_pct": overall_change_pct,
                "trend_direction": direction,
                "linear_slope_per_period": round(float(slope), 4),
                "trend_r_squared": round(float(r_val**2), 4),
                "trend_p_value": round(float(p_val), 6),
                "peak_period": peak_idx.strftime("%Y-%m-%d"),
                "peak_value": round(float(vals.loc[peak_idx]), 4),
                "trough_period": trough_idx.strftime("%Y-%m-%d"),
                "trough_value": round(float(vals.loc[trough_idx]), 4),
            }
        )

    return sanitize_for_json(
        {
            "available": True,
            "date_column": date_col,
            "frequency": chosen_freq,
            "period_count": int(len(resampled)),
            "start_date": period_labels[0],
            "end_date": period_labels[-1],
            "series": series_list,
        }
    )
