"""Conditional machine learning analytics: K-Means segmentation, time-series forecasting, and feature importance."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, silhouette_score
from sklearn.preprocessing import StandardScaler

from analytics.timeseries import analyze_time_series, detect_primary_date_column
from utils.json_encoder import sanitize_for_json


def run_segmentation(
    df: pd.DataFrame,
    numeric_cols: List[str],
    n_clusters: Optional[int] = None,
) -> Dict[str, Any]:
    """Run K-Means clustering only if dataset meets strict suitability checks."""
    usable = [c for c in numeric_cols if c in df.columns]
    if len(usable) < 2:
        return {
            "suitable": False,
            "reason": "At least 2 numeric columns are required for segmentation.",
        }

    num_df = df[usable[:8]].apply(pd.to_numeric, errors="coerce").dropna()
    usable = [c for c in num_df.columns if num_df[c].nunique() > 1]
    if len(usable) < 2:
        return {
            "suitable": False,
            "reason": "At least 2 non-constant numeric columns are required for segmentation.",
        }

    if len(num_df) < 20:
        return {
            "suitable": False,
            "reason": f"At least 20 complete rows are required for reliable clustering (found {len(num_df)}).",
        }

    X = num_df[usable].values
    X_scaled = StandardScaler().fit_transform(X)

    # Cap sample for silhouette calculation on huge datasets
    if n_clusters is not None:
        best_k = max(2, min(8, int(n_clusters)))
        best_model = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(X_scaled)
        best_sil = float(
            silhouette_score(
                X_scaled[:2000],
                best_model.labels_[:2000],
            )
        )
    else:
        best_k = 2
        best_sil = -1.0
        best_model = None
        max_k = min(5, len(num_df) - 1)
        for k in range(2, max_k + 1):
            model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
            sil = float(silhouette_score(X_scaled[:2000], model.labels_[:2000]))
            if sil > best_sil:
                best_sil = sil
                best_k = k
                best_model = model

    assert best_model is not None
    labels = best_model.labels_
    clustered = num_df[usable].copy()
    clustered["__cluster__"] = labels

    overall_means = clustered[usable].mean()
    segments: List[Dict[str, Any]] = []
    for cid in range(best_k):
        sub = clustered[clustered["__cluster__"] == cid]
        size = int(len(sub))
        centroids = {c: round(float(sub[c].mean()), 4) for c in usable}
        # Identify distinguishing features vs overall mean
        traits: List[str] = []
        for c in usable[:4]:
            ov = float(overall_means[c])
            if ov != 0:
                diff_pct = ((centroids[c] - ov) / abs(ov)) * 100.0
                if abs(diff_pct) >= 15:
                    direction = "higher" if diff_pct > 0 else "lower"
                    traits.append(f"{abs(round(diff_pct, 1))}% {direction} {c}")
        segments.append(
            {
                "segment_id": int(cid + 1),
                "label": f"Segment {cid + 1}",
                "size": size,
                "share_pct": round((size / len(clustered)) * 100.0, 2),
                "centroid_means": centroids,
                "distinguishing_traits": traits,
            }
        )

    segments.sort(key=lambda s: s["size"], reverse=True)
    return sanitize_for_json(
        {
            "suitable": True,
            "is_estimate": True,
            "method": "KMeans",
            "features_used": usable,
            "evaluated_rows": int(len(clustered)),
            "cluster_count": best_k,
            "silhouette_score": round(best_sil, 4),
            "separation_quality": (
                "strong" if best_sil >= 0.5 else "moderate" if best_sil >= 0.25 else "weak"
            ),
            "segments": segments,
        }
    )


def run_forecast(
    df: pd.DataFrame,
    datetime_cols: List[str],
    numeric_cols: List[str],
    date_col: Optional[str] = None,
    metric_col: Optional[str] = None,
    periods: int = 6,
    freq: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate a statistical trend forecast when sufficient historical time periods exist."""
    chosen_date = date_col or detect_primary_date_column(df, datetime_cols)
    if not chosen_date:
        return {
            "suitable": False,
            "reason": "No suitable datetime column is available for forecasting.",
        }

    chosen_metric = metric_col or (numeric_cols[0] if numeric_cols else None)
    if not chosen_metric or chosen_metric not in df.columns:
        return {
            "suitable": False,
            "reason": "No numeric metric column is available for forecasting.",
        }

    ts = analyze_time_series(df, chosen_date, [chosen_metric], freq=freq)
    if not ts.get("available"):
        return {"suitable": False, "reason": ts.get("reason", "Time series unavailable.")}

    s = ts["series"][0]
    hist_dates = s["periods"]
    hist_vals = np.array(s["values"], dtype=float)
    n = len(hist_vals)
    if n < 6:
        return {
            "suitable": False,
            "reason": f"At least 6 historical time periods are needed for forecasting (found {n}).",
        }

    periods = max(1, min(24, int(periods)))
    x = np.arange(n, dtype=float)
    slope, intercept = np.polyfit(x, hist_vals, 1)
    fitted = intercept + slope * x
    residuals = hist_vals - fitted
    rmse = float(np.sqrt(mean_squared_error(hist_vals, fitted)))
    mae = float(mean_absolute_error(hist_vals, fitted))
    std_err = float(np.std(residuals, ddof=2)) if n > 2 else rmse

    # Generate future date labels using pandas date_range
    last_dt = pd.to_datetime(hist_dates[-1])
    freq_code = ts["frequency"]
    future_dates = pd.date_range(start=last_dt, periods=periods + 1, freq=freq_code)[1:]

    forecast_points: List[Dict[str, Any]] = []
    for idx, f_dt in enumerate(future_dates):
        step_x = float(n + idx)
        pred = float(intercept + slope * step_x)
        # Prediction interval widens modestly with forecast horizon
        margin = 1.96 * std_err * np.sqrt(1.0 + (1.0 / n) + ((step_x - x.mean()) ** 2) / max(1.0, np.sum((x - x.mean()) ** 2)))
        forecast_points.append(
            {
                "period": f_dt.strftime("%Y-%m-%d"),
                "predicted_value": round(pred, 4),
                "lower_95_ci": round(pred - float(margin), 4),
                "upper_95_ci": round(pred + float(margin), 4),
            }
        )

    return sanitize_for_json(
        {
            "suitable": True,
            "is_estimate": True,
            "disclaimer": "Forecasts are statistical trend projections based on historical values, not guaranteed future outcomes.",
            "method": "Linear Trend Regression with 95% Prediction Intervals",
            "date_column": chosen_date,
            "metric": chosen_metric,
            "frequency": freq_code,
            "historical_periods": hist_dates,
            "historical_values": [round(float(v), 4) for v in hist_vals.tolist()],
            "fitted_values": [round(float(v), 4) for v in fitted.tolist()],
            "forecast": forecast_points,
            "model_fit": {
                "rmse": round(rmse, 4),
                "mae": round(mae, 4),
                "r_squared": s["trend_r_squared"],
                "slope_per_period": round(float(slope), 4),
            },
        }
    )


def compute_feature_importance(
    df: pd.DataFrame,
    target_col: str,
    numeric_cols: List[str],
    categorical_cols: List[str],
) -> Dict[str, Any]:
    """Estimate feature association strength with a numeric target column using RandomForest."""
    if target_col not in df.columns:
        return {"suitable": False, "reason": f"Target column '{target_col}' not found."}

    y = pd.to_numeric(df[target_col], errors="coerce")
    valid_mask = y.notna()
    if int(valid_mask.sum()) < 25 or y[valid_mask].nunique() < 3:
        return {
            "suitable": False,
            "reason": "Feature importance requires at least 25 non-null rows and a varying numeric target.",
        }

    num_feats = [c for c in numeric_cols if c != target_col and c in df.columns][:10]
    cat_feats = [
        c for c in categorical_cols
        if c != target_col and c in df.columns and 2 <= df[c].nunique(dropna=True) <= 15
    ][:5]

    if not num_feats and not cat_feats:
        return {"suitable": False, "reason": "No suitable predictor columns available."}

    X_df = pd.DataFrame(index=df.index[valid_mask])
    for col in num_feats:
        s = pd.to_numeric(df.loc[valid_mask, col], errors="coerce")
        X_df[col] = s.fillna(s.median())

    for col in cat_feats:
        dummies = pd.get_dummies(
            df.loc[valid_mask, col].fillna("Missing").astype(str),
            prefix=col,
            dtype=float,
        )
        X_df = pd.concat([X_df, dummies], axis=1)

    if X_df.shape[1] == 0:
        return {"suitable": False, "reason": "No usable features after encoding."}

    rf = RandomForestRegressor(n_estimators=60, max_depth=8, random_state=42, n_jobs=1)
    rf.fit(X_df.values, y[valid_mask].values)
    r2_score = float(rf.score(X_df.values, y[valid_mask].values))

    # Aggregate dummy importances back to original column name
    raw_importances: Dict[str, float] = {}
    for feat_name, imp in zip(X_df.columns, rf.feature_importances_):
        orig_col = feat_name
        for cat in cat_feats:
            if feat_name.startswith(f"{cat}_"):
                orig_col = cat
                break
        raw_importances[orig_col] = raw_importances.get(orig_col, 0.0) + float(imp)

    ranked = sorted(
        [
            {"feature": k, "importance_score": round(v, 4), "importance_pct": round(v * 100.0, 2)}
            for k, v in raw_importances.items()
        ],
        key=lambda item: item["importance_score"],
        reverse=True,
    )

    return sanitize_for_json(
        {
            "suitable": True,
            "is_estimate": True,
            "disclaimer": "Feature importance measures predictive association in this dataset, not causal proof.",
            "target_column": target_col,
            "in_sample_r2": round(r2_score, 4),
            "features": ranked[:12],
        }
    )
