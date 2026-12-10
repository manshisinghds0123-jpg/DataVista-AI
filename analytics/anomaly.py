"""Statistical outlier (IQR / Z-score) and multivariate anomaly (IsolationForest) detection."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from utils.json_encoder import sanitize_for_json


def detect_anomalies(
    df: pd.DataFrame,
    numeric_cols: List[str],
    max_samples: int = 25,
) -> Dict[str, Any]:
    """Detect univariate outliers (IQR & Z-score) and multivariate anomalies (IsolationForest)."""
    usable = [c for c in numeric_cols if c in df.columns]
    if not usable:
        return {
            "available": False,
            "reason": "No numeric columns available for anomaly detection.",
            "univariate": [],
            "multivariate": {"available": False},
        }

    univariate_results: List[Dict[str, Any]] = []
    for col in usable[:12]:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s) < 5 or s.nunique() < 2:
            continue

        q25 = float(s.quantile(0.25))
        q75 = float(s.quantile(0.75))
        iqr = q75 - q25
        mean_val = float(s.mean())
        std_val = float(s.std(ddof=1))

        iqr_mask = (
            (s < (q25 - 1.5 * iqr)) | (s > (q75 + 1.5 * iqr))
            if iqr > 0
            else pd.Series(False, index=s.index)
        )
        z_scores = ((s - mean_val) / std_val).abs() if std_val > 0 else pd.Series(0.0, index=s.index)
        z_mask = z_scores >= 3.0

        combined_mask = iqr_mask | z_mask
        outlier_count = int(combined_mask.sum())
        if outlier_count == 0:
            continue

        outlier_indices = combined_mask[combined_mask].index
        sample_rows = []
        for idx in outlier_indices[:10]:
            sample_rows.append(
                {
                    "row_index": int(idx),
                    "value": round(float(s.loc[idx]), 4),
                    "z_score": round(float(z_scores.loc[idx]), 2),
                }
            )

        univariate_results.append(
            {
                "column": col,
                "outlier_count": outlier_count,
                "outlier_pct": round((outlier_count / len(s)) * 100.0, 2),
                "iqr_bounds": {
                    "lower": round(q25 - 1.5 * iqr, 4),
                    "upper": round(q75 + 1.5 * iqr, 4),
                },
                "sample_outliers": sample_rows,
            }
        )

    univariate_results.sort(key=lambda r: r["outlier_count"], reverse=True)

    # Multivariate IsolationForest when dataset is sufficiently sized
    multivariate: Dict[str, Any] = {"available": False}
    num_df = df[usable[:10]].apply(pd.to_numeric, errors="coerce").dropna()
    non_const = [c for c in num_df.columns if num_df[c].nunique() > 1]
    if len(num_df) >= 25 and len(non_const) >= 2:
        X = num_df[non_const].values
        scaled = StandardScaler().fit_transform(X)
        model = IsolationForest(
            n_estimators=100,
            contamination=0.05,
            random_state=42,
        )
        preds = model.fit_predict(scaled)
        scores = model.decision_function(scaled)
        anomaly_positions = np.where(preds == -1)[0]

        top_records: List[Dict[str, Any]] = []
        # Sort most anomalous first (lowest decision_function score)
        sorted_pos = anomaly_positions[np.argsort(scores[anomaly_positions])]
        for pos in sorted_pos[:max_samples]:
            orig_idx = num_df.index[pos]
            record = {
                "row_index": int(orig_idx),
                "anomaly_score": round(float(-scores[pos]), 4),
                "values": {c: round(float(num_df.loc[orig_idx, c]), 4) for c in non_const[:6]},
            }
            top_records.append(record)

        multivariate = {
            "available": True,
            "method": "IsolationForest",
            "features_used": non_const,
            "evaluated_rows": int(len(num_df)),
            "anomaly_count": int(len(anomaly_positions)),
            "anomaly_rate_pct": round((len(anomaly_positions) / len(num_df)) * 100.0, 2),
            "anomalous_records": top_records,
        }

    return sanitize_for_json(
        {
            "available": True,
            "univariate": univariate_results,
            "multivariate": multivariate,
        }
    )
