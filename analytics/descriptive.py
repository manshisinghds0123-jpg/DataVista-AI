"""Descriptive statistics, distributions, group-by, correlations, and comparative statistical tests."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from utils.json_encoder import sanitize_for_json


def _to_numeric_df(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in cols:
        if col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce")
    return out


def compute_numeric_summary(df: pd.DataFrame, numeric_cols: List[str]) -> List[Dict[str, Any]]:
    """Compute exact descriptive statistics for all numeric columns."""
    summaries: List[Dict[str, Any]] = []
    num_df = _to_numeric_df(df, numeric_cols)

    for col in numeric_cols:
        if col not in num_df.columns:
            continue
        s = num_df[col].dropna()
        if len(s) == 0:
            continue
        mean_val = float(s.mean())
        std_val = float(s.std(ddof=1)) if len(s) > 1 else 0.0
        q25 = float(s.quantile(0.25))
        q75 = float(s.quantile(0.75))
        cv = round(abs(std_val / mean_val), 4) if mean_val != 0 else None

        summaries.append(
            {
                "column": col,
                "count": int(len(s)),
                "missing_count": int(df[col].isna().sum()),
                "sum": round(float(s.sum()), 6),
                "mean": round(mean_val, 6),
                "median": round(float(s.median()), 6),
                "std": round(std_val, 6),
                "min": round(float(s.min()), 6),
                "max": round(float(s.max()), 6),
                "range": round(float(s.max() - s.min()), 6),
                "q25": round(q25, 6),
                "q75": round(q75, 6),
                "iqr": round(q75 - q25, 6),
                "skewness": round(float(s.skew()) if len(s) > 2 else 0.0, 4),
                "kurtosis": round(float(s.kurtosis()) if len(s) > 3 else 0.0, 4),
                "coefficient_of_variation": cv,
            }
        )
    return sanitize_for_json(summaries)


def compute_categorical_summary(
    df: pd.DataFrame, categorical_cols: List[str], top_n: int = 10
) -> List[Dict[str, Any]]:
    """Compute frequency distributions and concentration metrics for categorical columns."""
    summaries: List[Dict[str, Any]] = []
    for col in categorical_cols:
        if col not in df.columns:
            continue
        s = df[col].dropna().astype(str).str.strip()
        total = len(s)
        if total == 0:
            continue
        vc = s.value_counts()
        top_items = [
            {
                "category": str(k),
                "count": int(v),
                "share_pct": round((int(v) / total) * 100.0, 2),
            }
            for k, v in vc.head(top_n).items()
        ]
        probs = vc.values / total
        entropy = float(-np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0))))
        summaries.append(
            {
                "column": col,
                "non_null_count": int(total),
                "unique_categories": int(len(vc)),
                "dominant_category": top_items[0]["category"] if top_items else None,
                "dominant_share_pct": top_items[0]["share_pct"] if top_items else 0.0,
                "shannon_entropy": round(entropy, 4),
                "top_categories": top_items,
            }
        )
    return sanitize_for_json(summaries)


def compute_correlations(df: pd.DataFrame, numeric_cols: List[str]) -> Dict[str, Any]:
    """Compute Pearson and Spearman correlation matrices plus statistical p-values."""
    usable = [c for c in numeric_cols if c in df.columns]
    if len(usable) < 2:
        return {"columns": usable, "pearson_matrix": [], "spearman_matrix": [], "significant_pairs": []}

    num_df = _to_numeric_df(df, usable)
    # Filter out constant columns
    usable = [c for c in usable if num_df[c].dropna().nunique() > 1]
    if len(usable) < 2:
        return {"columns": usable, "pearson_matrix": [], "spearman_matrix": [], "significant_pairs": []}

    num_df = num_df[usable]
    pearson = num_df.corr(method="pearson").fillna(0.0)
    spearman = num_df.corr(method="spearman").fillna(0.0)

    pairs: List[Dict[str, Any]] = []
    for i in range(len(usable)):
        for j in range(i + 1, len(usable)):
            c1, c2 = usable[i], usable[j]
            paired = num_df[[c1, c2]].dropna()
            if len(paired) < 3:
                continue
            r_val, p_val = stats.pearsonr(paired[c1], paired[c2])
            rho_val, _ = stats.spearmanr(paired[c1], paired[c2])
            if np.isnan(r_val):
                continue
            pairs.append(
                {
                    "column_a": c1,
                    "column_b": c2,
                    "pearson_r": round(float(r_val), 4),
                    "spearman_rho": round(float(rho_val) if not np.isnan(rho_val) else 0.0, 4),
                    "p_value": round(float(p_val), 6),
                    "sample_size": int(len(paired)),
                    "strength": (
                        "strong"
                        if abs(float(r_val)) >= 0.7
                        else "moderate"
                        if abs(float(r_val)) >= 0.4
                        else "weak"
                    ),
                    "direction": "positive" if float(r_val) >= 0 else "negative",
                    "statistically_significant": bool(p_val < 0.05),
                }
            )

    pairs.sort(key=lambda p: abs(p["pearson_r"]), reverse=True)
    return sanitize_for_json(
        {
            "columns": usable,
            "pearson_matrix": pearson.round(4).values.tolist(),
            "spearman_matrix": spearman.round(4).values.tolist(),
            "significant_pairs": pairs[:20],
        }
    )


def compute_groupby_analysis(
    df: pd.DataFrame,
    group_col: str,
    metric_cols: List[str],
    agg_fn: str = "sum",
    top_n: int = 15,
) -> Dict[str, Any]:
    """Compute ranked group-by aggregations with exact totals and percentage shares."""
    if group_col not in df.columns:
        return {"group_by": group_col, "rows": []}

    valid_metrics = [m for m in metric_cols if m in df.columns and m != group_col]
    work = df[[group_col] + valid_metrics].copy()
    work[group_col] = work[group_col].fillna("Missing").astype(str).str.strip()
    for m in valid_metrics:
        work[m] = pd.to_numeric(work[m], errors="coerce")

    grouped = work.groupby(group_col, dropna=False)
    row_counts = grouped.size().rename("record_count")

    if not valid_metrics:
        agg_df = row_counts.to_frame().sort_values("record_count", ascending=False).head(top_n)
        total_records = max(1, len(work))
        rows = [
            {
                "category": str(idx),
                "record_count": int(row["record_count"]),
                "record_share_pct": round((int(row["record_count"]) / total_records) * 100.0, 2),
            }
            for idx, row in agg_df.iterrows()
        ]
        return sanitize_for_json({"group_by": group_col, "aggregation": "count", "rows": rows})

    primary_metric = valid_metrics[0]
    fn = agg_fn if agg_fn in {"sum", "mean", "median", "min", "max"} else "sum"
    metric_agg = grouped[valid_metrics].agg(fn)
    combined = pd.concat([row_counts, metric_agg], axis=1)
    combined = combined.sort_values(primary_metric, ascending=False)

    total_primary = float(work[primary_metric].sum()) if fn == "sum" else None
    top_slice = combined.head(top_n)

    rows: List[Dict[str, Any]] = []
    for idx, row in top_slice.iterrows():
        entry: Dict[str, Any] = {
            "category": str(idx),
            "record_count": int(row["record_count"]),
        }
        for m in valid_metrics:
            val = row[m]
            entry[m] = round(float(val), 6) if pd.notna(val) else None
        if total_primary and total_primary != 0 and pd.notna(row[primary_metric]):
            entry[f"{primary_metric}_share_pct"] = round(
                (float(row[primary_metric]) / total_primary) * 100.0, 2
            )
        rows.append(entry)

    return sanitize_for_json(
        {
            "group_by": group_col,
            "aggregation": fn,
            "primary_metric": primary_metric,
            "total_groups": int(len(combined)),
            "rows": rows,
        }
    )


def compute_comparative_analysis(
    df: pd.DataFrame,
    categorical_cols: List[str],
    numeric_cols: List[str],
    max_pairs: int = 6,
) -> List[Dict[str, Any]]:
    """Compare numerical metrics across categorical segments using ANOVA F-tests."""
    comparisons: List[Dict[str, Any]] = []
    if not categorical_cols or not numeric_cols:
        return comparisons

    # Prefer low-to-medium cardinality categories (2..20 unique values)
    suitable_cats = []
    for cat in categorical_cols:
        if cat in df.columns:
            nunique = int(df[cat].dropna().nunique())
            if 2 <= nunique <= 20:
                suitable_cats.append((cat, nunique))
    suitable_cats.sort(key=lambda item: item[1])

    for cat, _ in suitable_cats[:3]:
        for metric in numeric_cols[:3]:
            if len(comparisons) >= max_pairs:
                break
            if metric not in df.columns or metric == cat:
                continue

            sub = df[[cat, metric]].copy()
            sub[metric] = pd.to_numeric(sub[metric], errors="coerce")
            sub = sub.dropna()
            if len(sub) < 6:
                continue

            sub[cat] = sub[cat].astype(str).str.strip()
            groups_data = [grp[metric].values for _, grp in sub.groupby(cat) if len(grp) >= 2]
            p_value = None
            f_stat = None
            if len(groups_data) >= 2:
                try:
                    f_val, p_val = stats.f_oneway(*groups_data)
                    if not np.isnan(f_val) and not np.isnan(p_val):
                        f_stat = round(float(f_val), 4)
                        p_value = round(float(p_val), 6)
                except Exception:
                    pass

            summary_tbl = (
                sub.groupby(cat)[metric]
                .agg(["count", "sum", "mean", "median"])
                .sort_values("sum", ascending=False)
                .head(12)
            )
            group_rows = [
                {
                    "category": str(idx),
                    "count": int(r["count"]),
                    "sum": round(float(r["sum"]), 4),
                    "mean": round(float(r["mean"]), 4),
                    "median": round(float(r["median"]), 4),
                }
                for idx, r in summary_tbl.iterrows()
            ]
            comparisons.append(
                {
                    "dimension": cat,
                    "metric": metric,
                    "f_statistic": f_stat,
                    "p_value": p_value,
                    "statistically_different": bool(p_value is not None and p_value < 0.05),
                    "top_group": group_rows[0] if group_rows else None,
                    "bottom_group": group_rows[-1] if group_rows else None,
                    "groups": group_rows,
                }
            )

    return sanitize_for_json(comparisons)


def compute_distributions(
    df: pd.DataFrame, numeric_cols: List[str], bins: int = 15
) -> Dict[str, Any]:
    """Compute exact histogram bin distributions for numeric columns."""
    out: Dict[str, Any] = {}
    for col in numeric_cols[:8]:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s) < 3 or s.nunique() < 2:
            continue
        counts, edges = np.histogram(s.values, bins=min(bins, max(3, int(s.nunique()))))
        out[col] = {
            "bin_edges": [round(float(e), 4) for e in edges.tolist()],
            "counts": [int(c) for c in counts.tolist()],
        }
    return sanitize_for_json(out)
