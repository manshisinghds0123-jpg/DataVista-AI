"""Ground-truth verification that analytics calculations match independent Pandas/NumPy math."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from tests.conftest import SAMPLE_DIR, upload_sample_file


def test_analytics_match_independent_pandas_calculations(client, user_a_headers):
    up = upload_sample_file(client, user_a_headers, "retail_sales.csv")
    ds_id = up.get_json()["dataset"]["dataset_id"]

    # Independent ground truth
    df = pd.read_csv(SAMPLE_DIR / "retail_sales.csv")
    expected_rev_sum = float(df["revenue"].sum())
    expected_rev_mean = float(df["revenue"].mean())
    expected_rev_median = float(df["revenue"].median())
    expected_rev_std = float(df["revenue"].std(ddof=1))
    expected_corr_rev_units = float(df["revenue"].corr(df["units_sold"]))
    expected_region_rev = df.groupby("region")["revenue"].sum().to_dict()

    # Fetch analytics summary from API
    res = client.get(
        f"/api/v1/datasets/{ds_id}/analytics/summary", headers=user_a_headers
    )
    assert res.status_code == 200
    analytics = res.get_json()["analytics"]

    rationale_by_method = {
        item["method"]: item for item in analytics["method_selection_rationale"]
    }
    assert rationale_by_method["Correlation Matrix (Pearson & Spearman)"]["selected"] is True
    assert rationale_by_method["Time-Series Trend & Growth Analysis"]["selected"] is True
    assert rationale_by_method["K-Means Segmentation"]["selected"] is True

    rev_stat = next(s for s in analytics["numeric_summary"] if s["column"] == "revenue")
    assert math.isclose(rev_stat["sum"], expected_rev_sum, rel_tol=1e-4)
    assert math.isclose(rev_stat["mean"], expected_rev_mean, rel_tol=1e-4)
    assert math.isclose(rev_stat["median"], expected_rev_median, rel_tol=1e-4)
    assert math.isclose(rev_stat["std"], expected_rev_std, rel_tol=1e-4)

    # Verify group-by breakdown accuracy
    region_gb = next(g for g in analytics["group_breakdowns"] if g["group_by"] == "region")
    for row in region_gb["rows"]:
        cat = row["category"]
        assert math.isclose(row["revenue"], expected_region_rev[cat], rel_tol=1e-4)

    # Verify correlation accuracy
    corr_res = client.get(
        f"/api/v1/datasets/{ds_id}/analytics/correlations", headers=user_a_headers
    )
    assert corr_res.status_code == 200
    pairs = corr_res.get_json()["significant_pairs"]
    match_pair = next(
        p
        for p in pairs
        if {p["column_a"], p["column_b"]} == {"revenue", "units_sold"}
    )
    assert math.isclose(match_pair["pearson_r"], expected_corr_rev_units, abs_tol=1e-3)


def test_anomalies_forecast_segmentation_and_feature_importance(client, user_a_headers):
    up = upload_sample_file(client, user_a_headers, "retail_sales.csv")
    ds_id = up.get_json()["dataset"]["dataset_id"]

    # Anomalies (row 27 has revenue=58000 outlier)
    anom = client.get(f"/api/v1/datasets/{ds_id}/analytics/anomalies", headers=user_a_headers)
    assert anom.status_code == 200
    anom_body = anom.get_json()
    assert anom_body["available"] is True
    assert any(u["column"] == "revenue" and u["outlier_count"] >= 1 for u in anom_body["univariate"])
    assert anom_body["multivariate"]["available"] is True

    # Time-series forecast
    fc = client.get(
        f"/api/v1/datasets/{ds_id}/analytics/forecast?metric_column=revenue&periods=4",
        headers=user_a_headers,
    )
    assert fc.status_code == 200
    fc_body = fc.get_json()
    assert fc_body["suitable"] is True
    assert fc_body["is_estimate"] is True
    assert len(fc_body["forecast"]) == 4

    # Segmentation (30 rows, multiple numeric columns -> suitable)
    seg = client.get(
        f"/api/v1/datasets/{ds_id}/analytics/segmentation?n_clusters=3",
        headers=user_a_headers,
    )
    assert seg.status_code == 200
    seg_body = seg.get_json()
    assert seg_body["suitable"] is True
    assert seg_body["cluster_count"] == 3
    assert sum(s["size"] for s in seg_body["segments"]) == 30

    # Feature importance
    fi = client.get(
        f"/api/v1/datasets/{ds_id}/analytics/feature-importance?target_column=revenue",
        headers=user_a_headers,
    )
    assert fi.status_code == 200
    fi_body = fi.get_json()
    assert fi_body["suitable"] is True
    assert len(fi_body["features"]) > 0


def test_ml_suitability_guard_on_small_dataset(client, user_a_headers):
    up = upload_sample_file(
        client,
        user_a_headers,
        "hr_workforce.xlsx",
        content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        extra_data={"sheet_name": "Department_Budgets"},
    )
    ds_id = up.get_json()["dataset"]["dataset_id"]

    # Only 5 rows -> segmentation must gracefully report unsuitable=False instead of crashing
    seg = client.get(f"/api/v1/datasets/{ds_id}/analytics/segmentation", headers=user_a_headers)
    assert seg.status_code == 200
    assert seg.get_json()["suitable"] is False

    # Full summary rationale must also record skipped ML methods clearly
    summary = client.get(f"/api/v1/datasets/{ds_id}/analytics/summary", headers=user_a_headers)
    assert summary.status_code == 200
    rationale = {
        r["method"]: r for r in summary.get_json()["analytics"]["method_selection_rationale"]
    }
    assert rationale["K-Means Segmentation"]["selected"] is False
    assert rationale["Feature Importance (RandomForest)"]["selected"] is False

