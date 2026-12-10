"""Tests for automatic dashboard generation, dynamic filters, custom charts, saved CRUD, and sharing."""

from __future__ import annotations

import math

import pandas as pd

from tests.conftest import SAMPLE_DIR, upload_sample_file


def test_auto_dashboard_generation_and_plotly_specs(client, user_a_headers):
    up = upload_sample_file(client, user_a_headers, "retail_sales.csv")
    ds_id = up.get_json()["dataset"]["dataset_id"]

    gen = client.post(
        f"/api/v1/datasets/{ds_id}/dashboard/generate",
        json={"goal": "Analyze revenue growth by region and category", "save": True},
        headers=user_a_headers,
    )
    assert gen.status_code == 201
    dash = gen.get_json()["dashboard"]
    assert dash["row_count"] == 30
    assert len(dash["kpis"]) >= 4
    chart_types = {c["chart_type"] for c in dash["charts"]}
    assert "line" in chart_types
    assert "bar" in chart_types
    assert "choropleth" in chart_types
    assert "table" in chart_types

    # Verify structured dashboard sections cover all generated charts
    assert len(dash["sections"]) >= 3
    all_chart_ids = {c["chart_id"] for c in dash["charts"]}
    section_chart_ids = {
        cid for sec in dash["sections"] for cid in sec["chart_ids"]
    }
    assert section_chart_ids == all_chart_ids

    # Verify every Plotly chart has valid data & layout
    for chart in dash["charts"]:
        if chart["chart_type"] != "table":
            assert "data" in chart["plotly_spec"]
            assert "layout" in chart["plotly_spec"]
            assert len(chart["plotly_spec"]["data"]) >= 1


def test_dynamic_dashboard_filtering_matches_ground_truth(client, user_a_headers):
    up = upload_sample_file(client, user_a_headers, "retail_sales.csv")
    ds_id = up.get_json()["dataset"]["dataset_id"]

    df = pd.read_csv(SAMPLE_DIR / "retail_sales.csv")
    na_df = df[df["region"] == "North America"]
    expected_count = len(na_df)
    expected_rev = float(na_df["revenue"].sum())

    filt = client.post(
        f"/api/v1/datasets/{ds_id}/dashboard/filter",
        json={"filters": {"categorical": {"region": ["North America"]}}},
        headers=user_a_headers,
    )
    assert filt.status_code == 200
    dash = filt.get_json()["dashboard"]
    assert dash["row_count"] == expected_count
    rev_kpi = next(k for k in dash["kpis"] if k.get("column") == "revenue")
    assert math.isclose(rev_kpi["value"], expected_rev, rel_tol=1e-4)

    # Custom chart endpoint with filter
    custom = client.post(
        f"/api/v1/datasets/{ds_id}/charts/data",
        json={
            "chart_type": "bar",
            "x_column": "category",
            "y_column": "revenue",
            "aggregation": "sum",
            "filters": {"categorical": {"region": ["North America"]}},
        },
        headers=user_a_headers,
    )
    assert custom.status_code == 200
    assert custom.get_json()["chart"]["chart_type"] == "bar"


def test_saved_dashboard_crud_and_public_sharing(client, user_a_headers, user_b_headers):
    up = upload_sample_file(client, user_a_headers, "healthcare_patients.json", content_type="application/json")
    ds_id = up.get_json()["dataset"]["dataset_id"]

    gen = client.post(
        f"/api/v1/datasets/{ds_id}/dashboard/generate",
        json={"title": "Clinical Outcomes", "save": True},
        headers=user_a_headers,
    )
    dash_id = gen.get_json()["dashboard"]["dashboard_id"]

    # List Alice's dashboards
    lst = client.get("/api/v1/dashboards", headers=user_a_headers)
    assert lst.status_code == 200
    assert len(lst.get_json()["items"]) == 1

    # Bob cannot read Alice's private dashboard
    assert client.get(f"/api/v1/dashboards/{dash_id}", headers=user_b_headers).status_code == 403

    # Alice enables public sharing
    upd = client.patch(
        f"/api/v1/dashboards/{dash_id}",
        json={"title": "Clinical Outcomes v2", "is_public": True},
        headers=user_a_headers,
    )
    assert upd.status_code == 200
    share_token = upd.get_json()["dashboard"]["share_token"]
    assert share_token is not None

    # Public share URL works without authentication
    pub_res = client.get(f"/api/v1/dashboards/shared/{share_token}")
    assert pub_res.status_code == 200
    assert pub_res.get_json()["dashboard"]["title"] == "Clinical Outcomes v2"

    # Revoke sharing
    rev = client.patch(
        f"/api/v1/dashboards/{dash_id}",
        json={"revoke_share": True},
        headers=user_a_headers,
    )
    assert rev.status_code == 200
    assert client.get(f"/api/v1/dashboards/shared/{share_token}").status_code == 404

    # Delete dashboard
    assert client.delete(f"/api/v1/dashboards/{dash_id}", headers=user_a_headers).status_code == 200
    assert client.get(f"/api/v1/dashboards/{dash_id}", headers=user_a_headers).status_code == 404
