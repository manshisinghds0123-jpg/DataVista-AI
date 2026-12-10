"""Tests for CSV, multi-sheet Excel, JSON dashboard, and PDF report exports."""

from __future__ import annotations

import io
import json

import openpyxl

from tests.conftest import upload_sample_file


def test_export_csv_excel_json_and_pdf(client, user_a_headers):
    up = upload_sample_file(client, user_a_headers, "retail_sales.csv")
    ds_id = up.get_json()["dataset"]["dataset_id"]

    # 1. Filtered CSV export
    csv_res = client.post(
        f"/api/v1/datasets/{ds_id}/export/csv",
        json={"filters": {"categorical": {"region": ["Europe"]}}},
        headers=user_a_headers,
    )
    assert csv_res.status_code == 200
    csv_text = csv_res.data.decode("utf-8")
    assert "Europe" in csv_text
    assert "North America" not in csv_text

    # 2. Multi-sheet Excel export
    xlsx_res = client.get(
        f"/api/v1/datasets/{ds_id}/export/excel", headers=user_a_headers
    )
    assert xlsx_res.status_code == 200
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_res.data))
    assert {"Dataset", "KPIs", "Numeric_Summary", "Correlations", "Data_Quality"}.issubset(
        set(wb.sheetnames)
    )

    # 3. JSON dashboard export
    json_res = client.get(
        f"/api/v1/datasets/{ds_id}/export/json", headers=user_a_headers
    )
    assert json_res.status_code == 200
    dash_json = json.loads(json_res.data.decode("utf-8"))
    assert "kpis" in dash_json
    assert "charts" in dash_json

    # 4. PDF analytical report export
    pdf_res = client.get(
        f"/api/v1/datasets/{ds_id}/export/pdf", headers=user_a_headers
    )
    assert pdf_res.status_code == 200
    assert pdf_res.data.startswith(b"%PDF-")
    assert len(pdf_res.data) > 1500

    # 5. Report metadata recorded
    reps = client.get("/api/v1/reports", headers=user_a_headers)
    assert reps.status_code == 200
    assert len(reps.get_json()["items"]) == 1
