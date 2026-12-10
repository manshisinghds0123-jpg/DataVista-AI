"""Tests for CSV/Excel/JSON uploads, invalid files, encoding, profiling, and non-destructive cleaning."""

from __future__ import annotations

import io

from tests.conftest import upload_sample_file


def test_csv_upload_and_pagination_preview(client, user_a_headers):
    res = upload_sample_file(client, user_a_headers, "retail_sales.csv")
    assert res.status_code == 201
    ds = res.get_json()["dataset"]
    assert ds["row_count"] == 30
    assert ds["column_count"] == 9
    assert ds["format"] == "csv"
    assert "order_date" in ds["profile"]["summary"]["datetime_columns"]
    assert "country" in ds["profile"]["summary"]["geographic_columns"]

    # Pagination preview
    p1 = client.get(
        f"/api/v1/datasets/{ds['dataset_id']}/preview?page=1&page_size=10",
        headers=user_a_headers,
    )
    assert p1.status_code == 200
    p1_data = p1.get_json()
    assert len(p1_data["rows"]) == 10
    assert p1_data["pagination"]["total_rows"] == 30
    assert p1_data["pagination"]["total_pages"] == 3


def test_excel_multisheet_upload_and_sheet_switching(client, user_a_headers):
    res = upload_sample_file(
        client,
        user_a_headers,
        "hr_workforce.xlsx",
        content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    assert res.status_code == 201
    ds = res.get_json()["dataset"]
    ds_id = ds["dataset_id"]
    assert ds["sheet_names"] == ["Employees", "Department_Budgets"]
    assert ds["selected_sheet"] == "Employees"
    assert ds["row_count"] == 10

    # List sheets endpoint
    sheets_res = client.get(f"/api/v1/datasets/{ds_id}/sheets", headers=user_a_headers)
    assert sheets_res.status_code == 200
    assert sheets_res.get_json()["sheet_names"] == ["Employees", "Department_Budgets"]

    # Switch active sheet to Department_Budgets
    sel_res = client.post(
        f"/api/v1/datasets/{ds_id}/sheets/select",
        json={"sheet_name": "Department_Budgets"},
        headers=user_a_headers,
    )
    assert sel_res.status_code == 200
    updated = sel_res.get_json()["dataset"]
    assert updated["selected_sheet"] == "Department_Budgets"
    assert updated["row_count"] == 5
    assert "annual_budget" in updated["profile"]["summary"]["numeric_columns"]


def test_json_upload_and_nested_records(client, user_a_headers):
    res = upload_sample_file(
        client,
        user_a_headers,
        "healthcare_patients.json",
        content_type="application/json",
    )
    assert res.status_code == 201
    ds = res.get_json()["dataset"]
    assert ds["row_count"] == 25
    assert ds["format"] == "json"
    assert "treatment_cost" in ds["profile"]["summary"]["numeric_columns"]


def test_latin1_csv_and_duplicate_column_headers(client, user_a_headers):
    csv_bytes = "city;amount;amount\nM\u00fcnchen;100;100\nZ\u00fcrich;200;200\n".encode("latin-1")
    res = client.post(
        "/api/v1/datasets/upload",
        data={"file": (io.BytesIO(csv_bytes), "europe.csv", "text/csv")},
        headers=user_a_headers,
        content_type="multipart/form-data",
    )
    assert res.status_code == 201
    ds = res.get_json()["dataset"]
    assert ds["delimiter"] == ";"
    assert "amount" in ds["duplicate_column_headers"]
    assert len(ds["profile"]["summary"]["duplicate_column_groups"]) == 1


def test_invalid_uploads_rejected_cleanly(client, user_a_headers):
    # 1. Empty file
    r1 = client.post(
        "/api/v1/datasets/upload",
        data={"file": (io.BytesIO(b""), "empty.csv", "text/csv")},
        headers=user_a_headers,
        content_type="multipart/form-data",
    )
    assert r1.status_code == 400

    # 2. Unsupported extension
    r2 = client.post(
        "/api/v1/datasets/upload",
        data={"file": (io.BytesIO(b"hello"), "malware.exe", "application/octet-stream")},
        headers=user_a_headers,
        content_type="multipart/form-data",
    )
    assert r2.status_code == 415

    # 3. Spoofed xlsx (plain text renamed to .xlsx)
    r3 = client.post(
        "/api/v1/datasets/upload",
        data={"file": (io.BytesIO(b"not a zip file"), "fake.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
        headers=user_a_headers,
        content_type="multipart/form-data",
    )
    assert r3.status_code == 400

    # 4. Binary signature disguised as .csv
    r4 = client.post(
        "/api/v1/datasets/upload",
        data={"file": (io.BytesIO(b"%PDF-1.4\n..."), "fake.csv", "text/csv")},
        headers=user_a_headers,
        content_type="multipart/form-data",
    )
    assert r4.status_code == 415

    # 5. Malformed JSON
    r5 = client.post(
        "/api/v1/datasets/upload",
        data={"file": (io.BytesIO(b'[{"a": 1,'), "broken.json", "application/json")},
        headers=user_a_headers,
        content_type="multipart/form-data",
    )
    assert r5.status_code == 400

    # 6. Oversized file (> 2MB in testing config)
    huge = b"a,b\n" + (b"1,2\n" * 600_000)
    r6 = client.post(
        "/api/v1/datasets/upload",
        data={"file": (io.BytesIO(huge), "huge.csv", "text/csv")},
        headers=user_a_headers,
        content_type="multipart/form-data",
    )
    assert r6.status_code == 413


def test_messy_dataset_profiling_and_non_destructive_cleaning(client, user_a_headers):
    up = upload_sample_file(client, user_a_headers, "messy_marketing.csv")
    assert up.status_code == 201
    ds = up.get_json()["dataset"]
    ds_id = ds["dataset_id"]

    # Should detect 1 duplicate row, missing values, whitespace/casing, and currency string column
    assert ds["profile"]["summary"]["duplicate_rows"] == 1
    assert ds["profile"]["summary"]["missing_cells"] == 2
    sug_ops = {s["operation"] for s in ds["cleaning_suggestions"]}
    assert {"remove_duplicates", "normalize_case", "coerce_numeric", "parse_dates"}.issubset(sug_ops)

    # Quality report endpoint
    q_res = client.get(f"/api/v1/datasets/{ds_id}/quality", headers=user_a_headers)
    assert q_res.status_code == 200
    q_body = q_res.get_json()
    assert q_body["summary"]["duplicate_rows"] == 1
    assert "overall_score" in q_body["quality"]
    assert len(q_body["columns_with_issues"]) >= 1
    assert len(q_body["cleaning_suggestions"]) >= 1

    # Dry-run cleaning preview (must NOT mutate stored dataset)
    planned_ops = [
        {"operation": "remove_duplicates"},
        {"operation": "trim_whitespace", "column": "channel"},
        {"operation": "normalize_case", "column": "channel", "params": {"case": "title"}},
        {"operation": "coerce_numeric", "column": "revenue_str"},
        {"operation": "parse_dates", "column": "campaign_date"},
        {"operation": "fill_missing", "column": "budget", "params": {"strategy": "median"}},
    ]
    prev_clean = client.post(
        f"/api/v1/datasets/{ds_id}/clean/preview",
        json={"operations": planned_ops},
        headers=user_a_headers,
    )
    assert prev_clean.status_code == 200
    prev_body = prev_clean.get_json()
    assert prev_body["preview_only"] is True
    assert prev_body["before"]["row_count"] == 10
    assert prev_body["before"]["duplicate_rows"] == 1
    assert prev_body["after"]["row_count"] == 9
    assert prev_body["after"]["duplicate_rows"] == 0

    # Confirm persisted cleaned version is still untouched (10 rows) after dry-run preview
    still_untouched = client.get(
        f"/api/v1/datasets/{ds_id}/preview?version=cleaned",
        headers=user_a_headers,
    )
    assert still_untouched.status_code == 200
    assert still_untouched.get_json()["pagination"]["total_rows"] == 10

    # Apply explicit cleaning plan
    clean_res = client.post(
        f"/api/v1/datasets/{ds_id}/clean",
        json={"operations": planned_ops},
        headers=user_a_headers,
    )
    assert clean_res.status_code == 200
    cleaned_body = clean_res.get_json()
    assert cleaned_body["profile"]["summary"]["row_count"] == 9
    assert cleaned_body["profile"]["summary"]["duplicate_rows"] == 0
    assert "revenue_str" in cleaned_body["profile"]["summary"]["numeric_columns"]

    # Verify raw original data is STILL preserved intact (10 rows)!
    raw_prev = client.get(
        f"/api/v1/datasets/{ds_id}/preview?version=raw",
        headers=user_a_headers,
    )
    assert raw_prev.status_code == 200
    assert raw_prev.get_json()["pagination"]["total_rows"] == 10

    cleaned_prev = client.get(
        f"/api/v1/datasets/{ds_id}/preview?version=cleaned",
        headers=user_a_headers,
    )
    assert cleaned_prev.status_code == 200
    assert cleaned_prev.get_json()["pagination"]["total_rows"] == 9

    # Reset cleaned back to raw
    reset_res = client.post(f"/api/v1/datasets/{ds_id}/reset", headers=user_a_headers)
    assert reset_res.status_code == 200
    assert reset_res.get_json()["profile"]["summary"]["row_count"] == 10


def test_max_rows_for_full_compute_enforced(tmp_path, user_a_headers):
    from app import create_app

    capped_app = create_app(
        env_name="testing",
        config_overrides={
            "LOCAL_STORAGE_DIR": tmp_path / "capped_storage",
            "GEMINI_API_KEY": "",
            "MAX_ROWS_FOR_FULL_COMPUTE": 5,
            "ALLOW_DEV_AUTH": True,
        },
    )
    capped_client = capped_app.test_client()
    res = upload_sample_file(capped_client, user_a_headers, "retail_sales.csv")
    assert res.status_code == 413
    assert "exceeds" in res.get_json()["error"]["message"].lower()

