"""Tests for Ask Your Data, Gemini integration mocking, failure fallback, isolation, and AI insights."""

from __future__ import annotations

import math

import pandas as pd

from ai.gemini_client import GeminiServiceError
from tests.conftest import SAMPLE_DIR, upload_sample_file


def test_ask_your_data_deterministic_grounding_and_unanswerable(client, user_a_headers):
    up = upload_sample_file(client, user_a_headers, "retail_sales.csv")
    ds_id = up.get_json()["dataset"]["dataset_id"]

    df = pd.read_csv(SAMPLE_DIR / "retail_sales.csv")
    expected_max_rev = float(df["revenue"].max())
    expected_top_cat = df.groupby("category")["revenue"].sum().idxmax()

    # 1. Extremes question
    q1 = client.post(
        f"/api/v1/datasets/{ds_id}/ask",
        json={"question": "What is the highest and lowest revenue?"},
        headers=user_a_headers,
    )
    assert q1.status_code == 200
    b1 = q1.get_json()
    assert b1["answerable"] is True
    assert b1["ai_status"]["mode"] == "deterministic_only"
    rev_ext = next(e for e in b1["verified_evidence"]["extremes"] if e["column"] == "revenue")
    assert math.isclose(rev_ext["max_value"], expected_max_rev, rel_tol=1e-4)

    # 2. Best category question
    q2 = client.post(
        f"/api/v1/datasets/{ds_id}/ask",
        json={"question": "Which category performs best by revenue?"},
        headers=user_a_headers,
    )
    assert q2.status_code == 200
    b2 = q2.get_json()
    top_row = b2["verified_evidence"]["group_breakdown"]["rows"][0]
    assert top_row["category"] == expected_top_cat

    # 3. Unanswerable question outside dataset scope
    q3 = client.post(
        f"/api/v1/datasets/{ds_id}/ask",
        json={"question": "What was the weather rainfall during these orders?"},
        headers=user_a_headers,
    )
    assert q3.status_code == 200
    assert q3.get_json()["answerable"] is False

    # 4. Conversation history saved & clearable
    hist = client.get(f"/api/v1/datasets/{ds_id}/ask/history", headers=user_a_headers)
    assert hist.status_code == 200
    assert len(hist.get_json()["messages"]) == 6


def test_ask_your_data_with_gemini_mock_and_error_fallback(app, client, user_a_headers, monkeypatch):
    up = upload_sample_file(client, user_a_headers, "retail_sales.csv")
    ds_id = up.get_json()["dataset"]["dataset_id"]

    gemini = app.extensions["gemini_client"]
    monkeypatch.setattr(type(gemini), "is_configured", property(lambda self: True))
    monkeypatch.setattr(
        gemini,
        "generate_text",
        lambda prompt, **kw: "Electronics leads total revenue based on the verified calculations.",
    )

    ok_res = client.post(
        f"/api/v1/datasets/{ds_id}/ask",
        json={"question": "Which category performs best?"},
        headers=user_a_headers,
    )
    assert ok_res.status_code == 200
    ok_body = ok_res.get_json()
    assert ok_body["ai_status"]["mode"] == "gemini_grounded"
    assert "Electronics" in ok_body["answer"]

    # Simulate upstream Gemini failure -> must gracefully fall back without crashing
    def _boom(*_args, **_kwargs):
        raise GeminiServiceError("Upstream timeout", code="AI_UPSTREAM_ERROR")

    monkeypatch.setattr(gemini, "generate_text", _boom)
    fb_res = client.post(
        f"/api/v1/datasets/{ds_id}/ask",
        json={"question": "What are the key findings?"},
        headers=user_a_headers,
    )
    assert fb_res.status_code == 200
    fb_body = fb_res.get_json()
    assert fb_body["ai_status"]["mode"] == "deterministic_fallback"
    assert fb_body["ai_status"]["error"]["code"] == "AI_UPSTREAM_ERROR"
    assert len(fb_body["answer"]) > 20


def test_automatic_ai_insights(client, user_a_headers):
    up = upload_sample_file(client, user_a_headers, "retail_sales.csv")
    ds_id = up.get_json()["dataset"]["dataset_id"]

    res = client.get(f"/api/v1/datasets/{ds_id}/insights", headers=user_a_headers)
    assert res.status_code == 200
    body = res.get_json()
    assert len(body["insights"]) >= 3
    assert any(
        "causation" in c.lower() for c in body["limitations_and_caveats"]
    )
