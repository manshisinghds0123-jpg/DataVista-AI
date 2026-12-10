"""Tests for app startup, optional Firebase dev mode, production auth lockdown, and multi-user isolation."""

from __future__ import annotations

from pathlib import Path

from app import create_app
from database.firebase_client import get_firebase_status, reset_firebase_for_tests
from tests.conftest import upload_sample_file


def test_health_and_readiness_endpoints(client):
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    body = res.get_json()
    assert body["success"] is True
    assert body["status"] == "healthy"
    assert body["running_mode"] == "testing"

    ready = client.get("/api/v1/health/ready")
    assert ready.status_code == 200
    rbody = ready.get_json()
    assert rbody["success"] is True
    assert rbody["running_mode"] == "testing"
    assert rbody["capabilities"]["dev_auth_fallback_active"] is True
    assert rbody["capabilities"]["auth_mode"] == "local_dev_auth"
    assert rbody["capabilities"]["metadata_backend"] == "local_json_store"
    assert rbody["capabilities"]["storage_backend"] == "local_filesystem"


def test_local_development_mode_runs_without_firebase_credentials(tmp_path: Path):
    reset_firebase_for_tests()
    dev_app = create_app(
        env_name="development",
        config_overrides={
            "LOCAL_STORAGE_DIR": tmp_path / "dev_store",
            "FIREBASE_CREDENTIALS_JSON": "",
            "FIREBASE_CREDENTIAL_BASE64": "",
            "FIREBASE_CREDENTIAL_PATH": "",
            "FIREBASE_PROJECT_ID": "",
            "FIREBASE_STORAGE_BUCKET": "",
        },
    )
    dev_client = dev_app.test_client()

    status = get_firebase_status()
    assert status["firebase_initialized"] is False
    assert status["metadata_backend"] == "local_json_store"
    assert status["storage_backend"] == "local_filesystem"

    ready = dev_client.get("/api/v1/health/ready")
    assert ready.status_code == 200
    rjson = ready.get_json()
    assert rjson["running_mode"] == "local_development"
    assert rjson["capabilities"]["auth_mode"] == "local_dev_auth"

    # Full end-to-end dataset flow works locally without Firebase
    headers = {"X-Dev-User-Id": "local_dev_user"}
    up = upload_sample_file(dev_client, headers, "retail_sales.csv")
    assert up.status_code == 201
    ds_id = up.get_json()["dataset"]["dataset_id"]

    dash = dev_client.post(
        f"/api/v1/datasets/{ds_id}/dashboard/generate",
        json={"save": True},
        headers=headers,
    )
    assert dash.status_code == 201
    assert len(dash.get_json()["dashboard"]["charts"]) >= 4
    reset_firebase_for_tests()


def test_unauthenticated_requests_rejected(client):
    res = client.get("/api/v1/datasets")
    assert res.status_code == 401
    assert res.get_json()["error"]["code"] == "UNAUTHORIZED"

    res_bad_header = client.get(
        "/api/v1/datasets", headers={"Authorization": "Basic abc123"}
    )
    assert res_bad_header.status_code == 401


def test_production_mode_never_allows_dev_auth_even_if_overridden(tmp_path: Path):
    reset_firebase_for_tests()
    prod_app = create_app(
        env_name="production",
        config_overrides={
            "LOCAL_STORAGE_DIR": tmp_path / "prod_store",
            "ALLOW_DEV_AUTH": True,  # Attempted insecure override must be blocked
        },
    )
    assert prod_app.config["ALLOW_DEV_AUTH"] is False
    prod_client = prod_app.test_client()

    # Neither X-Dev-User-Id nor Bearer dev:<uid> is allowed in production
    r1 = prod_client.get(
        "/api/v1/datasets", headers={"X-Dev-User-Id": "attacker_user"}
    )
    assert r1.status_code == 503

    r2 = prod_client.get(
        "/api/v1/datasets", headers={"Authorization": "Bearer dev:attacker_user"}
    )
    assert r2.status_code == 503

    ready = prod_client.get("/api/v1/health/ready").get_json()
    assert ready["running_mode"] == "production"
    assert ready["capabilities"]["dev_auth_fallback_active"] is False
    reset_firebase_for_tests()


def test_user_data_isolation_across_endpoints(client, user_a_headers, user_b_headers):
    up = upload_sample_file(client, user_a_headers, "retail_sales.csv")
    assert up.status_code == 201
    ds_id = up.get_json()["dataset"]["dataset_id"]

    # Bob cannot list Alice's dataset
    bob_list = client.get("/api/v1/datasets", headers=user_b_headers)
    assert bob_list.status_code == 200
    assert bob_list.get_json()["items"] == []

    # Bob receives 403 Forbidden on Alice's dataset endpoints
    for method, url in [
        ("get", f"/api/v1/datasets/{ds_id}"),
        ("get", f"/api/v1/datasets/{ds_id}/preview"),
        ("get", f"/api/v1/datasets/{ds_id}/analytics/summary"),
        ("get", f"/api/v1/datasets/{ds_id}/export/csv"),
        ("delete", f"/api/v1/datasets/{ds_id}"),
    ]:
        resp = getattr(client, method)(url, headers=user_b_headers)
        assert resp.status_code == 403, f"Expected 403 for {method} {url}, got {resp.status_code}"

    # Alice can delete her own dataset
    del_res = client.delete(f"/api/v1/datasets/{ds_id}", headers=user_a_headers)
    assert del_res.status_code == 200
    assert client.get(f"/api/v1/datasets/{ds_id}", headers=user_a_headers).status_code == 404
