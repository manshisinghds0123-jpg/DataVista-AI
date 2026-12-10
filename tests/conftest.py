"""Pytest configuration and shared fixtures for DataVista AI Backend tests."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict

import pytest

from app import create_app
from database.firebase_client import reset_firebase_for_tests

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


@pytest.fixture()
def app(tmp_path: Path):
    reset_firebase_for_tests()
    application = create_app(
        env_name="testing",
        config_overrides={
            "LOCAL_STORAGE_DIR": tmp_path / "local_storage",
            "GEMINI_API_KEY": "",
            "MAX_UPLOAD_SIZE_MB": 2,
            "ALLOW_DEV_AUTH": True,
        },
    )
    yield application
    reset_firebase_for_tests()


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture()
def user_a_headers() -> Dict[str, str]:
    return {"X-Dev-User-Id": "user_alice", "X-Dev-User-Email": "alice@example.com"}


@pytest.fixture()
def user_b_headers() -> Dict[str, str]:
    return {"X-Dev-User-Id": "user_bob", "X-Dev-User-Email": "bob@example.com"}


def upload_sample_file(
    client,
    headers: Dict[str, str],
    filename: str,
    content_type: str = "text/csv",
    extra_data: Dict[str, str] | None = None,
):
    path = SAMPLE_DIR / filename
    raw = path.read_bytes()
    data = {"file": (io.BytesIO(raw), filename, content_type)}
    if extra_data:
        data.update(extra_data)
    return client.post(
        "/api/v1/datasets/upload",
        data=data,
        headers=headers,
        content_type="multipart/form-data",
    )
