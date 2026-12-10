"""Dataset upload, listing, sheet management, preview, profiling, cleaning, and deletion routes."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request

from authentication.decorators import get_current_user_id, require_auth
from utils.errors import BadRequestError

dataset_bp = Blueprint("datasets", __name__, url_prefix="/api/v1/datasets")


def _dataset_service():
    return current_app.extensions["dataset_service"]


@dataset_bp.post("/upload")
@require_auth
def upload_dataset():
    user_id = get_current_user_id()
    file_storage = request.files.get("file")
    if file_storage is None:
        raise BadRequestError("Multipart form field 'file' is required.")
    sheet_name = request.form.get("sheet_name") or None
    title = request.form.get("title") or None

    record = _dataset_service().upload_dataset(
        user_id,
        file_storage,
        sheet_name=sheet_name,
        title=title,
    )
    return jsonify({"success": True, "dataset": record}), 201


@dataset_bp.get("")
@require_auth
def list_datasets():
    user_id = get_current_user_id()
    page = request.args.get("page", default=1, type=int)
    page_size = request.args.get("page_size", default=20, type=int)
    result = _dataset_service().list_datasets(user_id, page=page, page_size=page_size)
    return jsonify({"success": True, **result}), 200


@dataset_bp.get("/<dataset_id>")
@require_auth
def get_dataset(dataset_id: str):
    user_id = get_current_user_id()
    record = _dataset_service().get_dataset_details(user_id, dataset_id)
    return jsonify({"success": True, "dataset": record}), 200


@dataset_bp.get("/<dataset_id>/sheets")
@require_auth
def list_excel_sheets(dataset_id: str):
    user_id = get_current_user_id()
    sheets_info = _dataset_service().list_sheets(user_id, dataset_id)
    return jsonify({"success": True, **sheets_info}), 200


@dataset_bp.post("/<dataset_id>/sheets/select")
@require_auth
def select_excel_sheet(dataset_id: str):
    user_id = get_current_user_id()
    body = request.get_json(silent=True) or {}
    sheet_name = (body.get("sheet_name") or "").strip()
    if not sheet_name:
        raise BadRequestError("'sheet_name' is required.")
    record = _dataset_service().select_sheet(user_id, dataset_id, sheet_name)
    return jsonify({"success": True, "dataset": record}), 200


@dataset_bp.get("/<dataset_id>/preview")
@require_auth
def preview_dataset(dataset_id: str):
    user_id = get_current_user_id()
    version = request.args.get("version", default="cleaned")
    page = request.args.get("page", default=1, type=int)
    page_size = request.args.get("page_size", default=50, type=int)
    preview = _dataset_service().preview_dataset(
        user_id, dataset_id, version=version, page=page, page_size=page_size
    )
    return jsonify({"success": True, **preview}), 200


@dataset_bp.get("/<dataset_id>/profile")
@require_auth
def get_dataset_profile(dataset_id: str):
    user_id = get_current_user_id()
    version = request.args.get("version", default="cleaned")
    profile_data = _dataset_service().get_profile(user_id, dataset_id, version=version)
    return jsonify({"success": True, **profile_data}), 200


@dataset_bp.get("/<dataset_id>/quality")
@require_auth
def get_dataset_quality_report(dataset_id: str):
    user_id = get_current_user_id()
    version = request.args.get("version", default="cleaned")
    report = _dataset_service().get_quality_report(user_id, dataset_id, version=version)
    return jsonify({"success": True, **report}), 200


@dataset_bp.post("/<dataset_id>/clean/preview")
@require_auth
def preview_clean_dataset(dataset_id: str):
    user_id = get_current_user_id()
    body = request.get_json(silent=True) or {}
    operations = body.get("operations")
    if not isinstance(operations, list) or not operations:
        raise BadRequestError("Request JSON must include a non-empty 'operations' list.")
    result = _dataset_service().preview_cleaning(user_id, dataset_id, operations)
    return jsonify({"success": True, **result}), 200


@dataset_bp.post("/<dataset_id>/clean")
@require_auth
def clean_dataset(dataset_id: str):
    user_id = get_current_user_id()
    body = request.get_json(silent=True) or {}
    operations = body.get("operations")
    if not isinstance(operations, list) or not operations:
        raise BadRequestError("Request JSON must include a non-empty 'operations' list.")
    result = _dataset_service().apply_cleaning(user_id, dataset_id, operations)
    return jsonify({"success": True, **result}), 200


@dataset_bp.post("/<dataset_id>/reset")
@require_auth
def reset_dataset(dataset_id: str):
    user_id = get_current_user_id()
    result = _dataset_service().reset_to_raw(user_id, dataset_id)
    return jsonify({"success": True, **result}), 200


@dataset_bp.delete("/<dataset_id>")
@require_auth
def delete_dataset(dataset_id: str):
    user_id = get_current_user_id()
    _dataset_service().delete_dataset(user_id, dataset_id)
    return jsonify({"success": True, "deleted": True, "dataset_id": dataset_id}), 200
