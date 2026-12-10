"""Export and downloadable report generation routes (CSV, Excel, JSON, PDF)."""

from __future__ import annotations

import io

from flask import Blueprint, current_app, jsonify, request, send_file

from authentication.decorators import get_current_user_id, require_auth

export_bp = Blueprint("exports", __name__, url_prefix="/api/v1")


def _export_service():
    return current_app.extensions["export_service"]


@export_bp.route("/datasets/<dataset_id>/export/csv", methods=["GET", "POST"])
@require_auth
def export_csv(dataset_id: str):
    user_id = get_current_user_id()
    body = request.get_json(silent=True) or {} if request.method == "POST" else {}
    version = request.args.get("version") or body.get("version") or "cleaned"
    filter_spec = body.get("filters") if isinstance(body, dict) else None

    csv_bytes, filename = _export_service().export_csv(
        user_id, dataset_id, version=version, filter_spec=filter_spec
    )
    return send_file(
        io.BytesIO(csv_bytes),
        mimetype="text/csv",
        as_attachment=True,
        download_name=filename,
    )


@export_bp.route("/datasets/<dataset_id>/export/excel", methods=["GET", "POST"])
@require_auth
def export_excel(dataset_id: str):
    user_id = get_current_user_id()
    body = request.get_json(silent=True) or {} if request.method == "POST" else {}
    version = request.args.get("version") or body.get("version") or "cleaned"
    filter_spec = body.get("filters") if isinstance(body, dict) else None

    xlsx_bytes, filename = _export_service().export_excel(
        user_id, dataset_id, version=version, filter_spec=filter_spec
    )
    return send_file(
        io.BytesIO(xlsx_bytes),
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        as_attachment=True,
        download_name=filename,
    )


@export_bp.get("/datasets/<dataset_id>/export/json")
@require_auth
def export_json(dataset_id: str):
    user_id = get_current_user_id()
    dashboard_id = request.args.get("dashboard_id") or None
    json_bytes, filename = _export_service().export_dashboard_json(
        user_id, dataset_id, dashboard_id=dashboard_id
    )
    return send_file(
        io.BytesIO(json_bytes),
        mimetype="application/json",
        as_attachment=True,
        download_name=filename,
    )


@export_bp.get("/datasets/<dataset_id>/export/pdf")
@require_auth
def export_pdf(dataset_id: str):
    user_id = get_current_user_id()
    goal = request.args.get("goal") or None
    pdf_bytes, filename, _meta = _export_service().export_pdf_report(
        user_id, dataset_id, goal=goal
    )
    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=filename,
    )


@export_bp.get("/reports")
@require_auth
def list_reports():
    user_id = get_current_user_id()
    repo = current_app.extensions["repository"]
    reports = repo.list_user_reports(user_id)
    return jsonify({"success": True, "items": reports}), 200
