"""Dashboard generation, filtering, custom chart data, saved dashboard CRUD, and sharing routes."""

from __future__ import annotations

from flask import Blueprint, current_app, g, jsonify, request

from authentication.decorators import get_current_user_id, optional_auth, require_auth
from utils.errors import BadRequestError

dashboard_bp = Blueprint("dashboards", __name__, url_prefix="/api/v1")


def _dashboard_service():
    return current_app.extensions["dashboard_service"]


@dashboard_bp.post("/datasets/<dataset_id>/dashboard/generate")
@require_auth
def generate_dashboard(dataset_id: str):
    user_id = get_current_user_id()
    body = request.get_json(silent=True) or {}
    goal = body.get("goal") or None
    title = body.get("title") or None
    save = bool(body.get("save", True))

    dashboard = _dashboard_service().generate_dashboard(
        user_id,
        dataset_id,
        goal=goal,
        title=title,
        save=save,
    )
    return jsonify({"success": True, "dashboard": dashboard}), 201 if save else 200


@dashboard_bp.post("/datasets/<dataset_id>/dashboard/filter")
@require_auth
def filter_dashboard(dataset_id: str):
    user_id = get_current_user_id()
    body = request.get_json(silent=True) or {}
    filters = body.get("filters") if "filters" in body else body
    if not isinstance(filters, dict):
        raise BadRequestError("'filters' must be a JSON object.")
    goal = body.get("goal") or None
    filtered_dashboard = _dashboard_service().filter_dashboard(
        user_id, dataset_id, filters, goal=goal
    )
    return jsonify({"success": True, "dashboard": filtered_dashboard}), 200


@dashboard_bp.post("/datasets/<dataset_id>/charts/data")
@require_auth
def custom_chart_data(dataset_id: str):
    user_id = get_current_user_id()
    body = request.get_json(silent=True) or {}
    if not body.get("chart_type"):
        raise BadRequestError("'chart_type' is required.")
    filters = body.get("filters") or None
    result = _dashboard_service().get_custom_chart(
        user_id, dataset_id, body, filter_spec=filters
    )
    return jsonify({"success": True, **result}), 200


@dashboard_bp.get("/dashboards")
@require_auth
def list_dashboards():
    user_id = get_current_user_id()
    page = request.args.get("page", default=1, type=int)
    page_size = request.args.get("page_size", default=20, type=int)
    result = _dashboard_service().list_dashboards(user_id, page=page, page_size=page_size)
    return jsonify({"success": True, **result}), 200


@dashboard_bp.get("/dashboards/<dashboard_id>")
@optional_auth
def get_dashboard(dashboard_id: str):
    user = getattr(g, "current_user", None)
    user_id = user["uid"] if user else None
    share_token = request.args.get("share_token") or None
    dash = _dashboard_service().get_dashboard(
        dashboard_id, user_id=user_id, share_token=share_token
    )
    return jsonify({"success": True, "dashboard": dash}), 200


@dashboard_bp.get("/dashboards/shared/<share_token>")
def get_shared_dashboard(share_token: str):
    dash = _dashboard_service().get_shared_dashboard(share_token)
    return jsonify({"success": True, "dashboard": dash}), 200


@dashboard_bp.patch("/dashboards/<dashboard_id>")
@require_auth
def update_dashboard(dashboard_id: str):
    user_id = get_current_user_id()
    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict) or not body:
        raise BadRequestError("Update payload cannot be empty.")
    dash = _dashboard_service().update_dashboard(user_id, dashboard_id, body)
    return jsonify({"success": True, "dashboard": dash}), 200


@dashboard_bp.delete("/dashboards/<dashboard_id>")
@require_auth
def delete_dashboard(dashboard_id: str):
    user_id = get_current_user_id()
    _dashboard_service().delete_dashboard(user_id, dashboard_id)
    return jsonify({"success": True, "deleted": True, "dashboard_id": dashboard_id}), 200
