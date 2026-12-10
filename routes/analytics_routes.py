"""Analytics summary, KPI, correlation, anomaly, forecast, segmentation, and feature-importance routes."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request

from authentication.decorators import get_current_user_id, require_auth
from utils.errors import BadRequestError

analytics_bp = Blueprint(
    "analytics", __name__, url_prefix="/api/v1/datasets/<dataset_id>/analytics"
)


def _analytics_service():
    return current_app.extensions["analytics_service"]


@analytics_bp.get("/summary")
@require_auth
def get_summary(dataset_id: str):
    user_id = get_current_user_id()
    goal = request.args.get("goal") or None
    version = request.args.get("version", default="cleaned")
    data = _analytics_service().get_full_analysis(
        user_id, dataset_id, goal=goal, version=version
    )
    return jsonify({"success": True, "dataset_id": dataset_id, "analytics": data}), 200


@analytics_bp.get("/kpis")
@require_auth
def get_kpis(dataset_id: str):
    user_id = get_current_user_id()
    goal = request.args.get("goal") or None
    result = _analytics_service().get_kpis(user_id, dataset_id, goal=goal)
    return jsonify({"success": True, **result}), 200


@analytics_bp.get("/correlations")
@require_auth
def get_correlations(dataset_id: str):
    user_id = get_current_user_id()
    result = _analytics_service().get_correlations(user_id, dataset_id)
    return jsonify({"success": True, **result}), 200


@analytics_bp.get("/anomalies")
@require_auth
def get_anomalies(dataset_id: str):
    user_id = get_current_user_id()
    result = _analytics_service().get_anomalies(user_id, dataset_id)
    return jsonify({"success": True, **result}), 200


@analytics_bp.get("/forecast")
@require_auth
def get_forecast(dataset_id: str):
    user_id = get_current_user_id()
    date_col = request.args.get("date_column") or None
    metric_col = request.args.get("metric_column") or None
    periods = request.args.get("periods", default=6, type=int)
    freq = request.args.get("freq") or None
    result = _analytics_service().get_forecast(
        user_id,
        dataset_id,
        date_col=date_col,
        metric_col=metric_col,
        periods=periods,
        freq=freq,
    )
    return jsonify({"success": True, **result}), 200


@analytics_bp.get("/segmentation")
@require_auth
def get_segmentation(dataset_id: str):
    user_id = get_current_user_id()
    n_clusters = request.args.get("n_clusters", default=None, type=int)
    result = _analytics_service().get_segmentation(
        user_id, dataset_id, n_clusters=n_clusters
    )
    return jsonify({"success": True, **result}), 200


@analytics_bp.get("/feature-importance")
@require_auth
def get_feature_importance(dataset_id: str):
    user_id = get_current_user_id()
    target_col = (request.args.get("target_column") or "").strip()
    if not target_col:
        raise BadRequestError("Query parameter 'target_column' is required.")
    result = _analytics_service().get_feature_importance(
        user_id, dataset_id, target_col=target_col
    )
    return jsonify({"success": True, **result}), 200
