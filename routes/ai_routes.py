"""AI routes: Ask Your Data conversational Q&A and Automatic AI Insights."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request

from authentication.decorators import get_current_user_id, require_auth
from utils.errors import BadRequestError

ai_bp = Blueprint("ai", __name__, url_prefix="/api/v1/datasets/<dataset_id>")


def _analytics_service():
    return current_app.extensions["analytics_service"]


@ai_bp.post("/ask")
@require_auth
def ask_your_data(dataset_id: str):
    user_id = get_current_user_id()
    body = request.get_json(silent=True) or {}
    question = body.get("question")
    if not isinstance(question, str) or not question.strip():
        raise BadRequestError("Request JSON must contain a non-empty 'question' string.")
    result = _analytics_service().ask_question(user_id, dataset_id, question)
    return jsonify({"success": True, **result}), 200


@ai_bp.get("/ask/history")
@require_auth
def get_ask_history(dataset_id: str):
    user_id = get_current_user_id()
    result = _analytics_service().get_conversation_history(user_id, dataset_id)
    return jsonify({"success": True, **result}), 200


@ai_bp.delete("/ask/history")
@require_auth
def clear_ask_history(dataset_id: str):
    user_id = get_current_user_id()
    _analytics_service().clear_conversation_history(user_id, dataset_id)
    return jsonify({"success": True, "cleared": True, "dataset_id": dataset_id}), 200


@ai_bp.get("/insights")
@require_auth
def get_automatic_insights(dataset_id: str):
    user_id = get_current_user_id()
    goal = request.args.get("goal") or None
    result = _analytics_service().get_insights(user_id, dataset_id, goal=goal)
    return jsonify({"success": True, **result}), 200
