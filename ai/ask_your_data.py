"""'Ask Your Data' conversational AI assistant strictly grounded in verified Python calculations."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

import pandas as pd

from ai.gemini_client import GeminiClient, GeminiServiceError
from ai.query_planner import build_deterministic_plan, execute_query_plan
from utils.json_encoder import sanitize_for_json

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are DataVista AI, a senior data analyst assistant.
Your job is to answer the user's question about their uploaded dataset using ONLY the verified numerical calculations provided in VERIFIED_EVIDENCE.
Strict rules:
1. Never invent, estimate, or round away important precision from the supplied calculations. Every number you cite must come directly from VERIFIED_EVIDENCE.
2. If VERIFIED_EVIDENCE indicates `answerable: false`, clearly and honestly explain why the uploaded dataset cannot answer that question and mention what columns ARE available.
3. Distinguish correlation from causation — never claim one variable caused another without controlled evidence.
4. Keep explanations clear, concise, and accessible to non-technical business users, and suggest 1-2 relevant follow-up questions they could investigate next."""


def _build_deterministic_fallback_answer(
    question: str, evidence: Dict[str, Any]
) -> str:
    """Format a clear, factual analytical answer directly from verified Python figures when AI is unavailable."""
    if not evidence.get("answerable", True):
        cols = ", ".join(evidence.get("available_columns", [])[:12])
        return (
            f"I cannot answer that question from the uploaded dataset: {evidence.get('reason', 'Relevant columns were not found.')} "
            f"Available columns include: {cols}."
        )

    intent = evidence.get("intent", "overview")
    lines: List[str] = []

    if intent == "extremes" and evidence.get("extremes"):
        for item in evidence["extremes"]:
            lines.append(
                f"For **{item['column']}**, the highest value is **{item['max_value']:,.2f}**, "
                f"the lowest value is **{item['min_value']:,.2f}**, with a mean of **{item['mean']:,.2f}** "
                f"and median of **{item['median']:,.2f}**."
            )

    elif intent in {"top_categories", "compare_categories"} and evidence.get("group_breakdown"):
        gb = evidence["group_breakdown"]
        rows = gb.get("rows", [])
        metric = gb.get("primary_metric") or "record_count"
        if rows:
            top = rows[0]
            bottom = rows[-1]
            top_val = top.get(metric, top.get("record_count"))
            bot_val = bottom.get(metric, bottom.get("record_count"))
            lines.append(
                f"Grouped by **{gb['group_by']}** ({gb.get('aggregation', 'sum')} of **{metric}**): "
                f"the leading category is **{top['category']}** ({top_val:,.2f}), "
                f"while the lowest ranked shown is **{bottom['category']}** ({bot_val:,.2f}) across {gb.get('total_groups', len(rows))} groups."
            )

    elif intent == "trend" and evidence.get("time_series", {}).get("available"):
        ts = evidence["time_series"]
        for s in ts.get("series", [])[:2]:
            lines.append(
                f"**{s['metric']}** shows a **{s['trend_direction']}** trend from {ts['start_date']} to {ts['end_date']} "
                f"(overall change: {s['overall_change_pct']}%, peak of {s['peak_value']:,.2f} at {s['peak_period']})."
            )

    elif intent == "correlations" and evidence.get("correlations"):
        top_c = evidence["correlations"][0]
        lines.append(
            f"The strongest linear correlation is between **{top_c['column_a']}** and **{top_c['column_b']}** "
            f"(Pearson r = {top_c['pearson_r']}, p-value = {top_c['p_value']}, {top_c['strength']} {top_c['direction']} association). "
            "Note that correlation indicates statistical association, not causation."
        )

    elif intent == "anomalies" and evidence.get("anomalies", {}).get("available"):
        anom = evidence["anomalies"]
        uni = anom.get("univariate", [])
        mv = anom.get("multivariate", {})
        if uni:
            top_u = uni[0]
            lines.append(
                f"Univariate outlier detection flagged **{top_u['outlier_count']}** outlier(s) ({top_u['outlier_pct']}%) in **{top_u['column']}**."
            )
        if mv.get("available"):
            lines.append(
                f"Multivariate IsolationForest detected **{mv['anomaly_count']}** anomalous record(s) ({mv['anomaly_rate_pct']}% of evaluated rows)."
            )
        if not lines:
            lines.append("No significant statistical outliers were detected across the numeric columns.")

    elif intent == "data_quality":
        q = evidence.get("quality", {})
        lines.append(
            f"Overall data quality score is **{q.get('overall_score', 0)}/100 ({q.get('grade', 'N/A')})** "
            f"with **{evidence.get('missing_cells', 0)}** missing cell(s) ({evidence.get('missing_pct', 0)}%) "
            f"and **{evidence.get('duplicate_rows', 0)}** duplicate row(s)."
        )

    else:
        lines.append(
            f"Dataset contains **{evidence.get('dataset_rows', 0):,}** rows and **{evidence.get('dataset_columns', 0)}** columns "
            f"(Quality score: **{evidence.get('quality', {}).get('overall_score', 0)}/100**)."
        )
        for ns in evidence.get("numeric_summary", [])[:3]:
            lines.append(
                f"- **{ns['column']}**: Total = {ns['sum']:,.2f}, Mean = {ns['mean']:,.2f}, Range = [{ns['min']:,.2f}, {ns['max']:,.2f}]"
            )

    return "\n".join(lines) if lines else "Analytical calculations completed. Review the supporting evidence payload."


def answer_dataset_question(
    question: str,
    df: pd.DataFrame,
    profile: Dict[str, Any],
    analysis: Dict[str, Any],
    conversation_history: List[Dict[str, Any]],
    gemini_client: GeminiClient,
) -> Dict[str, Any]:
    """Answer a natural-language question using verified Python computations + Gemini narrative."""
    plan = build_deterministic_plan(question, profile)
    evidence = execute_query_plan(df, profile, analysis, plan)

    ai_status: Dict[str, Any] = {
        "gemini_configured": gemini_client.is_configured,
        "model": gemini_client.model_name if gemini_client.is_configured else None,
        "mode": "deterministic_only",
        "error": None,
    }

    answer_text: Optional[str] = None
    if gemini_client.is_configured:
        recent_history = [
            {"role": m["role"], "content": m["content"]}
            for m in conversation_history[-6:]
        ]
        prompt_payload = {
            "user_question": question,
            "recent_conversation": recent_history,
            "VERIFIED_EVIDENCE": evidence,
        }
        prompt = (
            "Answer the user's question based strictly on VERIFIED_EVIDENCE below.\n\n"
            + json.dumps(prompt_payload, indent=2)
        )
        try:
            answer_text = gemini_client.generate_text(
                prompt,
                system_instruction=_SYSTEM_PROMPT,
            )
            ai_status["mode"] = "gemini_grounded"
        except GeminiServiceError as exc:
            logger.warning("Gemini fallback triggered in Ask Your Data: %s", exc.code)
            ai_status["mode"] = "deterministic_fallback"
            ai_status["error"] = {"code": exc.code, "message": exc.message}

    if not answer_text:
        answer_text = _build_deterministic_fallback_answer(question, evidence)

    return sanitize_for_json(
        {
            "question": question,
            "answer": answer_text,
            "answerable": evidence.get("answerable", True),
            "query_intent": plan.get("intent"),
            "verified_evidence": evidence,
            "ai_status": ai_status,
        }
    )
