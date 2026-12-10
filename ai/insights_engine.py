"""Automatic AI insights engine grounded strictly in verified statistical findings."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

from ai.gemini_client import GeminiClient, GeminiServiceError
from utils.json_encoder import sanitize_for_json

logger = logging.getLogger(__name__)

_INSIGHTS_SYSTEM_PROMPT = """You are DataVista AI's Lead Analytics Strategist.
You are given VERIFIED_STATISTICAL_FINDINGS computed in Python from a user's dataset.
Return a JSON object with this exact schema:
{
  "executive_summary": "2-3 sentence plain-language summary citing exact figures from the findings.",
  "key_insights": [
    {
      "category": "trend|performance|correlation|anomaly|quality|opportunity",
      "title": "Short headline",
      "explanation": "Clear factual explanation citing exact verified metrics.",
      "supporting_metric": "The exact calculated figure(s)",
      "recommended_next_step": "Practical non-speculative next investigation step"
    }
  ],
  "limitations_and_caveats": ["Brief note on data limitations, sample size, or correlation vs causation."]
}
Rules:
- Never invent numbers not present in VERIFIED_STATISTICAL_FINDINGS.
- Explicitly distinguish correlation from causation.
- Do not make unsupported forecasts or fabricated recommendations."""


def _extract_verified_findings(
    profile: Dict[str, Any], analysis: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Build traceable statistical findings directly from Python analytics outputs."""
    findings: List[Dict[str, Any]] = []
    summary = profile.get("summary", {})
    quality = profile.get("quality", {})

    # 1. Data quality findings
    if quality.get("overall_score", 100) < 90 or summary.get("duplicate_rows", 0) > 0 or summary.get("missing_cells", 0) > 0:
        findings.append(
            {
                "category": "quality",
                "title": f"Data Quality Score: {quality.get('overall_score', 0)}/100 ({quality.get('grade', 'N/A')})",
                "explanation": (
                    f"Dataset has {summary.get('missing_cells', 0)} missing cells ({summary.get('missing_pct', 0)}%) "
                    f"and {summary.get('duplicate_rows', 0)} duplicate rows ({summary.get('duplicate_rows_pct', 0)}%)."
                ),
                "supporting_metric": f"Quality {quality.get('overall_score', 0)}/100, Missing {summary.get('missing_pct', 0)}%",
                "recommended_next_step": "Review suggested non-destructive cleaning steps before finalizing executive reports.",
            }
        )

    # 2. Time-series trends
    ts = analysis.get("time_series", {})
    if ts.get("available"):
        for s in ts.get("series", [])[:2]:
            findings.append(
                {
                    "category": "trend",
                    "title": f"{s['metric']} exhibits a {s['trend_direction']} trajectory",
                    "explanation": (
                        f"Between {ts['start_date']} and {ts['end_date']}, {s['metric']} changed by "
                        f"{s['overall_change_pct']}% overall (R²={s['trend_r_squared']}), peaking at "
                        f"{s['peak_value']:,.2f} on {s['peak_period']} and reaching a low of {s['trough_value']:,.2f} on {s['trough_period']}."
                    ),
                    "supporting_metric": f"Change: {s['overall_change_pct']}%, Peak: {s['peak_value']:,.2f}",
                    "recommended_next_step": f"Inspect records around {s['peak_period']} and {s['trough_period']} to understand operational drivers.",
                }
            )

    # 3. Category performance leaders & statistical comparisons
    for comp in analysis.get("comparative_analysis", [])[:2]:
        top_g = comp.get("top_group")
        bot_g = comp.get("bottom_group")
        if top_g and bot_g and top_g["category"] != bot_g["category"]:
            sig_note = (
                f"statistically significant difference across groups (ANOVA p={comp['p_value']})"
                if comp.get("statistically_different")
                else "variation observed across groups"
            )
            findings.append(
                {
                    "category": "performance",
                    "title": f"{comp['dimension']} drives major spread in {comp['metric']}",
                    "explanation": (
                        f"'{top_g['category']}' leads with total {comp['metric']} of {top_g['sum']:,.2f} "
                        f"(mean {top_g['mean']:,.2f}), compared to '{bot_g['category']}' at {bot_g['sum']:,.2f} ({sig_note})."
                    ),
                    "supporting_metric": f"Top: {top_g['sum']:,.2f} vs Bottom: {bot_g['sum']:,.2f}",
                    "recommended_next_step": f"Investigate factors differentiating '{top_g['category']}' from '{bot_g['category']}'.",
                }
            )

    # 4. Correlations (correlation != causation)
    for pair in analysis.get("correlations", {}).get("significant_pairs", [])[:2]:
        if abs(pair["pearson_r"]) >= 0.45:
            findings.append(
                {
                    "category": "correlation",
                    "title": f"{pair['strength'].title()} {pair['direction']} correlation: {pair['column_a']} & {pair['column_b']}",
                    "explanation": (
                        f"{pair['column_a']} and {pair['column_b']} move together with Pearson r={pair['pearson_r']} "
                        f"(p={pair['p_value']}, n={pair['sample_size']}). Note: correlation reflects association, not causal proof."
                    ),
                    "supporting_metric": f"r = {pair['pearson_r']} (p = {pair['p_value']})",
                    "recommended_next_step": "Validate whether an underlying confounding variable explains both metrics.",
                }
            )

    # 5. Anomaly & outlier alerts
    anom = analysis.get("anomalies", {})
    if anom.get("available"):
        uni = anom.get("univariate", [])
        if uni:
            top_u = uni[0]
            findings.append(
                {
                    "category": "anomaly",
                    "title": f"{top_u['outlier_count']} statistical outlier(s) detected in {top_u['column']}",
                    "explanation": (
                        f"{top_u['outlier_pct']}% of values in {top_u['column']} fall outside IQR bounds "
                        f"[{top_u['iqr_bounds']['lower']}, {top_u['iqr_bounds']['upper']}]."
                    ),
                    "supporting_metric": f"{top_u['outlier_count']} outliers ({top_u['outlier_pct']}%)",
                    "recommended_next_step": f"Verify whether extreme values in {top_u['column']} represent valid high-value events or entry errors.",
                }
            )
        mv = anom.get("multivariate", {})
        if mv.get("available") and mv.get("anomaly_count", 0) > 0:
            findings.append(
                {
                    "category": "anomaly",
                    "title": f"Multivariate anomaly scan flagged {mv['anomaly_count']} unusual record(s)",
                    "explanation": (
                        f"IsolationForest evaluated {mv['evaluated_rows']} rows across {len(mv['features_used'])} numeric features "
                        f"and identified {mv['anomaly_rate_pct']}% with unusual feature combinations."
                    ),
                    "supporting_metric": f"{mv['anomaly_count']} anomalous records ({mv['anomaly_rate_pct']}%)",
                    "recommended_next_step": "Inspect the top flagged row indices to audit unusual multi-metric combinations.",
                }
            )

    return sanitize_for_json(findings)


def generate_automatic_insights(
    profile: Dict[str, Any],
    analysis: Dict[str, Any],
    gemini_client: GeminiClient,
) -> Dict[str, Any]:
    """Produce grounded automatic insights combining Python statistical findings with optional Gemini synthesis."""
    findings = _extract_verified_findings(profile, analysis)
    summary = profile.get("summary", {})
    quality = profile.get("quality", {})

    executive_summary = (
        f"Analyzed {summary.get('row_count', 0):,} records across {summary.get('column_count', 0)} columns "
        f"(Data Quality Score: {quality.get('overall_score', 0)}/100). "
        f"Identified {len(findings)} traceable statistical finding(s) across trends, segment performance, correlations, and anomalies."
    )
    caveats = [
        "All numerical figures are calculated directly from the uploaded dataset.",
        "Observed correlations indicate statistical association and do not establish causation.",
    ]

    ai_status: Dict[str, Any] = {
        "gemini_configured": gemini_client.is_configured,
        "ai_enhanced": False,
        "model": gemini_client.model_name if gemini_client.is_configured else None,
        "error": None,
    }

    if gemini_client.is_configured and findings:
        payload = {
            "dataset_overview": {
                "rows": summary.get("row_count", 0),
                "columns": summary.get("column_count", 0),
                "quality_score": quality.get("overall_score", 0),
            },
            "VERIFIED_STATISTICAL_FINDINGS": findings,
        }
        try:
            ai_json = gemini_client.generate_json(
                "Synthesize clear, executive-friendly insights strictly from VERIFIED_STATISTICAL_FINDINGS:\n\n"
                + json.dumps(payload, indent=2),
                system_instruction=_INSIGHTS_SYSTEM_PROMPT,
            )
            if isinstance(ai_json.get("executive_summary"), str) and ai_json["executive_summary"].strip():
                executive_summary = ai_json["executive_summary"].strip()
            if isinstance(ai_json.get("key_insights"), list) and ai_json["key_insights"]:
                findings = ai_json["key_insights"]
            if isinstance(ai_json.get("limitations_and_caveats"), list) and ai_json["limitations_and_caveats"]:
                caveats = [str(c) for c in ai_json["limitations_and_caveats"]]
            ai_status["ai_enhanced"] = True
        except GeminiServiceError as exc:
            logger.warning("Gemini fallback triggered in AI Insights: %s", exc.code)
            ai_status["error"] = {"code": exc.code, "message": exc.message}

    return sanitize_for_json(
        {
            "executive_summary": executive_summary,
            "insights": findings,
            "limitations_and_caveats": caveats,
            "ai_status": ai_status,
        }
    )
