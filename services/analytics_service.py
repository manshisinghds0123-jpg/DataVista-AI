"""High-level analytics, advanced ML, AI insights, and Ask Your Data service."""

from __future__ import annotations

from typing import Any, Dict, Optional

from ai.ask_your_data import answer_dataset_question
from ai.gemini_client import GeminiClient
from ai.insights_engine import generate_automatic_insights
from analytics.advanced import compute_feature_importance, run_forecast, run_segmentation
from analytics.anomaly import detect_anomalies
from analytics.descriptive import compute_correlations
from analytics.engine import run_full_analysis
from dashboard.kpi_builder import build_kpis
from database.repository import DataRepository
from services.dataset_service import DatasetService
from utils.cache import AnalyticsCache
from utils.errors import BadRequestError
from utils.json_encoder import sanitize_for_json


class AnalyticsService:
    def __init__(
        self,
        dataset_service: DatasetService,
        repository: DataRepository,
        cache: AnalyticsCache,
        gemini_client: GeminiClient,
    ) -> None:
        self._ds = dataset_service
        self._repo = repository
        self._cache = cache
        self._gemini = gemini_client

    def get_full_analysis(
        self,
        user_id: str,
        dataset_id: str,
        *,
        goal: Optional[str] = None,
        version: str = "cleaned",
    ) -> Dict[str, Any]:
        record, df = self._ds.load_owned_dataframe(user_id, dataset_id, version=version)
        vtag = record.get("version_tag", 1)
        cache_key = f"{user_id}:{dataset_id}:v{vtag}:{version}:analysis:{goal or ''}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        profile = (
            record.get("profile")
            if version == "cleaned" and record.get("profile")
            else self._ds.get_profile(user_id, dataset_id, version=version)["profile"]
        )
        result = run_full_analysis(df, profile, goal=goal)
        self._cache.set(cache_key, result)
        return result

    def get_kpis(
        self, user_id: str, dataset_id: str, *, goal: Optional[str] = None
    ) -> Dict[str, Any]:
        record, df = self._ds.load_owned_dataframe(user_id, dataset_id, version="cleaned")
        profile = record["profile"]
        analysis = self.get_full_analysis(user_id, dataset_id, goal=goal)
        kpis = build_kpis(df, profile, analysis)
        return sanitize_for_json({"dataset_id": dataset_id, "kpis": kpis})

    def get_correlations(self, user_id: str, dataset_id: str) -> Dict[str, Any]:
        record, df = self._ds.load_owned_dataframe(user_id, dataset_id, version="cleaned")
        num_cols = record["profile"]["summary"].get("numeric_columns", [])
        return sanitize_for_json(
            {"dataset_id": dataset_id, **compute_correlations(df, num_cols)}
        )

    def get_anomalies(self, user_id: str, dataset_id: str) -> Dict[str, Any]:
        record, df = self._ds.load_owned_dataframe(user_id, dataset_id, version="cleaned")
        num_cols = record["profile"]["summary"].get("numeric_columns", [])
        return sanitize_for_json(
            {"dataset_id": dataset_id, **detect_anomalies(df, num_cols)}
        )

    def get_forecast(
        self,
        user_id: str,
        dataset_id: str,
        *,
        date_col: Optional[str] = None,
        metric_col: Optional[str] = None,
        periods: int = 6,
        freq: Optional[str] = None,
    ) -> Dict[str, Any]:
        record, df = self._ds.load_owned_dataframe(user_id, dataset_id, version="cleaned")
        summary = record["profile"]["summary"]
        return sanitize_for_json(
            {
                "dataset_id": dataset_id,
                **run_forecast(
                    df,
                    summary.get("datetime_columns", []),
                    summary.get("numeric_columns", []),
                    date_col=date_col,
                    metric_col=metric_col,
                    periods=periods,
                    freq=freq,
                ),
            }
        )

    def get_segmentation(
        self,
        user_id: str,
        dataset_id: str,
        *,
        n_clusters: Optional[int] = None,
    ) -> Dict[str, Any]:
        record, df = self._ds.load_owned_dataframe(user_id, dataset_id, version="cleaned")
        num_cols = record["profile"]["summary"].get("numeric_columns", [])
        return sanitize_for_json(
            {"dataset_id": dataset_id, **run_segmentation(df, num_cols, n_clusters=n_clusters)}
        )

    def get_feature_importance(
        self,
        user_id: str,
        dataset_id: str,
        *,
        target_col: str,
    ) -> Dict[str, Any]:
        if not target_col:
            raise BadRequestError("'target_column' is required.")
        record, df = self._ds.load_owned_dataframe(user_id, dataset_id, version="cleaned")
        summary = record["profile"]["summary"]
        return sanitize_for_json(
            {
                "dataset_id": dataset_id,
                **compute_feature_importance(
                    df,
                    target_col,
                    summary.get("numeric_columns", []),
                    summary.get("categorical_columns", []),
                ),
            }
        )

    def get_insights(
        self,
        user_id: str,
        dataset_id: str,
        *,
        goal: Optional[str] = None,
    ) -> Dict[str, Any]:
        record, _ = self._ds.load_owned_dataframe(user_id, dataset_id, version="cleaned")
        vtag = record.get("version_tag", 1)
        cache_key = f"{user_id}:{dataset_id}:v{vtag}:insights:{goal or ''}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        analysis = self.get_full_analysis(user_id, dataset_id, goal=goal)
        insights = generate_automatic_insights(record["profile"], analysis, self._gemini)
        result = sanitize_for_json({"dataset_id": dataset_id, **insights})
        self._cache.set(cache_key, result)
        return result

    def ask_question(
        self,
        user_id: str,
        dataset_id: str,
        question: str,
    ) -> Dict[str, Any]:
        cleaned_q = (question or "").strip()
        if not cleaned_q:
            raise BadRequestError("Question cannot be empty.")
        if len(cleaned_q) > 2000:
            raise BadRequestError("Question exceeds maximum length of 2000 characters.")

        record, df = self._ds.load_owned_dataframe(user_id, dataset_id, version="cleaned")
        analysis = self.get_full_analysis(user_id, dataset_id)
        history = self._repo.get_conversation(user_id, dataset_id)

        response = answer_dataset_question(
            cleaned_q,
            df,
            record["profile"],
            analysis,
            history,
            self._gemini,
        )
        updated_history = self._repo.append_conversation_turn(
            user_id,
            dataset_id,
            cleaned_q,
            response["answer"],
            response["verified_evidence"],
        )
        return sanitize_for_json(
            {
                "dataset_id": dataset_id,
                **response,
                "conversation_length": len(updated_history),
            }
        )

    def get_conversation_history(self, user_id: str, dataset_id: str) -> Dict[str, Any]:
        self._ds.get_dataset_details(user_id, dataset_id)
        messages = self._repo.get_conversation(user_id, dataset_id)
        return sanitize_for_json({"dataset_id": dataset_id, "messages": messages})

    def clear_conversation_history(self, user_id: str, dataset_id: str) -> None:
        self._ds.get_dataset_details(user_id, dataset_id)
        self._repo.clear_conversation(user_id, dataset_id)
