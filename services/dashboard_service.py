"""Dashboard generation, filtering, saved dashboard CRUD, customization, and sharing service."""

from __future__ import annotations

import datetime as dt
import secrets
from typing import Any, Dict, Optional

from authentication.decorators import verify_ownership
from dashboard.generator import (
    apply_filters_to_dataframe,
    build_custom_chart,
    generate_dashboard_config,
)
from data_processing.profiler import profile_dataframe
from database.repository import DataRepository
from services.analytics_service import AnalyticsService
from services.dataset_service import DatasetService
from utils.errors import BadRequestError, NotFoundError
from utils.json_encoder import sanitize_for_json


def _utcnow_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


class DashboardService:
    def __init__(
        self,
        dataset_service: DatasetService,
        analytics_service: AnalyticsService,
        repository: DataRepository,
        config: Dict[str, Any],
    ) -> None:
        self._ds = dataset_service
        self._analytics = analytics_service
        self._repo = repository
        self._config = config

    def generate_dashboard(
        self,
        user_id: str,
        dataset_id: str,
        *,
        goal: Optional[str] = None,
        title: Optional[str] = None,
        save: bool = True,
    ) -> Dict[str, Any]:
        record, df = self._ds.load_owned_dataframe(user_id, dataset_id, version="cleaned")
        profile = record["profile"]
        analysis = self._analytics.get_full_analysis(user_id, dataset_id, goal=goal)

        dashboard = generate_dashboard_config(
            df,
            profile=profile,
            analysis=analysis,
            dataset_id=dataset_id,
            owner_id=user_id,
            goal=goal,
            title=title or f"{record.get('title', 'Dataset')} Dashboard",
            max_sample_points=int(self._config.get("MAX_CHART_SAMPLE_POINTS", 5000)),
        )
        if save:
            self._repo.save_dashboard(dashboard)
        return dashboard

    def filter_dashboard(
        self,
        user_id: str,
        dataset_id: str,
        filter_spec: Dict[str, Any],
        *,
        goal: Optional[str] = None,
    ) -> Dict[str, Any]:
        record, df = self._ds.load_owned_dataframe(user_id, dataset_id, version="cleaned")
        total_rows = int(len(df))
        filtered_df = apply_filters_to_dataframe(df, filter_spec)

        if len(filtered_df) == 0:
            return sanitize_for_json(
                {
                    "dataset_id": dataset_id,
                    "row_count": 0,
                    "total_unfiltered_rows": total_rows,
                    "applied_filters": filter_spec,
                    "kpis": [
                        {
                            "kpi_id": "kpi_total_records",
                            "title": "Total Records",
                            "value": 0,
                            "formatted_value": "0",
                            "subtitle": f"Filtered from {total_rows:,} total records (no matching rows)",
                        }
                    ],
                    "charts": [],
                    "filters": generate_dashboard_config(
                        df,
                        profile=record["profile"],
                        dataset_id=dataset_id,
                        owner_id=user_id,
                    )["filters"],
                }
            )

        filtered_profile = profile_dataframe(filtered_df)
        dashboard = generate_dashboard_config(
            filtered_df,
            profile=filtered_profile,
            dataset_id=dataset_id,
            owner_id=user_id,
            goal=goal,
            title="Filtered Dashboard View",
            max_sample_points=int(self._config.get("MAX_CHART_SAMPLE_POINTS", 5000)),
            total_unfiltered_rows=total_rows,
        )
        # Keep full dataset filter options so user can always broaden filters back
        full_filters = generate_dashboard_config(
            df,
            profile=record["profile"],
            dataset_id=dataset_id,
            owner_id=user_id,
        )["filters"]
        dashboard["filters"] = full_filters
        dashboard["applied_filters"] = filter_spec
        dashboard["total_unfiltered_rows"] = total_rows
        return sanitize_for_json(dashboard)

    def get_custom_chart(
        self,
        user_id: str,
        dataset_id: str,
        chart_spec: Dict[str, Any],
        filter_spec: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        record, df = self._ds.load_owned_dataframe(user_id, dataset_id, version="cleaned")
        if filter_spec:
            df = apply_filters_to_dataframe(df, filter_spec)
            if len(df) == 0:
                raise BadRequestError("No rows match the active filters for this chart.")
        profile = record["profile"] if not filter_spec else profile_dataframe(df)
        chart = build_custom_chart(
            df,
            profile,
            chart_type=str(chart_spec.get("chart_type", "")),
            x_column=chart_spec.get("x_column"),
            y_column=chart_spec.get("y_column"),
            color_column=chart_spec.get("color_column"),
            agg_fn=str(chart_spec.get("aggregation", "sum")),
            max_points=int(self._config.get("MAX_CHART_SAMPLE_POINTS", 5000)),
        )
        return sanitize_for_json({"dataset_id": dataset_id, "chart": chart})

    def list_dashboards(
        self, user_id: str, page: int = 1, page_size: int = 20
    ) -> Dict[str, Any]:
        docs = self._repo.list_user_dashboards(user_id)
        page = max(1, page)
        page_size = max(1, min(100, page_size))
        total = len(docs)
        start = (page - 1) * page_size
        items = [
            {
                "dashboard_id": d["dashboard_id"],
                "dataset_id": d.get("dataset_id"),
                "title": d.get("title"),
                "goal": d.get("goal"),
                "is_public": bool(d.get("is_public", False)),
                "share_token": d.get("share_token"),
                "kpi_count": len(d.get("kpis", [])),
                "chart_count": len(d.get("charts", [])),
                "created_at": d.get("created_at"),
                "updated_at": d.get("updated_at"),
            }
            for d in docs[start : start + page_size]
        ]
        return sanitize_for_json(
            {
                "items": items,
                "pagination": {
                    "page": page,
                    "page_size": page_size,
                    "total_items": total,
                    "total_pages": max(1, (total + page_size - 1) // page_size),
                },
            }
        )

    def get_dashboard(
        self,
        dashboard_id: str,
        *,
        user_id: Optional[str] = None,
        share_token: Optional[str] = None,
    ) -> Dict[str, Any]:
        dash = self._repo.get_dashboard(dashboard_id)
        if not dash:
            raise NotFoundError(f"Dashboard '{dashboard_id}' was not found.")
        verify_ownership(dash, user_id, allow_public=True, share_token=share_token)
        return dash

    def get_shared_dashboard(self, share_token: str) -> Dict[str, Any]:
        if not share_token or len(share_token) < 8:
            raise BadRequestError("Invalid share token.")
        dash = self._repo.get_dashboard_by_share_token(share_token)
        if not dash:
            raise NotFoundError("Shared dashboard not found or sharing has been revoked.")
        return dash

    def update_dashboard(
        self, user_id: str, dashboard_id: str, updates: Dict[str, Any]
    ) -> Dict[str, Any]:
        dash = self._repo.get_dashboard(dashboard_id)
        if not dash:
            raise NotFoundError(f"Dashboard '{dashboard_id}' was not found.")
        verify_ownership(dash, user_id)

        if "title" in updates and updates["title"] is not None:
            dash["title"] = str(updates["title"]).strip()[:150]
        if "goal" in updates:
            dash["goal"] = updates["goal"]
        if "charts" in updates and isinstance(updates["charts"], list):
            dash["charts"] = updates["charts"]
        if "kpis" in updates and isinstance(updates["kpis"], list):
            dash["kpis"] = updates["kpis"]
        if "is_public" in updates:
            is_pub = bool(updates["is_public"])
            dash["is_public"] = is_pub
            if is_pub and not dash.get("share_token"):
                dash["share_token"] = secrets.token_urlsafe(16)
        if updates.get("regenerate_share_token"):
            dash["share_token"] = secrets.token_urlsafe(16)
        if updates.get("revoke_share"):
            dash["is_public"] = False
            dash["share_token"] = None

        dash["updated_at"] = _utcnow_iso()
        self._repo.save_dashboard(dash)
        return sanitize_for_json(dash)

    def delete_dashboard(self, user_id: str, dashboard_id: str) -> None:
        dash = self._repo.get_dashboard(dashboard_id)
        if not dash:
            raise NotFoundError(f"Dashboard '{dashboard_id}' was not found.")
        verify_ownership(dash, user_id)
        self._repo.delete_dashboard(dashboard_id)
