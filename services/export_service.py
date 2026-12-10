"""Export and report generation service: PDF (ReportLab), multi-sheet Excel, CSV, and JSON."""

from __future__ import annotations

import datetime as dt
import io
import json
import uuid
from typing import Any, Dict, List, Optional
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from dashboard.generator import apply_filters_to_dataframe
from dashboard.kpi_builder import build_kpis
from database.repository import DataRepository
from services.analytics_service import AnalyticsService
from services.dashboard_service import DashboardService
from services.dataset_service import DatasetService
from utils.json_encoder import sanitize_for_json


class ExportService:
    def __init__(
        self,
        dataset_service: DatasetService,
        analytics_service: AnalyticsService,
        dashboard_service: DashboardService,
        repository: DataRepository,
    ) -> None:
        self._ds = dataset_service
        self._analytics = analytics_service
        self._dash = dashboard_service
        self._repo = repository

    def export_csv(
        self,
        user_id: str,
        dataset_id: str,
        *,
        version: str = "cleaned",
        filter_spec: Optional[Dict[str, Any]] = None,
    ) -> tuple[bytes, str]:
        record, df = self._ds.load_owned_dataframe(user_id, dataset_id, version=version)
        if filter_spec:
            df = apply_filters_to_dataframe(df, filter_spec)
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        base_name = record.get("title", dataset_id).replace(" ", "_")
        return csv_bytes, f"{base_name}_{version}.csv"

    def export_excel(
        self,
        user_id: str,
        dataset_id: str,
        *,
        version: str = "cleaned",
        filter_spec: Optional[Dict[str, Any]] = None,
    ) -> tuple[bytes, str]:
        record, df = self._ds.load_owned_dataframe(user_id, dataset_id, version=version)
        if filter_spec:
            df = apply_filters_to_dataframe(df, filter_spec)
        profile = record["profile"]
        analysis = self._analytics.get_full_analysis(user_id, dataset_id)
        kpis = build_kpis(df, profile, analysis)

        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            # Strip timezone from any datetime columns before writing to Excel
            export_df = df.copy()
            for col in export_df.columns:
                if isinstance(export_df[col].dtype, pd.DatetimeTZDtype):
                    export_df[col] = export_df[col].dt.tz_localize(None)
            export_df.to_excel(writer, sheet_name="Dataset", index=False)

            kpi_rows = [
                {
                    "KPI": k.get("title"),
                    "Value": k.get("formatted_value"),
                    "Details": k.get("subtitle"),
                }
                for k in kpis
            ]
            pd.DataFrame(kpi_rows).to_excel(writer, sheet_name="KPIs", index=False)

            num_sum = analysis.get("numeric_summary", [])
            if num_sum:
                pd.DataFrame(num_sum).to_excel(writer, sheet_name="Numeric_Summary", index=False)

            corr_pairs = analysis.get("correlations", {}).get("significant_pairs", [])
            if corr_pairs:
                pd.DataFrame(corr_pairs).to_excel(writer, sheet_name="Correlations", index=False)

            col_meta = [
                {
                    "Column": c["name"],
                    "Type": c["semantic_type"],
                    "Missing_Count": c["missing_count"],
                    "Missing_Pct": c["missing_pct"],
                    "Unique_Count": c["unique_count"],
                    "Flags": ", ".join(c.get("quality_flags", [])),
                }
                for c in profile.get("columns", [])
            ]
            pd.DataFrame(col_meta).to_excel(writer, sheet_name="Data_Quality", index=False)

        base_name = record.get("title", dataset_id).replace(" ", "_")
        return buf.getvalue(), f"{base_name}_analytics.xlsx"

    def export_dashboard_json(
        self,
        user_id: Optional[str],
        dataset_id: str,
        *,
        dashboard_id: Optional[str] = None,
        share_token: Optional[str] = None,
    ) -> tuple[bytes, str]:
        if dashboard_id:
            payload = self._dash.get_dashboard(
                dashboard_id, user_id=user_id, share_token=share_token
            )
            filename = f"dashboard_{dashboard_id}.json"
        else:
            if not user_id:
                raise ValueError("User ID required when exporting dataset dashboard.")
            payload = self._dash.generate_dashboard(user_id, dataset_id, save=False)
            filename = f"dashboard_{dataset_id}.json"

        raw_json = json.dumps(sanitize_for_json(payload), indent=2).encode("utf-8")
        return raw_json, filename

    def export_pdf_report(
        self,
        user_id: str,
        dataset_id: str,
        *,
        goal: Optional[str] = None,
    ) -> tuple[bytes, str, Dict[str, Any]]:
        record, df = self._ds.load_owned_dataframe(user_id, dataset_id, version="cleaned")
        profile = record["profile"]
        analysis = self._analytics.get_full_analysis(user_id, dataset_id, goal=goal)
        insights_bundle = self._analytics.get_insights(user_id, dataset_id, goal=goal)
        kpis = build_kpis(df, profile, analysis)

        buf = io.BytesIO()
        doc = SimpleDocTemplate(
            buf,
            pagesize=letter,
            rightMargin=0.6 * inch,
            leftMargin=0.6 * inch,
            topMargin=0.6 * inch,
            bottomMargin=0.6 * inch,
        )
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "DVTitle",
            parent=styles["Heading1"],
            fontSize=20,
            textColor=colors.HexColor("#0F172A"),
            spaceAfter=6,
        )
        h2_style = ParagraphStyle(
            "DVH2",
            parent=styles["Heading2"],
            fontSize=13,
            textColor=colors.HexColor("#1E3A8A"),
            spaceBefore=12,
            spaceAfter=6,
        )
        body_style = styles["BodyText"]

        elements: List[Any] = []
        ds_title = escape(str(record.get("title", dataset_id)))
        generated_at = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        elements.append(Paragraph(f"DataVista AI — Analytical Report: {ds_title}", title_style))
        elements.append(
            Paragraph(
                f"Generated: {generated_at} | Rows: {profile['summary']['row_count']:,} | "
                f"Columns: {profile['summary']['column_count']} | "
                f"Quality Score: {profile['quality']['overall_score']}/100 ({profile['quality']['grade']})",
                body_style,
            )
        )
        elements.append(Spacer(1, 12))

        # 1. Executive Summary
        elements.append(Paragraph("Executive Summary", h2_style))
        elements.append(Paragraph(escape(insights_bundle.get("executive_summary", "")), body_style))

        # 2. Key Performance Indicators
        if kpis:
            elements.append(Paragraph("Key Performance Indicators", h2_style))
            kpi_data = [["KPI", "Value", "Context"]]
            for k in kpis:
                kpi_data.append(
                    [
                        str(k.get("title", "")),
                        str(k.get("formatted_value", "")),
                        str(k.get("subtitle", ""))[:70],
                    ]
                )
            t = Table(kpi_data, colWidths=[2.1 * inch, 1.5 * inch, 3.6 * inch])
            t.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 9),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ]
                )
            )
            elements.append(t)

        # 3. Statistical Numeric Summary
        num_sum = analysis.get("numeric_summary", [])
        if num_sum:
            elements.append(Paragraph("Statistical Summary (Numeric Columns)", h2_style))
            num_data = [["Column", "Mean", "Median", "Std Dev", "Min", "Max"]]
            for s in num_sum[:10]:
                num_data.append(
                    [
                        str(s["column"])[:22],
                        f"{s['mean']:,.2f}",
                        f"{s['median']:,.2f}",
                        f"{s['std']:,.2f}",
                        f"{s['min']:,.2f}",
                        f"{s['max']:,.2f}",
                    ]
                )
            nt = Table(num_data, colWidths=[1.8 * inch, 1.05 * inch, 1.05 * inch, 1.05 * inch, 1.1 * inch, 1.1 * inch])
            nt.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F766E")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ]
                )
            )
            elements.append(nt)

        # 4. Key Analytical Insights
        insights_list = insights_bundle.get("insights", [])
        if insights_list:
            elements.append(Paragraph("Key Analytical Findings & Recommendations", h2_style))
            for item in insights_list[:8]:
                headline = escape(str(item.get("title", "")))
                expl = escape(str(item.get("explanation", "")))
                metric = escape(str(item.get("supporting_metric", "")))
                elements.append(
                    Paragraph(f"<b>{headline}</b> ({metric}): {expl}", body_style)
                )
                elements.append(Spacer(1, 5))

        # 5. Data Quality & Caveats
        elements.append(Paragraph("Data Quality & Methodology Notes", h2_style))
        for caveat in insights_bundle.get("limitations_and_caveats", []):
            elements.append(Paragraph(f"- {escape(str(caveat))}", body_style))

        doc.build(elements)
        pdf_bytes = buf.getvalue()

        report_meta = sanitize_for_json(
            {
                "report_id": f"rep_{uuid.uuid4().hex[:12]}",
                "owner_id": user_id,
                "dataset_id": dataset_id,
                "format": "pdf",
                "size_bytes": len(pdf_bytes),
                "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            }
        )
        self._repo.save_report_record(report_meta)
        filename = f"{record.get('title', dataset_id).replace(' ', '_')}_report.pdf"
        return pdf_bytes, filename, report_meta
