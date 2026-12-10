# DataVista AI — REST API Documentation

Base URL (Local): `http://localhost:5000/api/v1`  
Base URL (Production): `https://<your-render-service>.onrender.com/api/v1`

---

## Authentication

All protected endpoints verify the caller's identity via **Firebase Authentication ID Tokens**:

```http
Authorization: Bearer <FIREBASE_ID_TOKEN>
```

### Local Development Mode (when Firebase credentials are not configured)
When `APP_ENV=development` and `ALLOW_DEV_AUTH=true` (and Firebase Admin is not initialized), you can test locally using:

```http
X-Dev-User-Id: user_demo_01
X-Dev-User-Email: analyst@example.com
```
*(or `Authorization: Bearer dev:user_demo_01`)*

In `APP_ENV=production`, dev headers are strictly rejected.

---

## Standard Response Envelope

### Success
```json
{
  "success": true,
  "...": "..."
}
```

### Error
```json
{
  "success": false,
  "error": {
    "code": "BAD_REQUEST",
    "message": "Human-readable error description"
  }
}
```

Common HTTP Status Codes: `200 OK`, `201 Created`, `400 Bad Request`, `401 Unauthorized`, `403 Forbidden`, `404 Not Found`, `413 Payload Too Large`, `415 Unsupported Media Type`, `422 Unprocessable Entity`, `503 Service Unavailable`.

---

## 1. Health & Readiness

### `GET /api/v1/health`
Returns service health for Render / load balancers.

### `GET /api/v1/health/ready`
Returns active capabilities (`gemini_ai_configured`, `firebase_auth_enabled`, `metadata_backend`, `storage_backend`).

---

## 2. Dataset Management

### `POST /api/v1/datasets/upload`
Upload CSV (`.csv`), Excel (`.xlsx`, `.xls`), or JSON (`.json`) via `multipart/form-data`.

- **Form Fields**:
  - `file` (required): Dataset file
  - `sheet_name` (optional): Specific Excel sheet name
  - `title` (optional): Custom display title
- **Response (`201 Created`)**: Returns `dataset` object containing `dataset_id`, `profile`, `cleaning_suggestions`, `sheet_names`, `selected_sheet`, and `quality_score`.

### `GET /api/v1/datasets?page=1&page_size=20`
Lists datasets owned by the authenticated user with pagination.

### `GET /api/v1/datasets/<dataset_id>`
Returns full dataset metadata, profile, and cleaning suggestions.

### `GET /api/v1/datasets/<dataset_id>/sheets`
Returns available Excel sheet names (`sheet_names`, `selected_sheet`).

### `POST /api/v1/datasets/<dataset_id>/sheets/select`
Switch active sheet in an Excel workbook.
```json
{ "sheet_name": "Department_Budgets" }
```

### `GET /api/v1/datasets/<dataset_id>/preview?version=cleaned&page=1&page_size=50`
Paginated data preview (`version` = `cleaned` | `raw`).

### `GET /api/v1/datasets/<dataset_id>/profile?version=cleaned`
Returns detailed column-by-column statistics, data quality scores, relationships, cleaning suggestions, and cleaning history.

### `GET /api/v1/datasets/<dataset_id>/quality?version=cleaned`
Returns a focused Data Quality Report (`quality` score breakdown, `columns_with_issues`, `duplicate_rows`, `missing_cells`, and prioritized `cleaning_suggestions`).

### `POST /api/v1/datasets/<dataset_id>/clean/preview`
Dry-run a cleaning plan and inspect `before` vs. `after` row counts, quality scores, and sample transformed rows **without modifying stored data**.
```json
{
  "operations": [
    { "operation": "remove_duplicates" },
    { "operation": "coerce_numeric", "column": "revenue_str" }
  ]
}
```

### `POST /api/v1/datasets/<dataset_id>/clean`
Apply explicit user-approved cleaning operations without modifying the raw original dataset.
```json
{
  "operations": [
    { "operation": "remove_duplicates" },
    { "operation": "trim_whitespace", "column": "channel" },
    { "operation": "normalize_case", "column": "channel", "params": { "case": "title" } },
    { "operation": "coerce_numeric", "column": "revenue_str" },
    { "operation": "parse_dates", "column": "campaign_date" },
    { "operation": "fill_missing", "column": "budget", "params": { "strategy": "median" } }
  ]
}
```
Supported operations: `remove_duplicates`, `trim_whitespace`, `normalize_case`, `coerce_numeric`, `parse_dates`, `fill_missing` (`mean`, `median`, `mode`, `constant`, `ffill`, `drop_rows`), `drop_columns`, `cap_outliers_iqr`.

### `POST /api/v1/datasets/<dataset_id>/reset`
Restores the cleaned dataset back to the untouched raw original.

### `DELETE /api/v1/datasets/<dataset_id>`
Permanently deletes dataset metadata, stored blobs, and conversation history.

---

## 3. Analytics Engine

### `GET /api/v1/datasets/<dataset_id>/analytics/summary?goal=revenue`
Comprehensive descriptive, group-by, ANOVA comparisons, correlations, time-series, anomalies, and conditional ML summary.

### `GET /api/v1/datasets/<dataset_id>/analytics/kpis?goal=revenue`
Returns domain-relevant KPI cards with formatted values and period-over-period trends.

### `GET /api/v1/datasets/<dataset_id>/analytics/correlations`
Returns Pearson & Spearman matrices and significant pairs with p-values.

### `GET /api/v1/datasets/<dataset_id>/analytics/anomalies`
Returns univariate IQR/Z-score outliers and multivariate IsolationForest anomalies.

### `GET /api/v1/datasets/<dataset_id>/analytics/forecast?date_column=order_date&metric_column=revenue&periods=6`
Returns conditional linear-trend forecasts with 95% prediction intervals and RMSE/MAE fit metrics.

### `GET /api/v1/datasets/<dataset_id>/analytics/segmentation?n_clusters=3`
Runs conditional K-Means clustering when dataset suitability criteria are met.

### `GET /api/v1/datasets/<dataset_id>/analytics/feature-importance?target_column=revenue`
Computes RandomForest predictive feature importance for a numeric target.

---

## 4. Automatic Dashboards, Filtering & Saved Dashboards

### `POST /api/v1/datasets/<dataset_id>/dashboard/generate`
```json
{
  "goal": "Understand regional revenue and category profitability",
  "title": "Executive Sales Overview",
  "save": true
}
```
Returns `dashboard` with `kpis`, `charts` (each containing `plotly_spec: { data, layout, config }`, `cross_filter`, `drill_down`, `layout_grid`), and `filters`.

### `POST /api/v1/datasets/<dataset_id>/dashboard/filter`
Dynamically filters dataset rows and recomputes all KPIs and Plotly chart specs from actual filtered rows.
```json
{
  "filters": {
    "date_range": { "column": "order_date", "start": "2025-03-01", "end": "2025-09-30" },
    "categorical": { "region": ["North America", "Europe"] },
    "numeric_range": [{ "column": "revenue", "min": 2000 }],
    "sort": { "column": "revenue", "order": "desc" }
  }
}
```

### `POST /api/v1/datasets/<dataset_id>/charts/data`
Generates a custom Plotly chart specification on demand (`bar`, `line`, `area`, `donut`, `scatter`, `histogram`, `box`).
```json
{
  "chart_type": "bar",
  "x_column": "category",
  "y_column": "revenue",
  "aggregation": "sum"
}
```

### `GET /api/v1/dashboards?page=1&page_size=20`
List user's saved dashboards.

### `GET /api/v1/dashboards/<dashboard_id>`
Retrieve saved dashboard (owner, public, or `?share_token=...`).

### `PATCH /api/v1/dashboards/<dashboard_id>`
Customize title, KPIs/charts layout, or toggle public sharing (`{"is_public": true}` generates a `share_token`).

### `GET /api/v1/dashboards/shared/<share_token>`
Public read-only endpoint for shared dashboards (no auth required).

### `DELETE /api/v1/dashboards/<dashboard_id>`
Delete a saved dashboard.

---

## 5. AI Assistant ("Ask Your Data") & Automatic AI Insights

### `POST /api/v1/datasets/<dataset_id>/ask`
```json
{ "question": "Which category generates the highest total revenue?" }
```
Executes exact Python computations first, passes verified evidence to Gemini (`gemini-4-hydrogen`), and returns `answer`, `answerable`, `verified_evidence`, and `ai_status` (with deterministic fallback if Gemini is unconfigured or unavailable).

### `GET /api/v1/datasets/<dataset_id>/ask/history`
Retrieve conversation history isolated to the current user & dataset.

### `DELETE /api/v1/datasets/<dataset_id>/ask/history`
Clear conversation history for this dataset.

### `GET /api/v1/datasets/<dataset_id>/insights?goal=revenue`
Returns `executive_summary`, traceable `insights`, `limitations_and_caveats`, and `ai_status`.

---

## 6. Exports & Reports

- `GET/POST /api/v1/datasets/<dataset_id>/export/csv` — Download cleaned or filtered CSV
- `GET/POST /api/v1/datasets/<dataset_id>/export/excel` — Multi-sheet Excel workbook (`Dataset`, `KPIs`, `Numeric_Summary`, `Correlations`, `Data_Quality`)
- `GET /api/v1/datasets/<dataset_id>/export/json?dashboard_id=...` — Downloadable dashboard JSON specification
- `GET /api/v1/datasets/<dataset_id>/export/pdf?goal=...` — Formatted multi-section PDF analytical report
- `GET /api/v1/reports` — List user's generated PDF report history
