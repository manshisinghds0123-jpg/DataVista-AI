# DataVista AI — Production Backend

DataVista AI is an intelligent, domain-independent data analytics, automated Plotly dashboard generation, and Gemini-powered data assistant backend built with Python 3.11, Flask, Pandas, NumPy, SciPy, scikit-learn, Plotly, Google GenAI, and Firebase.

---

## Key Capabilities

- **Multi-Format Dataset Ingestion**: Validates and parses CSV (with automatic encoding and delimiter detection), multi-sheet Excel (`.xlsx`, `.xls` with sheet listing & switching), and structured JSON.
- **Intelligent Profiling & Non-Destructive Cleaning**: Computes semantic column types, quality scores, outliers, duplicates, and actionable cleaning suggestions while keeping original `raw` data strictly separate from `cleaned` transformations.
- **Computational Analytics Engine**: Descriptive stats, group-by rankings, ANOVA group comparisons, Pearson/Spearman correlations with p-values, time-series trends & growth, IQR/Z-score/IsolationForest anomaly detection, and conditional ML (K-Means segmentation, trend forecasting, RandomForest feature importance).
- **Automatic Dashboard Generator**: Produces KPI cards, Plotly JSON specifications (`bar`, `line`, `area`, `donut`, `scatter`, `histogram`, `heatmap`, `box`, `choropleth`/`scattergeo`, `table`), cross-filtering metadata, and dynamic server-side filter recomputation.
- **Grounded Gemini AI ("Ask Your Data" & Insights)**: Executes verified Python calculations first (never executing AI-generated code or SQL), feeds verified evidence to Gemini (`gemini-4-hydrogen`), isolates per-user conversations, and degrades gracefully to deterministic analytical summaries if Gemini credentials are unavailable.
- **Exports & Reports**: Multi-section PDF analytical reports (ReportLab), multi-sheet Excel workbooks, CSV exports, and JSON dashboard specifications.
- **Security & Isolation**: Magic-byte + MIME + extension validation, path-confined storage, strict resource ownership verification, Firebase Auth ID token verification, and secret-redacting logs.

---

## Project Structure

```text
├── app.py                   # Flask application factory & entrypoint
├── config.py                # Environment configuration (development, testing, production)
├── requirements.txt         # Pinned Python dependencies
├── Procfile                 # Gunicorn production start command
├── render.yaml              # Render Blueprint deployment spec
├── .env.example             # Environment variable template (no secrets)
├── authentication/          # Firebase Auth verification & ownership decorators
├── database/                # Firebase Admin (Firestore + Storage) & local fallback repository
├── data_processing/         # Upload validation, loaders, profiler, non-destructive cleaner
├── analytics/               # Descriptive, time-series, anomaly, conditional ML, orchestrator
├── dashboard/               # KPI builder, Plotly chart builder, auto generator & filter engine
├── ai/                      # Google GenAI client, safe query planner, Ask Your Data, insights
├── services/                # Dataset, analytics, dashboard, and export business services
├── routes/                  # Modular Flask REST API blueprints (/api/v1/*)
├── utils/                   # APIError handlers, safe JSON encoder, cache, secret-safe logging
├── sample_data/             # Sample CSV, multi-sheet XLSX, JSON, and messy datasets
├── docs/API_DOCUMENTATION.md
└── tests/                   # Automated pytest suite
```

---

## Running Locally (VS Code)

1. **Create & activate a Python 3.11 virtual environment**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate        # macOS/Linux
   # .venv\Scripts\activate         # Windows
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   - Set `GEMINI_API_KEY` to enable Gemini AI narrative responses (without it, deterministic analytics and fallback explanations still work).
   - Optionally configure Firebase credentials (see below). If omitted in `APP_ENV=development`, the backend runs with local JSON/filesystem persistence and accepts `X-Dev-User-Id: demo_user` for local API testing.

4. **Start the development server**:
   ```bash
   python app.py
   ```
   The API runs on `http://localhost:5000`. Verify via `GET http://localhost:5000/api/v1/health`.

5. **Run automated tests**:
   ```bash
   pytest -v
   ```

---

## Firebase Setup (Optional in Local Dev; Required for Production)

All Firebase environment variables (`FIREBASE_CREDENTIALS_JSON`, `FIREBASE_CREDENTIAL_BASE64`, `FIREBASE_CREDENTIAL_PATH`, `FIREBASE_PROJECT_ID`, `FIREBASE_STORAGE_BUCKET`) are **optional during local development**. When omitted, DataVista AI automatically runs in `local_development` mode using local JSON/filesystem storage (`./local_storage`) and `X-Dev-User-Id` authentication.

To enable **Firebase Authentication, Firestore, and Firebase Storage** (no code changes needed):

1. Create a Firebase project at [console.firebase.google.com](https://console.firebase.google.com).
2. Enable **Authentication** (Email/Password, Google Sign-In, etc.), **Firestore Database**, and **Cloud Storage**.
3. Go to **Project Settings → Service Accounts → Generate new private key** to download `serviceAccountKey.json`.
4. Set environment variables:
   - Local: `FIREBASE_CREDENTIAL_PATH=./serviceAccountKey.json` (never commit this file!), `FIREBASE_PROJECT_ID=<your-project-id>`, and `FIREBASE_STORAGE_BUCKET=<your-project>.firebasestorage.app`.
   - Render / Cloud: Base64-encode the JSON (`base64 -w 0 serviceAccountKey.json`) and set `FIREBASE_CREDENTIAL_BASE64` (or `FIREBASE_CREDENTIALS_JSON`) along with `FIREBASE_PROJECT_ID` and `FIREBASE_STORAGE_BUCKET`.

---

## Gemini API Setup

1. Create an API key in [Google AI Studio](https://aistudio.google.com/).
2. Set `GEMINI_API_KEY` in `.env` (local) or Render Environment Variables (production).
3. Default model: `gemini-4-hydrogen` (configurable via `GEMINI_MODEL`).

---

## Connecting the Firebase Studio (Firestudio.ai) Frontend

1. Add your Firestudio preview and production origins to `CORS_ORIGINS` (comma-separated, e.g. `https://your-app.web.app,http://localhost:3000`).
2. Sign users in on the frontend using the Firebase Web SDK, obtain their ID token (`await user.getIdToken()`), and send it on every API request:
   ```ts
   const token = await auth.currentUser?.getIdToken();
   const res = await fetch(`${API_BASE_URL}/api/v1/datasets`, {
     headers: { Authorization: `Bearer ${token}` },
   });
   ```
3. Render `chart.plotly_spec.data` and `chart.plotly_spec.layout` directly using `react-plotly.js` or `plotly.js-dist-min`.
4. See [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md) for the complete API contract.

---

## Deploying to Render

1. Push this repository to GitHub (excluding `.env` and service account files).
2. On Render, select **New → Blueprint** (uses `render.yaml`) or **New → Web Service**:
   - **Runtime**: Python 3.11
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn --bind 0.0.0.0:$PORT --workers 2 --threads 4 --timeout 120 "app:create_app()"`
   - **Health Check Path**: `/api/v1/health`
3. Configure production environment variables in Render Dashboard:
   - `APP_ENV=production`
   - `ALLOW_DEV_AUTH=false`
   - `SECRET_KEY=<random-64-hex>`
   - `GEMINI_API_KEY=<your-key>`
   - `FIREBASE_CREDENTIAL_BASE64=<base64-service-account>`
   - `FIREBASE_PROJECT_ID=<your-project-id>`
   - `FIREBASE_STORAGE_BUCKET=<your-bucket>`
   - `CORS_ORIGINS=<your-frontend-urls>`
4. **Persistent Storage on Render**: Render's container filesystem is ephemeral across redeploys and restarts. For production persistence, configure Firebase Firestore + Firebase Storage (`FIREBASE_CREDENTIAL_BASE64` and `FIREBASE_STORAGE_BUCKET`) so uploaded datasets, cleaned snapshots, dashboards, and reports persist durably in Google Cloud.

---

## REST API Reference & Examples

All endpoints return JSON `{ "success": true, ... }` or `{ "success": false, "error": { "code": "...", "message": "..." } }`. See [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md) for the full contract.

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/api/v1/health` | `GET` | Service health & active running mode |
| `/api/v1/health/ready` | `GET` | Readiness & active storage/AI/auth backends |
| `/api/v1/datasets/upload` | `POST` | Upload `.csv`, `.xlsx`, `.xls`, or `.json` |
| `/api/v1/datasets` | `GET` | Paginated list of user datasets |
| `/api/v1/datasets/<id>` | `GET` | Full dataset metadata & profile |
| `/api/v1/datasets/<id>/profile` | `GET` | Column statistics & cleaning suggestions |
| `/api/v1/datasets/<id>/quality` | `GET` | Dedicated data quality report |
| `/api/v1/datasets/<id>/clean/preview` | `POST` | Dry-run cleaning preview (non-persistent) |
| `/api/v1/datasets/<id>/clean` | `POST` | Apply cleaning operations (raw preserved) |
| `/api/v1/datasets/<id>/reset` | `POST` | Reset cleaned data back to raw original |
| `/api/v1/datasets/<id>/analytics/summary` | `GET` | Full analytics + `method_selection_rationale` |
| `/api/v1/datasets/<id>/analytics/kpis` | `GET` | Automatically selected KPI cards |
| `/api/v1/datasets/<id>/dashboard/generate` | `POST` | Generate sectioned Plotly dashboard |
| `/api/v1/datasets/<id>/dashboard/filter` | `POST` | Dynamically recompute KPIs & charts |
| `/api/v1/datasets/<id>/insights` | `GET` | Grounded AI insights & caveats |
| `/api/v1/datasets/<id>/ask` | `POST` | Ask Your Data (calculated evidence + Gemini) |
| `/api/v1/datasets/<id>/export/pdf` | `GET` | Download formatted PDF report |
| `/api/v1/datasets/<id>/export/excel` | `GET` | Download multi-sheet Excel workbook |
| `/api/v1/datasets/<id>/export/csv` | `GET`/`POST` | Download cleaned or filtered CSV |

### Example: Upload Dataset (Local Development Mode)
```bash
curl -X POST http://localhost:5000/api/v1/datasets/upload \
  -H "X-Dev-User-Id: demo_user" \
  -F "file=@sample_data/retail_sales.csv"
```
Response (`201 Created`):
```json
{
  "success": true,
  "dataset": {
    "dataset_id": "ds_a1b2c3d4e5f6",
    "row_count": 30,
    "column_count": 9,
    "quality_score": 98.5
  }
}
```

### Example: Generate Dashboard
```bash
curl -X POST http://localhost:5000/api/v1/datasets/ds_a1b2c3d4e5f6/dashboard/generate \
  -H "X-Dev-User-Id: demo_user" \
  -H "Content-Type: application/json" \
  -d '{"goal": "Analyze regional revenue and profitability", "save": true}'
```
Response (`201 Created`):
```json
{
  "success": true,
  "dashboard": {
    "dashboard_id": "dash_123456abcdef",
    "kpis": [{ "title": "Total Records", "formatted_value": "30" }],
    "sections": [{ "section_id": "trends_and_time", "chart_ids": ["chart_ts_line_0"] }],
    "charts": [{ "chart_id": "chart_ts_line_0", "chart_type": "line", "plotly_spec": { "data": [], "layout": {} } }]
  }
}
```

### Example: Ask Your Data
```bash
curl -X POST http://localhost:5000/api/v1/datasets/ds_a1b2c3d4e5f6/ask \
  -H "X-Dev-User-Id: demo_user" \
  -H "Content-Type: application/json" \
  -d '{"question": "Which category performs best by revenue?"}'
```
Response (`200 OK`):
```json
{
  "success": true,
  "question": "Which category performs best by revenue?",
  "answerable": true,
  "query_intent": "top_categories",
  "answer": "Grouped by category (sum of revenue): the leading category is Electronics...",
  "verified_evidence": { "group_breakdown": { "rows": [{ "category": "Electronics", "revenue": 195600.0 }] } }
}
```
