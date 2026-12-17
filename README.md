# House Price Prediction — End-to-End MLOps Pipeline

Production-style MLOps pipeline for residential property price regression (**Ames Housing / Kaggle *House Prices***), featuring a modular scikit-learn `Pipeline` (`Lasso`), automated MLflow experiment tracking and quality gates, model versioning with aliases (`@champion`, `@previous`), containerized FastAPI serving behind Docker Compose, structured JSON logging, Prometheus + Grafana operational monitoring, and offline statistical data drift detection (PSI, KS, Chi-Square, BH-FDR).

---

## 1. Problem, Dataset & Quality Gate Rationale

### Objective & Dataset
- **Task:** Supervised tabular regression predicting residential **`SalePrice`** (USD) from **79 raw predictive features** (`34` numeric/temporal, `45` categorical; `Id` excluded from modeling and logs).
- **Source & Attribution:** [Kaggle — *House Prices: Advanced Regression Techniques*](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) (Ames Housing dataset originally compiled by Dean De Cock, Iowa State University). Total raw files in `data/raw/` (`train.csv`, `test.csv`, `data_description.txt`) are **< 1 MB**, included for immediate clone-and-run reproducibility. Data usage follows Kaggle competition/academic attribution terms.
- **Privacy (No PII):** The dataset contains property characteristics only — no personal identifiers (names, emails, IDs, or phone numbers). The row index `Id` is stripped prior to training and never written to prediction logs.
- **Model & Target Transform:** Regularized linear regression (`Lasso`, `alpha=0.00035`, `max_iter=30000`, `random_state=42`) trained on `log1p(SalePrice)` and inverted via `expm1` at inference time, packaged together with preprocessing and domain feature engineering (`area`, `rooms`, `amenities`, `interactions`) in a single scikit-learn `Pipeline` (`artifacts/model_pipeline.joblib`).
- **Deterministic Split:** `70%` train (`1,022` rows) / `15%` validation (`219` rows) / `15%` holdout test (`219` rows) from `1,460` labeled rows (`random_state=42`).

### Baseline Benchmarks & Why These Quality Gates?

Baseline evaluation (`config.yaml` → `baseline_benchmarks`) establishes reference performance before enforcing automated promotion gates:

| Metric | Baseline Value | Interpretation |
|---|---:|---|
| Train MAE | `$12,465.12` | In-sample error |
| Validation MAE / RMSE | `$13,322.57` / `$18,644.60` | Tuned generalization (`R² = 0.9447`) |
| Validation Overfit Gap (Val − Train MAE) | `$857.46` | Tight gap, low variance |
| Holdout Test MAE / RMSE | `$14,591.27` / `$26,441.73` | Unseen holdout error (`MAPE = 7.96%`, `R² = 0.9081`) |

Every training run is evaluated against **5 hard quality gates** (`config.yaml` → `quality_gates`). Any failure marks the MLflow run `FAILED`, blocks Model Registry registration, and raises an error (returning a non-zero exit code when `--strict-exit` is passed):

| Gate | Rule | Why This Threshold |
|---|---|---|
| `QG-01` | `test_mae <= $16,500.00` | Gives ~13% headroom above baseline (`$14,591.27`) while rejecting noticeably underfit models (~10% of median home price). |
| `QG-02` | `test_rmse <= $28,000.00` | Caps severe tail-error blowups (~6% buffer above baseline `$26,441.73`). |
| `QG-03` | `test_r2 >= 0.9000` | Requires explaining at least 90% of holdout variance (baseline `0.9081`). |
| `QG-04` | `val_overfit_gap_mae <= $2,500.00` | Rejects high-variance / overfit candidates (~3× baseline gap of `$857.46`). |
| `QG-05` | `inference_integrity == 1.0` | Enforces 100% finite, strictly positive (`> $0`) predictions with no NaN/Inf outputs. |

---

## 2. System Architecture & Ports

```mermaid
flowchart LR
    subgraph Training["Training & Lifecycle (Host / CLI)"]
        Raw["Ames Housing CSV\n(data/raw/)"] --> Train["python -m src.train\n(Validate + Pipeline + QG-01..05)"]
        Train --> Promote["scripts/promote.py &\nscripts/rollback.py"]
    end

    subgraph Stack["Docker Compose Stack (mlops-net)"]
        MLflow["MLflow Server + Registry\n(:5000, sqlite + mlartifacts)"]
        API["FastAPI Serving\n(:8000, @champion alias)"]
        Prom["Prometheus\n(:9090, 5 Alert Rules)"]
        Graf["Grafana\n(:3000, 14 Provisioned Panels)"]
    end

    Train -->|Params, Metrics, Tags, Model| MLflow
    Promote -->|Move @champion / @previous| MLflow
    API -->|Loads @champion on startup / reload| MLflow
    Client["Traffic / Smoke Test\n(HTTP JSON)"] --> API
    API -->|/metrics scrape| Prom
    Prom --> Graf

    subgraph Batch["Offline Drift Diagnostics"]
        Drift["scripts/run_drift_report.py\n(PSI, KS, Chi², BH-FDR)"]
        Reports["reports/drift/\n(JSON, MD, PNG + Exit Code)"]
        Drift --> Reports
    end
```

### Services & Ports

| Service | Container | Host Port | Purpose |
|---|---|---:|---|
| **MLflow** | `house-price-mlflow` | `5000` | Experiment tracking UI, Model Registry, and alias management (`@champion`, `@previous`, `@challenger`). |
| **FastAPI** | `house-price-api` | `8000` | Serving API (`/health`, `/predict`, `/metrics`, protected `/admin/reload`, Swagger UI at `/docs`). |
| **Prometheus** | `house-price-prometheus` | `9090` | Scrapes `api:8000/metrics` and evaluates 5 operational alert rules. |
| **Grafana** | `house-price-grafana` | `3000` | Auto-provisioned dashboard (`house_price_overview.json`) with 14 live panels across 3 rows. |

---

## 3. Repository Structure

```text
house-price-prediction-mlops/
├── app/                     # FastAPI serving, Pydantic schemas, MLflow loader, JSON logging
├── config.yaml              # Paths, splits, Lasso hyperparameters, baseline benchmarks, gates, drift thresholds
├── data/raw/                # Ames Housing train.csv, test.csv, data_description.txt (< 1 MB)
├── docs/screenshots/        # Verification screenshots referenced in this README
├── monitoring/
│   ├── prometheus/          # prometheus.yml & alert_rules.yml (5 rules)
│   └── grafana/             # Auto-provisioned datasource & 14-panel dashboard JSON
├── reports/drift/           # 3-way statistical drift reports (.json, .md) & PNG charts
├── scripts/                 # promote.py, rollback.py, smoke_test.py, generate_traffic.py, run_drift_report.py
├── src/                     # config.py, data.py, features.py, evaluate.py, train.py, drift.py
├── tests/                   # Automated pytest suite (API, quality gates, monitoring, drift)
├── Dockerfile               # Multi-stage image (no model weights baked into image)
├── docker-compose.yml       # 4-service stack: mlflow, api, prometheus, grafana
├── requirements.txt         # Fully pinned dependencies (==)
└── .env.example             # Safe environment variable template
```

---

## 4. Quickstart — Run From Zero

### Prerequisites
- **Docker Desktop** (or Docker Engine + Compose v2) running.
- **Python 3.11+** with `venv`.
- Ports `3000`, `5000`, `8000`, and `9090` free on localhost.

### Step 1 — Clone & Environment Setup

**Windows (PowerShell):**
```powershell
git clone https://github.com/alwanmr/Assignment-Day-47---Python-Powered-MLOps
cd house-price-prediction-mlops
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

**macOS / Linux (Bash):**
```bash
git clone https://github.com/alwanmr/Assignment-Day-47---Python-Powered-MLOps
cd house-price-prediction-mlops
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` locally (never commit it) and set your own strong values for `ADMIN_TOKEN` and `GRAFANA_ADMIN_PASSWORD`.

### Step 2 — Start the Docker Compose Stack

```powershell
docker compose up -d --build
docker compose ps
```

Verify all 4 containers (`house-price-mlflow`, `house-price-api`, `house-price-prometheus`, `house-price-grafana`) report `Up` / `healthy`. Open:
- MLflow UI: `http://localhost:5000`
- FastAPI Docs: `http://localhost:8000/docs`
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000` (login using `.env` Grafana credentials)

> **Note:** On a brand-new clone before any model is registered as `@champion`, the API boots cleanly and serves `/health` as degraded (`model_loaded = 0`, `/predict` returns `503`) until you complete Step 3 and hot-reload.

### Step 3 — Train Models (Pass & Intentional Fail) & Register `@champion`

Point host CLI commands to the running MLflow server container:

**Windows (PowerShell):**
```powershell
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"

# 1. Passing baseline run -> registered as Version 1 and aliased @champion
python -m src.train --alias champion --run-name "lasso-baseline-v1"

# 2. Intentional failing quality-gate run (severely underfit alpha) -> FAILED, NOT registered
python -m src.train --alpha 0.5 --run-name "lasso-underfit-gate-fail" --strict-exit

# 3. Second passing candidate run -> registered as Version 2 (ready for promote/rollback demo)
python -m src.train --alpha 0.0004 --run-name "lasso-candidate-v2"
```

**macOS / Linux (Bash):** use `export MLFLOW_TRACKING_URI=http://localhost:5000` and run the same three `python -m src.train` commands.

### Step 4 — Promote, Hot-Reload, Smoke Test & Rollback

Read `ADMIN_TOKEN` from `.env` without echoing it to logs, promote Version 2, verify `/health` and `/admin/reload` auth guards (`401`/`403`), then rollback to Version 1:

**Windows (PowerShell):**
```powershell
$ADMIN_TOKEN = (Get-Content .env \vert{} Where-Object {$_ -match '^ADMIN_TOKEN=' }) -replace '^ADMIN_TOKEN=', ''

# Load @champion (v1) into running API & verify auth guards + /predict
python -m scripts.smoke_test --test-auth --admin-token $ADMIN_TOKEN --expected-version 1 --expected-alias champion

# Promote v2 -> @champion (moves v1 -> @previous), reload API, verify /health
python -m scripts.promote --version 2
python -m scripts.smoke_test --admin-token $ADMIN_TOKEN --expected-version 2 --expected-alias champion

# Rollback @champion -> @previous (v1), reload API, verify /health
python -m scripts.rollback
python -m scripts.smoke_test --admin-token $ADMIN_TOKEN --expected-version 1 --expected-alias champion
```

Check structured JSON logs:
```powershell
docker compose logs --tail 20 api
```

### Step 5 — Generate Traffic & Inspect Grafana

```powershell
# Normal traffic mix
python -m scripts.generate_traffic --scenario normal --count 60 --interval 0.1

# Simulated upscale market shift (visible live in Grafana quantiles)
python -m scripts.generate_traffic --scenario luxury_shift --count 60 --interval 0.1
```

Open `http://localhost:3000` → **House Price Overview** dashboard to view live golden signals and shifted feature/prediction distributions.

### Step 6 — Run Statistical Drift Report (with CI Exit Codes)

```powershell
# Generate full 3-way reports + PNG charts and check normal scenario (expect exit code 0)
python -m scripts.run_drift_report --check-scenario normal

# Check intentionally drifted scenario without overwriting plots (expect exit code 1)
python -m scripts.run_drift_report --check-scenario drifted --no-plots
```

### Step 7 — Run Automated Test Suite

```powershell
pytest -v
```

---

## 5. Implementation Highlights

### Modular Pipeline & Data Validation (`src/data.py`, `src/features.py`, `src/train.py`)
- Strict schema and integrity checks prior to splitting: raw row count (`1,460`), exact feature count (`79`), presence of `Id` and `SalePrice`, non-null and strictly positive target checks, and disjoint train/val/test splits.
- Domain feature engineering (`area`, `rooms`, `amenities`, `interactions`) encapsulated inside the scikit-learn `Pipeline` with zero data leakage.
- Full MLflow tracking: hyperparameters, train/val/test metrics, data hashes/git metadata tags, serialized pipeline artifact, and automated gate evaluation (`QG-01`–`QG-05`).

### Serving, Security & Observability Bonus Features (`app/`, `monitoring/`)
- **Registry-Backed Serving:** FastAPI pulls the active model from MLflow via `@champion` alias (no `.joblib`/`.pkl` baked into `Dockerfile`), returning `422` on schema violations and `503` if no model is loaded.
- **Protected Admin Endpoint (+3 bonus):** `POST /admin/reload` validates `X-Admin-Token` against `ADMIN_TOKEN` from environment variables using constant-time comparison (`secrets.compare_digest`), returning `401` (missing), `403` (invalid), or `503` (unconfigured).
- **Structured JSON Logging:** One JSON line per request (`request_id`, `model_version`, input features, prediction, latency) with automatic defense-in-depth redaction of `ADMIN_TOKEN`, `GRAFANA_ADMIN_PASSWORD`, and sensitive headers.
- **5 Prometheus Alert Rules (+3 bonus)** (`monitoring/prometheus/alert_rules.yml`):

| Alert | Severity | For | Condition Summary |
|---|---|---|---|
| `HousePriceAPIDown` | `critical` | `1m` | `up{job="house-price-api"} == 0` |
| `HousePriceModelNotLoaded` | `critical` | `2m` | `model_loaded == 0` (degraded state) |
| `HousePriceHighErrorRate5xx` | `warning` | `2m` | Non-health HTTP 5xx ratio `> 5%` over `5m` |
| `HousePriceHighLatencyP95` | `warning` | `3m` | `POST /predict` p95 latency `> 500ms` over `5m` |
| `HousePriceReloadFailures` | `warning` | `0m` | `>= 3` unauthorized/failed/unconfigured `/admin/reload` calls in `5m` |

- **14 Provisioned Grafana Panels** (`monitoring/grafana/dashboards/house_price_overview.json`):
  - *Row 1 — Service Health & Active Model State:* `API Availability`, `Model Readiness`, `Served Model Version & Alias`, `Total Successful Predictions`, `Successful Hot-Reloads`.
  - *Row 2 — API Golden Signals:* `API Request Rate by Endpoint (2m rate)`, `API Error Rate Ratio (4xx & 5xx, 2m rate)`, `POST /predict Latency (p50 / p95 / p99, 2m window)`, `Admin Hot-Reload Calls by Outcome (Cumulative)`.
  - *Row 3 — Model Outputs & Feature Distributions:* `Predictions by Model Version & Status (Cumulative)`, `Predicted SalePrice Quantiles (USD, 5m window)`, `Input Feature: GrLivArea (sq ft, 5m)`, `Input Feature: TotalBsmtSF (sq ft, 5m)`, `Input Feature: OverallQual (1-10, 5m)`.

---

## 6. Statistical Data Drift Detection & Findings

Offline batch diagnostics (`src/drift.py`, `scripts/run_drift_report.py`) evaluate all **79 raw predictive features** against `X_train` (`1,022` rows) using a **3-way validation protocol** with:
- **Population Stability Index (PSI):** `10` quantile bins (`zero_inflated_threshold=0.85` binary fallback for sparse columns such as `PoolArea`), explicit missingness bin, smoothing floor `epsilon=0.0001`. Thresholds: `< 0.10` (`NO_DRIFT`), `0.10–0.25` (`MODERATE_DRIFT`), `>= 0.25` (`SIGNIFICANT_DRIFT`).
- **Two-Sample Kolmogorov–Smirnov (KS):** Numerical/temporal features.
- **Pearson Chi-Square + Cramér's V:** Categorical features with rare-category pooling (`chi2_min_expected=5.0` → `"__OTHER_RARE__"`) and `low_power_warning` flags.
- **Benjamini–Hochberg FDR correction (`alpha=0.05`):** Controls false discoveries across 79 simultaneous tests.
- **Prediction Distribution Drift:** Scores predicted `SalePrice` USD shifts using PSI and KS.

### 3-Way Validation Summary

| Metric | `normal_iid` (`X_train` vs holdout `X_test`) | `normal` (`X_train` vs Kaggle `test.csv`) | `drifted` (`X_train` vs synthetic shifted `test.csv`) |
|---|---:|---:|---:|
| Reference / Comparison rows | `1022 / 219` | `1022 / 1459` | `1022 / 1459` |
| Significant drift (`PSI >= 0.25`) | `0` | `0` | **`10`** |
| Moderate drift (`0.10–0.25`) | `2` | `0` | `0` |
| No drift (`PSI < 0.10`) | `77` | `79` | `69` |
| BH-FDR significant (`q < 0.05`) | `0` | `0` | **`10`** |
| Dataset status | `NO_DRIFT` | `NO_DRIFT` | **`DRIFT_DETECTED`** |
| Exit code (`--check-scenario`) | `0` | `0` | **`1`** |

### Prediction Distribution Drift (`SalePrice` USD)

| Scenario | Median Pred USD | PSI | Status | KS Stat | p-value |
|---|---:|---:|---|---:|---:|
| *Reference (`X_train`, in-sample)* | *$166,068.84* | *—* | *Baseline* | *—* | *—* |
| `normal_iid` | `$150,176.64` | `0.0762` | `NO_DRIFT` | `0.1014` | `0.0456` |
| `normal` | `$158,391.28` | `0.0176` | `NO_DRIFT` | `0.0525` | `0.0695` |
| `drifted` | **`$218,162.93`** | **`0.5685`** | **`SIGNIFICANT_DRIFT`** | `0.3156` | `0.00e+00` |

### How Synthetic Drift Was Generated — Sensitivity (`10/10` Detected)

| Feature | Transformation (`seed=42`) | Normal IID PSI | Normal PSI | Drifted PSI | Status | q-value |
|---|---|---:|---:|---:|---|---:|
| `GrLivArea` | Scale ×1.35 + N(0, 25) | `0.0548` | `0.0257` | **`0.8141`** | `SIGNIFICANT_DRIFT` | `0.00e+00` |
| `1stFlrSF` | Scale ×1.35 + N(0, 25) | `0.0407` | `0.0086` | **`0.7500`** | `SIGNIFICANT_DRIFT` | `0.00e+00` |
| `TotalBsmtSF` | Scale ×1.35 + N(0, 25) | `0.0217` | `0.0170` | **`0.5931`** | `SIGNIFICANT_DRIFT` | `0.00e+00` |
| `LotFrontage` | Additive +18.0 ft + 15% extra missingness | `0.1420` | `0.0175` | **`0.6950`** | `SIGNIFICANT_DRIFT` | `0.00e+00` |
| `YearBuilt` | +15 years (capped at `YrSold`) | `0.0213` | `0.0050` | **`0.8132`** | `SIGNIFICANT_DRIFT` | `0.00e+00` |
| `YearRemodAdd` | +15 years (bounded `[YearBuilt, YrSold]`) | `0.0252` | `0.0107` | **`2.5768`** | `SIGNIFICANT_DRIFT` | `0.00e+00` |
| `OverallQual` | +2 ordinal points (clipped `[1, 10]`) | `0.0633` | `0.0146` | **`1.9728`** | `SIGNIFICANT_DRIFT` | `0.00e+00` |
| `Neighborhood` | 40% reassigned to `NridgHt`/`NoRidge`/`StoneBr` | `0.0922` | `0.0552` | **`0.8572`** | `SIGNIFICANT_DRIFT` | `0.00e+00` |
| `KitchenQual` | 45% non-`Ex` upgraded to `Ex` (60%) / `Gd` (40%) | `0.0196` | `0.0063` | **`0.5528`** | `SIGNIFICANT_DRIFT` | `0.00e+00` |
| `SaleType` | 25% reassigned to `New` | `0.0878` | `0.0089` | **`0.4090`** | `SIGNIFICANT_DRIFT` | `0.00e+00` |

### Untouched Control Features — Specificity (`6/6` `NO_DRIFT`)

| Feature | Type | Normal PSI | Drifted PSI | Status |
|---|---|---:|---:|---|
| `LotArea` | numeric | `0.0162` | `0.0162` | `NO_DRIFT` |
| `OverallCond` | numeric | `0.0026` | `0.0026` | `NO_DRIFT` |
| `MSZoning` | categorical | `0.0223` | `0.0223` | `NO_DRIFT` |
| `CentralAir` | categorical | `0.0003` | `0.0003` | `NO_DRIFT` |
| `Foundation` | categorical | `0.0038` | `0.0038` | `NO_DRIFT` |
| `RoofStyle` | categorical | `0.0091` | `0.0091` | `NO_DRIFT` |

### Limitations of Statistical Drift Detection
- **Univariate blind spot:** PSI, KS, and Chi-Square inspect one feature at a time and miss joint correlation or ratio shifts (e.g., `GrLivArea / TotalBsmtSF`).
- **Covariate shift ≠ accuracy degradation:** In a sparse `Lasso` model (`126 / 250` active encoded features), drift in zero-coefficient features has zero impact on MAE; *concept drift* requires new ground-truth labels to detect.
- **Sample-size sensitivity & multiple testing:** Large samples exaggerate tiny shifts to `p < 0.05`, while 79 simultaneous tests inflate false positives; effect sizes (PSI, Cramér's V) and Benjamini–Hochberg `q_value` mitigate this.
- **Zero-inflation & rare categories:** Columns like `PoolArea` (~99.5% zeros) and rare nominal levels (`RoofMatl`, `Utilities`) destabilize quantile bins and Chi-Square counts; binary fallback, `__OTHER_RARE__` pooling, and `low_power_warning` flags reduce distortion.
- **Binning & smoothing sensitivity:** Exact PSI values depend on `n_bins=10` and `epsilon=0.0001`.
- **Offline batch vs. real-time alerting:** Batch diagnostics complement live Grafana histograms; automated retraining triggers are deferred to scheduled orchestration.

### Why Prometheus Pushgateway Is Intentionally Deferred (Future Work)

Formal statistical drift tests (`PSI`, `KS`, `Chi-Square`) are kept in the offline batch engine rather than inside `/predict` or pushed to Prometheus Pushgateway in this release for 4 reasons:
1. **Live distribution shifts already surface in Grafana:** Running `scripts/generate_traffic.py --scenario luxury_shift` pushes real-time shifts directly into the provisioned Grafana histograms (`SalePrice`, `GrLivArea`, `TotalBsmtSF`, `OverallQual`), covering online operational monitoring.
2. **Latency & cardinality safety:** Computing quantile binning, KS tests, and Chi-Square contingency tables over `X_train` and all 79 features (`45` categorical, which Prometheus histograms cannot natively ingest without pooling) inside FastAPI would degrade serving latency and risk high-cardinality metric bloat.
3. **Complete drift evidence is already delivered:** The batch runner produces reproducible 3-way JSON/Markdown reports, prediction drift metrics (`$158,391.28` vs. `$218,162.93`), CI exit codes (`0` / `1`), and 2 visualizations under `reports/drift/`.
4. **Clean, verified stack scope:** Compact hands-on demos often colocate simplified drift alerts inside Grafana on a single screen. Adding a 5th container (**Pushgateway**), scrape config, extra alert rules, dashboard JSON updates, and test refactors was deferred to preserve stability on the verified 4-service stack. As **Future Work**, `scripts/run_drift_report.py` can be scheduled via Cron/Airflow to push scalar summary gauges (e.g., `data_drift_psi`, `prediction_drift_psi`) to Pushgateway for longitudinal trend alerting.

### Drift Visualizations

![Top 15 Features by PSI Across Scenarios](reports/drift/figures/top_psi_comparison.png)

![Drifted Feature and Prediction Distributions](reports/drift/figures/drifted_feature_distributions.png)

---

## 7. Evidence & Verification Screenshots

1. **Training Quality Gate (PASS & FAIL runs in terminal + MLflow Runs UI):**
   ![Training Pass and Fail Quality Gates](docs/screenshots/01_train_gate_fail.png)
   ![Training Pass and Fail Quality Gates](docs/screenshots/01_train_gate_pass.png)

2. **MLflow Model Registry (≥ 2 versions & `@champion` / `@previous` aliases):**
   ![MLflow Model Registry](docs/screenshots/02_mlflow_registry.png)

3. **Promote → `/health` → Rollback → `/health` (Version Transition):**
   ![Promote and Rollback Health Verification](docs/screenshots/03_promote_health.png)
   ![Promote and Rollback Health Verification](docs/screenshots/03_rollback_health.png)

4. **Docker Compose (`4` Services Up) & `smoke_test.py` Passed:**
   ![Docker Compose and Smoke Test](docs/screenshots/04_docker_smoke_test.png)

5. **Structured JSON API Logs (`docker compose logs api`):**
   ![Structured JSON Logs](docs/screenshots/05_json_logs.png)

   Sample lines:
   ```json
    house-price-api  | {"timestamp_utc": "2026-12-17T16:38:51.699569+00:00", "level": "INFO", "logger": "app.main", "event": "prediction_completed", "service": "house-price-api", "request_id": "0aa79f58-3ed3-4a8b-bfaf-28b5f6b8d092", "message": "Prediction completed", "model_name": "house-price-lasso", "model_version": "3", "model_alias": "champion", "run_id": "e2f81a67c490485bb0d95a8aa2f8ee1c", "predicted_sale_price": 254974.56, "inference_latency_ms": 35.62, "key_features": {"GrLivArea": 1685.0, "TotalBsmtSF": 1685.0, "OverallQual": 8.0}}
    house-price-api  | {"timestamp_utc": "2026-12-17T16:38:51.700348+00:00", "level": "INFO", "logger": "app.main", "event": "http_request", "service": "house-price-api", "request_id": "0aa79f58-3ed3-4a8b-bfaf-28b5f6b8d092", "message": "HTTP request completed", "method": "POST", "path": "/predict", "endpoint": "/predict", "status_code": 200, "latency_ms": 37.2}
   ```

6. **Grafana Dashboard (Request Rate, p95 Latency, Error Rate, Model Version, Feature & Prediction Distributions):**
   ![Grafana Monitoring Dashboard](docs/screenshots/06_grafana_dashboard.png)

7. **Statistical Drift Report Output & Exit Codes (`normal=0`, `drifted=1`):**
   ![Drift Report Output and Exit Codes](docs/screenshots/07_drift_report.png)

---

## 8. What I Would Do Differently in Real Production

If this pipeline were deployed for a real production business, I would replace local single-host conveniences with hardened infrastructure: move MLflow's backend store and artifact storage to managed PostgreSQL + S3/GCS with automated backups; store `ADMIN_TOKEN` and credentials in a dedicated secrets manager (e.g., AWS Secrets Manager or Vault) behind an HTTPS reverse proxy with mTLS/OAuth2 and rate limiting; add Prometheus **Alertmanager** routing critical alerts to Slack/PagerDuty and scheduled drift jobs (**Airflow / Prefect / Cron**) pushing scalar PSI gauges to Pushgateway alongside automated retraining pipelines gated by human-in-the-loop approval; version datasets and feature schemas with **DVC** or a feature store; and enforce CI/CD checks (lint, `pytest`, container vulnerability scan, smoke test) on every pull request before rolling out model updates via canary/blue-green deployments.

---

## 9. Demo Video

- **Demo Video (≤ 5 min):** `https://drive.google.com/drive/folders/1lIXhFxIkhd7zLjVxxCth4tPG8Typcud6?usp=sharing`
