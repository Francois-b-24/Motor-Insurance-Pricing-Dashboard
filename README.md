# 🏎️ Motor Insurance Pricing Dashboard

[![CI](https://github.com/Francois-b-24/Motor-Insurance-Pricing-Dashboard/actions/workflows/ci.yml/badge.svg)](https://github.com/Francois-b-24/Motor-Insurance-Pricing-Dashboard/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/badge/coverage-78%25-green)](#-tests--quality)

Live demo: **https://insuranalytics.streamlit.app/**

End-to-end pricing actuary toolkit built with Streamlit: portfolio analysis,
GLM frequency + severity modelling, XGBoost benchmark with SHAP, monitoring
and commercial pricing / elasticity.

![Portfolio overview](assets/screenshots/portfolio.png)

| GLM vs XGBoost | Pure premium |
|---|---|
| ![Model comparison](assets/screenshots/comparison.png) | ![Pure premium](assets/screenshots/pure-premium.png) |

## 📋 Pages

| Page | Description |
|------|-------------|
| 📊 Portfolio Overview | Exposure, frequency, risk heatmaps and segmentation |
| 🎯 GLM Pricing Model | Poisson GLM (log-exposure offset) + Gamma GLM, relativities, simulator with 95 % CI, pricing table export |
| 💰 Pure Premium | Frequency × Severity decomposition, severity distribution (VaR / TVaR) |
| 🤖 GLM vs XGBoost | Lift curves, double lift, SHAP interpretability |
| 📈 Model Monitoring | A/E ratios, PSI drift, segment-level monitoring |
| 💼 Commercial Pricing | Pricing waterfall, elasticity, competitive positioning, data quality |
| 📘 Methodology | Single source of truth for assumptions and simulated components |

## 🚀 Quick start

```bash
git clone https://github.com/Francois-b-24/Motor-Insurance-Pricing-Dashboard
cd Motor-Insurance-Pricing-Dashboard

make reproduce   # environment + data + trained models + MLflow run
make run         # launch the dashboard
```

`make reproduce` is the single command that takes a **fresh clone** to a fully
trained state. It runs three steps in order:

| Step | Command | What it does |
| --- | --- | --- |
| 1. Environment | `make install` | `uv sync --extra dev` — recreates `.venv` from `uv.lock` (exact pinned versions) and installs the project package |
| 2. Data | `make data` | `dvc pull` the freMTPL2 parquet files; falls back to `make snapshot` (re-download from OpenML) if the DVC remote has no blobs |
| 3. Training | `make train` | trains frequency + severity models, writes `artifacts/`, logs an MLflow run to `mlruns/` |

Requirements: [uv](https://docs.astral.sh/uv/) and Python 3.11 (uv installs the
interpreter itself if needed — the version is pinned in `.python-version`).

Step by step, if you prefer:

```bash
uv sync --extra dev                        # env from uv.lock
uv run dvc pull                            # or: uv run python scripts/snapshot_data.py
uv run python scripts/train_and_persist.py # train + persist + MLflow
uv run streamlit run app/streamlit_app.py
```

The dashboard loads trained models from `artifacts/` and only retrains when the
feature set or pipeline version changes — a **🔁 Retrain now** button in the
sidebar forces a rebuild on demand.

### 📦 Data versioning (DVC)

The freMTPL2 datasets are tracked by **DVC**, not Git: only the small
`data/raw/*.parquet.dvc` pointer files are committed. The default remote is a
local folder `.dvc-storage/` (an S3 remote lands in Phase 2).

```bash
dvc pull            # fetch the parquet files from the remote
dvc status          # check the working data against the pointers
make snapshot       # re-download from OpenML and refresh the snapshot
dvc add data/raw/freMTPL2freq.parquet && dvc push   # after refreshing data
```

### 📊 Experiment tracking (MLflow)

Every `make train` logs a nested run to the local `mlruns/` store:

```
pricing (parent)     aggregate pure-premium metrics (GLM vs XGBoost Gini, means)
├── frequency        Poisson GLM + XGBoost: params, Poisson deviance, pseudo-R²,
│                    dispersion, Gini/RMSE/MAE, both fitted models
└── severity         Gamma GLM (claims only): params, Gamma deviance, average
                     severity, claims-only Gini, fitted model
```

```bash
make compare-runs   # terminal table of recent pricing runs
make mlflow-ui      # browse runs at http://localhost:5000
make train MLFLOW_DISABLE=1   # or: uv run python scripts/train_and_persist.py --no-mlflow
```

### Docker

```bash
docker build -t motor-pricing-dashboard .
docker run --rm -p 8501:8501 motor-pricing-dashboard
```

## ⚙️ Configuration

* **Hyperparameters** — XGBoost params live in `configs/models.yaml`. They
  are loaded at training time so tuning runs can update the file without
  touching code.
* **Logging** — `LOG_LEVEL` env var (default `INFO`).
* **Sentry** — set `SENTRY_DSN` (env or `.streamlit/secrets.toml`) and
  install `sentry-sdk` to enable error reporting. The app runs without it.
* **Trained models** — persisted under `artifacts/`:
  * `results.joblib` (GLM + XGBoost + metrics + diagnostics)
  * `manifest.json` (pipeline version, feature hash, train timestamp)
  The app reuses these on boot. Any change to the feature set automatically
  invalidates the cache and triggers a retrain.
* **Streamlit config** — `.streamlit/config.toml` ships production-safe
  defaults (`showErrorDetails = false`, `enableXsrfProtection = true`,
  `gatherUsageStats = false`). Set
  `STREAMLIT_CLIENT_SHOWERRORDETAILS=true` for local debugging.

## 🧪 Tests & quality

```bash
make test      # pytest --cov=insuranalytics (≥ 60 % enforced)
make lint      # ruff + black --check
make type      # mypy
make security  # pip-audit + bandit
pre-commit install && pre-commit run -a
```

CI workflows live in `.github/workflows/` and run on the **same locked
environment** as local development (`uv sync --frozen`, which fails if
`uv.lock` drifts from `pyproject.toml`):
* `ci.yml` — lint, type-check, tests (≥ 60 % coverage) and Docker build
* `security.yml` — `pip-audit`, `bandit`, `gitleaks` (weekly + on PR)

### Dependency management (uv)

`pyproject.toml` + `uv.lock` are the source of truth. `requirements.txt` is
**autogenerated** from the lock (runtime deps, fully pinned) for environments
without uv — Streamlit Cloud and the Docker build.

```bash
make lock     # re-resolve uv.lock after editing pyproject.toml
make export   # regenerate requirements.txt from uv.lock
```

## 🏗️ Project structure

```
.
├── app/streamlit_app.py         # Streamlit entry point + routing
├── src/insuranalytics/          # Installable package
│   ├── config.py                # Colours, segment labels, CSS loader
│   ├── components.py            # Reusable Streamlit widgets
│   ├── data_loader.py           # OpenML / Parquet, cleaning, encoding
│   ├── models.py                # Frequency (Poisson GLM, XGBoost) + severity (Gamma GLM)
│   ├── pricing.py               # Pure premium = frequency × severity
│   ├── evaluation.py            # Gini, lift curves, GLM diagnostics
│   ├── persistence.py           # Artifact cache (manifest + joblib)
│   ├── tracking.py              # MLflow run logging
│   └── pages/                   # One module per page
├── assets/styles.css            # Externalised CSS
├── configs/models.yaml          # XGBoost hyperparameters
├── notebooks/                   # Exploratory work only
├── scripts/
│   ├── snapshot_data.py         # OpenML → Parquet snapshot + sha256
│   ├── train_and_persist.py     # Train, persist, log to MLflow
│   └── compare_runs.py          # Compare MLflow pricing runs
├── tests/                       # pytest suite (offline fixtures)
├── data/
│   ├── raw/*.parquet.dvc        # DVC pointers (payloads gitignored)
│   └── processed/
├── artifacts/                   # Trained models (gitignored)
├── mlruns/                      # MLflow tracking store (gitignored)
├── .dvc/ + .dvc-storage/        # DVC config + local remote (storage gitignored)
├── .github/workflows/           # CI + security (uv-based)
├── Dockerfile                   # Multi-stage, non-root, healthcheck
├── pyproject.toml + uv.lock     # Dependencies (source of truth) + lock
└── Makefile                     # reproduce / install / data / train / run / test
```

## 🔬 Modelling notes

* **Poisson GLM** fitted on `ClaimNb` with `offset = log(Exposure)` —
  the actuarial standard. XGBoost mirrors the offset via `base_margin`
  so predictions are directly comparable.
* **Gamma GLM** for severity is fitted on claims only and **evaluated**
  on the claims-only subset of the test set (avoids the inflation that
  occurs when scoring near-constant severities on non-claim policies).
* **Encoding** — categoricals are one-hot encoded with `drop_first=True`
  for the GLM (no perfect collinearity) and `drop_first=False` for
  XGBoost (explicit reference levels help tree splits).
* **Sub-sampling** — modeling pages use a 100 000-row sub-sample: **all**
  33 857 policies with a claim are retained, the others are drawn at random and
  reweighted so that predictions stay at portfolio level.

### Results

Portfolio after cleaning: 669 912 policies, 357 102 policy-years, 35 889 claims,
observed frequency 0.1005, average pure premium €125.

Test set (25 000 policies from the sub-sample, reweighted to the portfolio), reproducible with `make train`:

| Metric | GLM | XGBoost |
|---|---|---|
| Frequency — Gini | 0.244 | 0.344 |
| Frequency — RMSE | 0.666 | 0.660 |
| Pure premium — Gini | 0.262 | 0.335 |

The Gamma severity model ranks claims weakly (Gini 0.043 on claims only).

## ⚠️ Limitations & disclaimers

The freMTPL2 dataset does not expose transaction dates, competitor data
or quote/conversion logs. The following dashboard sections are
**simulated for illustration only**:

| Page | Component | Why simulated |
|------|-----------|---------------|
| Portfolio Overview | Monthly trend (2003-2005) | Months assigned at random |
| Model Monitoring | Monthly A/E and PSI | Months assigned at random over the test set; A/E ≈ 1 by construction |
| Commercial Pricing | Segment-level elasticity | Drawn from a uniform distribution |
| Commercial Pricing | Competitive landscape | Drawn from a uniform distribution around the in-house premium |

These are flagged with a warning banner in-app. See the **Methodology**
page for the full disclosure and the in-production equivalents.

**Calibration.** The modelling sub-sample over-represents policies with a claim
(34 % against 5 % of the portfolio). Each row is therefore weighted by the number
of policies it stands for, and the 27 % of claims with no recorded cost are included
in the cost per claim. Applied to the whole portfolio:

| Exposure-weighted mean | Observed | GLM | XGBoost |
|---|---|---|---|
| Claim frequency | 0.1005 | 0.1010 | 0.1032 |
| Pure premium | €124.9 | €126.7 | €129.3 |

XGBoost stays about 3 % above the observed level. These are portfolio averages:
individual premiums remain uncertain, mainly because severity is hard to predict.

## 👤 Author

**François Boussengui** — Actuarial Data Scientist.
Motor pricing, GLM, and ML for insurance.

## 📄 Licence

MIT.
