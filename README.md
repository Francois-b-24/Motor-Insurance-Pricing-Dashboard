# 🏎️ Motor Insurance Pricing Dashboard

[![CI](https://github.com/Francois-b-24/Motor-Insurance-Pricing-Dashboard/actions/workflows/ci.yml/badge.svg)](https://github.com/Francois-b-24/Motor-Insurance-Pricing-Dashboard/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/badge/coverage-73%25-green)](#-tests--quality)

Live demo: **https://insuranalytics.streamlit.app/**

End-to-end pricing actuary toolkit built with Streamlit: portfolio analysis,
GLM frequency + severity modelling, XGBoost benchmark with SHAP, monitoring
and commercial pricing / elasticity.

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

# With make (one-shot)
make install snapshot train run

# Or step by step
uv venv --python 3.11
uv pip install -r requirements.txt
python scripts/snapshot_data.py      # OpenML → data/raw/*.parquet
python scripts/train_and_persist.py  # Train and persist to artifacts/
streamlit run app.py
```

The first run without a snapshot downloads ~50 MB from OpenML. Subsequent
runs read `data/raw/*.parquet` (fast, offline). The dashboard loads trained
models from `artifacts/` and only retrains when the feature set or pipeline
version changes — a **🔁 Retrain now** button in the sidebar forces a
rebuild on demand.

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
pytest --cov=src --cov-report=term-missing   # tests
ruff check src tests                          # lint
black --check src tests                       # format
mypy src                                      # types
bandit -r src                                 # security
pip-audit -r requirements.txt                 # CVE check
pre-commit install && pre-commit run -a       # one-shot pre-commit
```

CI workflows live in `.github/workflows/`:
* `ci.yml` — lint, type-check, tests (≥ 60 % coverage) and Docker build
* `security.yml` — `pip-audit`, `bandit`, `gitleaks` (weekly + on PR)

## 🏗️ Project structure

```
.
├── app.py                       # Streamlit entry point + routing
├── src/
│   ├── config.py                # Colours, segment labels, CSS loader
│   ├── components.py            # Reusable Streamlit widgets
│   ├── data_loader.py           # OpenML / Parquet, cleaning, encoding
│   ├── models.py                # GLM + XGBoost training, metrics, diagnostics
│   └── pages/                   # One module per page
├── assets/styles.css            # Externalised CSS
├── configs/models.yaml          # XGBoost hyperparameters
├── scripts/
│   ├── snapshot_data.py         # OpenML → Parquet snapshot + sha256
│   └── train_and_persist.py     # Train and joblib-dump models
├── tests/                       # pytest suite (offline)
├── artifacts/                   # Trained models (gitignored)
├── data/raw/                    # Data snapshots (gitignored)
├── .github/workflows/           # CI + security
├── Dockerfile                   # Multi-stage, non-root, healthcheck
└── pyproject.toml               # Dependencies + tooling configuration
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
* **Sub-sampling** — modeling pages use a 100 000-row stratified
  sub-sample; **all** claim rows are retained.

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

## 👤 Author

**François Boussengui** — Actuarial Data Scientist.
Motor pricing, GLM, and ML for insurance.

## 📄 Licence

MIT.
