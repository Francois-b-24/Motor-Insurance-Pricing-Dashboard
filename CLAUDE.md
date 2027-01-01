# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Streamlit dashboard for motor-insurance pricing on the **freMTPL2** OpenML datasets (41214 freq + 41215 sev). Six analytical pages plus a Methodology page. The package is `insuranalytics` (importable, installed by `uv sync`); trained models live in `artifacts/` and are reused across reruns — the app must not retrain on boot.

## Commands

```bash
# from a fresh clone: env (uv.lock) -> data (DVC) -> train + MLflow run
make reproduce
make run                # streamlit run app/streamlit_app.py

# individual steps
make install            # uv sync --extra dev  (recreates .venv + editable package)
make data               # dvc pull, falls back to `make snapshot` (OpenML re-download)
make snapshot           # scripts/snapshot_data.py → data/raw/*.parquet (sha256 logged)
make train              # scripts/train_and_persist.py → artifacts/ + an MLflow run

make test               # pytest --cov=insuranalytics --cov-fail-under=60
make lint               # ruff check + black --check (src tests app scripts)
make format             # ruff --fix + black
make type               # mypy src
make security           # pip-audit + bandit

# dependencies — pyproject.toml + uv.lock are the source of truth
make lock               # re-resolve uv.lock after editing pyproject.toml
make export             # regenerate requirements.txt from uv.lock (DO NOT hand-edit it)

# experiments
make compare-runs       # terminal table of recent MLflow pricing runs
make mlflow-ui          # http://localhost:5000

# single test / single test fn
.venv/bin/pytest tests/test_models.py -v
.venv/bin/pytest tests/test_persistence.py::test_force_retrain_bypasses_cache -v

# Docker
make docker-build && make docker-run    # :8501, HEALTHCHECK on /_stcore/health
```

The venv is at `.venv/`; the `Makefile` hardcodes `.venv/bin/python`, so most commands work without activating it.

## Architecture

### Boot path
`app/streamlit_app.py` → `load_cached_data()` (`@st.cache_data`) → `get_cached_modeling_data()` (`@st.cache_data`) → `load_or_train_cached()` (`@st.cache_resource` wrapping `insuranalytics.persistence.load_or_train`).

`load_or_train` is the production-readiness keystone: it reads `artifacts/manifest.json` + `artifacts/results.joblib` and **only retrains when** the feature hash, n_features or `PIPELINE_VERSION` changes. The sidebar's **🔁 Retrain now** button calls `load_or_train_cached.clear()` and re-invokes with `force_retrain=True`.

Bump `insuranalytics.persistence.PIPELINE_VERSION` (currently `0.3.0`) whenever you change something `_feature_hash` cannot detect (metric semantics, returned keys, severity logic).

### Module split
`models.py` was deliberately split; keep the boundaries:
- **`models.py`** — model *fitting* only (`train_glm_frequency`, `train_glm_severity`, `train_xgboost`) plus the `run_models` orchestrator. It **re-exports** the moved symbols so `from insuranalytics.models import compute_metrics` still resolves — don't remove those re-exports.
- **`evaluation.py`** — pure metric/diagnostic functions (`gini_coefficient`, `compute_lift_curve`, `compute_metrics`, `compute_glm_diagnostics`, `compute_severity_analysis`). No fitting.
- **`pricing.py`** — `combine_pure_premium(freq, severity)`, the frequency × severity combination.
- **`tracking.py`** — all MLflow glue. `models.py` must stay MLflow-free so the app boots without it; the training script imports tracking lazily.

### Encoding split
`data_loader.get_modeling_data()` returns **two** one-hot matrices on purpose:
- `X_glm` with `drop_first=True` (no perfect collinearity for the GLM)
- `X_xgb` with `drop_first=False` (trees benefit from explicit reference levels)

Anything touching features must update both — `_feature_hash` keys off the sorted column names of both matrices.

### Modeling pipeline
- **Poisson GLM frequency** is fitted on `ClaimNb` with `offset = log(Exposure)`. `train_glm_frequency` divides predicted counts back by exposure to expose **per-policy frequency** — pages plot per-policy values, not expected counts.
- **XGBoost** mirrors the offset via `base_margin` so predictions are directly comparable to the GLM.
- **Gamma GLM severity** is fitted on claims only. `sev_metrics_claims_only` scores **only the claims-only subset** of the test set — evaluating severity on non-claim rows inflates Gini and is wrong.
- `run_models()` returns a single dict consumed by every page. Do not add/remove keys without updating page consumers and the manifest.

XGBoost hyperparams live in `configs/models.yaml` (loaded by `_load_xgb_params`). Update there, not in code.

### Page signatures
Pages live in `src/insuranalytics/pages/`. Signatures are minimal — keep them that way:
- `render(df)` — `portfolio`, `commercial`, `methodology`
- `render(df, results)` — `glm_model`, `pure_premium`, `monitoring`
- `render(results)` — `comparison`

Pages source everything from `results` (which carries `df_model`, `X_test`, `X_test_xgb`, predictions, metrics, lift curves, diagnostics, `sev_metrics_claims_only`). Don't add positional args — extend `results` instead.

### Path depth
Modules sit at `src/insuranalytics/`, so repo-root paths use `Path(__file__).resolve().parents[2]` (`config.py`, `data_loader.py`, `models.py`, `persistence.py`). Using `parents[1]` silently points inside `src/` and breaks `assets/`, `data/raw`, `configs/` at runtime.

### Data versioning (DVC)
The parquet payloads are DVC-tracked and gitignored; only `data/raw/*.parquet.dvc` pointers are committed. Default remote is the local folder `.dvc-storage/` (S3 lands in Phase 2). After refreshing data: `dvc add data/raw/<file>.parquet && dvc push`.

### Experiment tracking (MLflow)
`make train` logs a nested run to local `mlruns/` (gitignored):

```
pricing (parent)   aggregate pure-premium metrics (GLM vs XGB Gini, means)
├── frequency      Poisson deviance, pseudo-R², dispersion, Gini/RMSE/MAE + both models
└── severity       Gamma deviance, avg severity, claims-only Gini + the model
```

Disable with `--no-mlflow` or `MLFLOW_DISABLE=1`. XGBoost is logged via its underlying **Booster** — `mlflow.xgboost.log_model` on the sklearn wrapper raises `_estimator_type undefined`. `mlflow.*.log_model` takes `artifact_path` **positionally** in the pinned version.

### Methodology & simulated data
freMTPL2 has no transaction dates, quote logs or competitor data. These sections are **simulated** and must keep their `st.warning(...)` banner: monthly trend (`portfolio.py`), monthly A/E + PSI (`monitoring.py`), segment elasticity & competitive landscape (`commercial.py`). The `📘 Methodology` page is the single source of truth — link new disclaimers there.

### UI components
`kpi_card(title, value, *, tone, delta, delta_positive, sublabel, green=...)` renders the styled cards; `tone="blue|green|amber|red"` drives the gradient. `green=True` is kept for backwards compat and maps to `tone="green"`. All user-supplied text is HTML-escaped — preserve that.

CSS lives in `assets/styles.css`, loaded at import time by `config.py:_load_styles()`. Don't inline styles in `st.markdown`; extend the stylesheet.

### Tests
`tests/conftest.py` provides synthetic `raw_frame` + `clean_frame` fixtures that **mimic the freMTPL2 schema offline** — tests never hit OpenML.

`tests/test_persistence.py` monkeypatches `ARTIFACTS_DIR`/`MANIFEST_PATH`/`RESULTS_PATH` to `tmp_path` and stubs `run_models`. New persistence behaviour must be tested the same way.

Coverage is enforced at **≥ 60 %** on `insuranalytics`, excluding `pages/*`, `components.py`, `config.py` and `tracking.py` (UI and external-service glue). Current level ~78 %. Exclusions live in `[tool.coverage.run]` in `pyproject.toml`.

## Conventions specific to this repo

- **Targeted exceptions only** — never `except Exception`. Earlier broad catches hid real bugs; replacements use `urllib.error.URLError`, `PerfectSeparationError`, `ValueError`, `np.linalg.LinAlgError`, `OSError`, `EOFError`, etc.
- **RNG**: `np.random.default_rng(seed)` locally; global `np.random.seed()` is banned. RUF flags relapses.
- **Streamlit caching**: `@st.cache_data` for DataFrames, `@st.cache_resource` for the trained pipeline (un-pickleable). The wrong choice causes silent staleness.
- **SSL**: `os.environ.setdefault("SSL_CERT_FILE", certifi.where())` is the only TLS knob. Do not reintroduce `ssl._create_unverified_context`.
- **`.streamlit/config.toml`** ships production defaults (`showErrorDetails=false`, `enableXsrfProtection=true`). Toggle via env vars in dev (e.g. `STREAMLIT_CLIENT_SHOWERRORDETAILS=true`).
- **Ruff RUF001/2/3 are ignored** (intentional `×`, `–`, `ℹ` in actuarial UI). Other RUF rules are active.
- **Python target**: `>=3.11,<3.13` (pinned to 3.11 in `.python-version`). `datetime.UTC` is used (3.11+); `from __future__ import annotations` is the default header in new modules.
- **CI runs `uv sync --frozen`** — it fails if `uv.lock` drifts from `pyproject.toml`. Run `make lock` after changing dependencies, and `make export` to refresh `requirements.txt` (consumed by Streamlit Cloud and the Docker build).

## Things to check before declaring a change "done"

1. `make lint type test` all green.
2. If you changed `data_loader.get_modeling_data` or `models.run_models`'s return shape, bump `PIPELINE_VERSION` and verify a cold `load_or_train` invalidates and retrains.
3. If you added an `st.warning` for new simulated data, update `pages/methodology.py`.
4. UI changes: confirm card rendering via `tests/test_components.py` rather than eyeballing — the suite asserts on emitted HTML.
5. Dependency changes: `make lock && make export`, and commit both `uv.lock` and `requirements.txt`.
