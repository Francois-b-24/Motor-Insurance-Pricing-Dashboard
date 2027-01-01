.PHONY: install lock export snapshot data reproduce train compare-runs mlflow-ui run test lint format type security docker-build docker-run clean

PYTHON ?= .venv/bin/python
PIP    ?= .venv/bin/pip

# uv sync recreates .venv from uv.lock (deps + the editable project package),
# so `import insuranalytics` resolves without a separate install step.
install:
	uv sync --extra dev

# Re-resolve the dependency graph and refresh uv.lock after editing pyproject.
lock:
	uv lock

# Regenerate the pinned runtime requirements.txt from the lock (Streamlit Cloud
# / Docker consume this; the source of truth stays pyproject.toml + uv.lock).
export:
	uv export --no-dev --no-emit-project --format requirements-txt --no-hashes -o requirements.txt

snapshot:
	$(PYTHON) scripts/snapshot_data.py

# Fetch the DVC-tracked freMTPL2 parquet files. Falls back to re-downloading
# from OpenML when the DVC remote has no cached blobs (e.g. a fresh clone that
# never received .dvc-storage/).
data:
	$(PYTHON) -m dvc pull || $(MAKE) snapshot

train:
	$(PYTHON) scripts/train_and_persist.py

# ---------------------------------------------------------------------------
# One-shot reproduction from a fresh clone:
#   environment (uv.lock) -> data (DVC) -> training + MLflow run
# Steps are forced sequential: `data` and `train` need the venv `install`
# creates, so this must not be parallelised with `make -j`.
# ---------------------------------------------------------------------------
.NOTPARALLEL: reproduce
reproduce:
	$(MAKE) install
	$(MAKE) data
	$(MAKE) train
	@echo ""
	@echo "Reproduction complete."
	@echo "  artifacts/  -> results.joblib + manifest.json"
	@echo "  mlruns/     -> MLflow pricing run (make compare-runs / make mlflow-ui)"
	@echo "  make run    -> launch the dashboard"

# Compare logged MLflow pricing runs in the terminal.
compare-runs:
	$(PYTHON) scripts/compare_runs.py

# Launch the MLflow UI against the local tracking store (http://localhost:5000).
mlflow-ui:
	MLFLOW_ALLOW_FILE_STORE=true $(PYTHON) -m mlflow ui --backend-store-uri mlruns

run:
	$(PYTHON) -m streamlit run app/streamlit_app.py

test:
	$(PYTHON) -m pytest --cov=insuranalytics --cov-report=term-missing --cov-fail-under=60

lint:
	$(PYTHON) -m ruff check src tests app scripts app.py
	$(PYTHON) -m black --check src tests app scripts app.py

format:
	$(PYTHON) -m ruff check --fix src tests app scripts app.py
	$(PYTHON) -m black src tests app scripts app.py

type:
	$(PYTHON) -m mypy src

security:
	$(PYTHON) -m pip_audit -r requirements.txt
	$(PYTHON) -m bandit -r src -ll

docker-build:
	docker build -t motor-pricing-dashboard:dev .

docker-run:
	docker run --rm -p 8501:8501 motor-pricing-dashboard:dev

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov build dist *.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
