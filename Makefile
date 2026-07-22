.PHONY: install snapshot train run test lint format type security docker-build docker-run clean

PYTHON ?= .venv/bin/python
PIP    ?= .venv/bin/pip

install:
	uv venv --python 3.11
	uv pip install -r requirements.txt
	uv pip install -e ".[dev]"

snapshot:
	$(PYTHON) scripts/snapshot_data.py

train:
	$(PYTHON) scripts/train_and_persist.py

run:
	$(PYTHON) -m streamlit run app/streamlit_app.py

test:
	$(PYTHON) -m pytest --cov=insuranalytics --cov-report=term-missing --cov-fail-under=60

lint:
	$(PYTHON) -m ruff check src tests app scripts
	$(PYTHON) -m black --check src tests app scripts

format:
	$(PYTHON) -m ruff check --fix src tests app scripts
	$(PYTHON) -m black src tests app scripts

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
