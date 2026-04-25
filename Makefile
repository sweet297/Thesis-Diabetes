.PHONY: help install install-dev test lint format notebook clean ci reproduce

PY ?= python
PIP ?= pip

help:
	@echo "Targets:"
	@echo "  install              Install runtime dependencies"
	@echo "  install-dev          Editable install with dev tools"
	@echo "  test                 Run pytest"
	@echo "  lint                 Run ruff"
	@echo "  format               Auto-format with ruff"
	@echo "  notebook             Start Jupyter Lab"
	@echo "  ci                   Lint + test (what CI runs)"
	@echo "  reproduce            Run the full pipeline end-to-end (run_all.py)"
	@echo "  reproduce-quick      Faster reproduction with smaller search (for debugging)"
	@echo "  reproduce-notebooks  Execute the three notebooks in place"
	@echo "  clean                Remove caches and build artefacts"

install:
	$(PIP) install -r requirements.txt

install-dev:
	$(PIP) install -e ".[dev]"

test:
	$(PY) -m pytest tests/ -v

lint:
	$(PY) -m ruff check src/ tests/

format:
	$(PY) -m ruff format src/ tests/
	$(PY) -m ruff check --fix src/ tests/

notebook:
	$(PY) -m jupyter lab

ci: lint test

reproduce:
	@echo "Running full pipeline via run_all.py (requires Pima + NHANES in data/raw/)"
	$(PY) run_all.py
	@echo "Done. Figures in outputs/figures/, tables in outputs/results/."

reproduce-quick:
	@echo "Quick reproduction — reduced search + bootstrap, for debugging only"
	$(PY) run_all.py --quick

reproduce-notebooks:
	@echo "Executing all notebooks in place (takes longer than run_all.py)"
	$(PY) -m jupyter nbconvert --to notebook --execute \
		--ExecutePreprocessor.timeout=1800 \
		--inplace notebooks/01_pima_baseline.ipynb
	$(PY) -m jupyter nbconvert --to notebook --execute \
		--ExecutePreprocessor.timeout=1800 \
		--inplace notebooks/02_resampling_comparison_pima.ipynb
	$(PY) -m jupyter nbconvert --to notebook --execute \
		--ExecutePreprocessor.timeout=1800 \
		--inplace notebooks/03_replication_nhanes_and_fairness.ipynb

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
