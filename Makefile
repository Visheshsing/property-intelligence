# Windows (Git Bash) uses venv/Scripts, Linux/macOS uses venv/bin.
PY := $(shell if [ -d venv/Scripts ]; then echo venv/Scripts/python; else echo venv/bin/python; fi)

install:
	$(PY) -m pip install -e ".[dev]"

pipeline:
	$(PY) -m dvc repro

app:
	$(PY) -m streamlit run streamlit_app/Home.py

api:
	$(PY) -m uvicorn api.main:app --reload

mlflow-ui:
	$(PY) -m mlflow ui --backend-store-uri sqlite:///mlflow.db

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check .

.PHONY: install pipeline app api mlflow-ui test lint
