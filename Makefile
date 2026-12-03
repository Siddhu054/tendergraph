PY ?= $(if $(wildcard .venv/Scripts/python.exe),.venv/Scripts/python.exe,$(if $(wildcard .venv/bin/python),.venv/bin/python,python))

.PHONY: setup up down ingest index build-graph test lint eval eval-smoke report serve fixtures

setup:
	python -m venv .venv
	$(PY) -m pip install -e ".[parsing,models,dev]"
up:
	docker compose up -d --build
down:
	docker compose down
ingest:
	$(PY) -m tendergraph.cli ingest data/raw
index:
	$(PY) -m tendergraph.cli index
build-graph:
	$(PY) -m tendergraph.cli build-graph
serve:
	$(PY) -m uvicorn tendergraph.api.main:app --reload
fixtures:
	$(PY) scripts/make_fixtures.py
test:
	$(PY) -m pytest
lint:
	$(PY) -m ruff check src tests scripts
	$(PY) -m mypy
eval:
	$(PY) -m tendergraph.cli eval
eval-smoke:
	$(PY) -m tendergraph.cli eval-smoke
report:
	$(PY) -m tendergraph.cli report
