.PHONY: install data-fetch data-verify data-fetch-dry data-prepare help

VENV ?= .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

help:
	@echo "Targets:"
	@echo "  make install          — venv + pip install -e ."
	@echo "  make data-fetch       — tải corpus PoC (configs/data/poc.yaml)"
	@echo "  make data-verify      — kiểm tra data/raw"
	@echo "  make data-prepare     — tokenize + encode spike"
	@echo "  make data-fetch-dry   — dry-run fetch"

install:
	python3 -m venv $(VENV)
	$(PIP) install -e .

data-fetch: install
	$(PY) -m spike_llm.cli data fetch --config configs/data/poc.yaml

data-fetch-dry: install
	$(PY) -m spike_llm.cli data fetch --config configs/data/poc.yaml --dry-run

data-verify: install
	$(PY) -m spike_llm.cli data verify

data-prepare: install
	$(PY) -m spike_llm.cli data prepare --migrate-raw

data-migrate: install
	$(PY) -m spike_llm.cli data migrate-raw

data-verify-all: install
	$(PY) -m spike_llm.cli data verify --stage all
