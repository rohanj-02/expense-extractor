# Expense Extractor
#
#   make setup      uv venv + locked dependencies (Python 3.12)
#   make demo       full pipeline on synthetic data, then the sign-off UI on http://127.0.0.1:5001/
#   make test       pytest (synthetic data only; no accounts, no network)
#
# Everything below `make test` is for running it on your own data (see README).

PY   := uv run --extra dev python
PORT ?= 5001
RUN_ARG = $(if $(RUN),--run $(RUN),)

.DEFAULT_GOAL := help
.PHONY: help setup demo demo-run demo-ui test samples privacy-check \
        auth introspect golden memory eval ingest extract match categorize stage commit \
        signoff review autopilot clean

help:
	@echo "Expense Extractor"
	@echo ""
	@echo "  make setup          install locked dependencies into .venv (uv)"
	@echo "  make demo           run the pipeline on the mock statements, open the UI (port $(PORT))"
	@echo "  make demo-run       the same, without the UI"
	@echo "  make demo-ui        reopen the UI on the last demo run"
	@echo "  make test           run the test suite"
	@echo ""
	@echo "  On your own data (configure config/ and .env first, see README):"
	@echo "  make auth           one-time Gmail consent (read-only scope)"
	@echo "  make golden memory  build the labelled history and the categorizer's memory"
	@echo "  make eval           score the categorizer on the sealed holdout (gates)"
	@echo "  make autopilot      daily loop: ingest → parse → match → categorize → stage"
	@echo "  make signoff        sign-off UI: review, approve, commit"
	@echo ""
	@echo "  make samples        regenerate tests/fixtures and demo/sample_data"
	@echo "  make privacy-check  scan tracked files for personal data and secrets"

setup:
	uv sync --extra dev

# --- Demo on synthetic data (no accounts, no network, recorded LLM replies) ---
demo:
	$(PY) -m demo.run_demo --fresh --serve --port $(PORT)

demo-run:
	$(PY) -m demo.run_demo --fresh

demo-ui:
	$(PY) -m demo.run_demo --serve-only --port $(PORT)

test:
	EXPENSE_FIXTURE_MODE=1 $(PY) -m pytest tests/ -q

samples:
	$(PY) -m demo.synth

privacy-check:
	$(PY) scripts/check_private_data.py $$(git ls-files)

# --- Your own data ---------------------------------------------------------
auth:
	$(PY) scripts/auth.py

introspect:
	$(PY) scripts/introspect_mm.py

# Labelled history: MM notes (core.golden) + statement↔MM pairs (core.statement_golden).
golden:
	$(PY) -m core.golden
	$(PY) -m core.statement_golden

memory: golden
	$(PY) -m core.memory
	$(PY) -m core.merchant_memory

eval: memory
	$(PY) eval/run_eval.py --gate

ingest:
	$(PY) -m core.ingest

extract:
	$(PY) -m core.extract $(RUN_ARG)

match:
	$(PY) -m core.match $(RUN_ARG)

categorize:
	$(PY) -m core.categorize $(RUN_ARG)

stage:
	$(PY) -m core.stage $(RUN_ARG)

commit:
	$(PY) -m core.commit $(RUN_ARG)

autopilot:
	$(PY) scripts/autopilot.py $(if $(NO_INGEST),--no-ingest,) $(if $(YEAR),--year $(YEAR),)

signoff:
	$(PY) -m web.signoff_app --port $(PORT) $(RUN_ARG)

review:
	$(PY) -m web.review_app --port $(or $(PORT),5000) $(RUN_ARG)

# Removes only generated files: the demo workspace and derived golden/memory/eval artifacts.
clean:
	rm -rf .demo data/golden data/cache
	rm -f data/memory.json data/merchant_memory.json eval/metrics.json eval/failures.jsonl
