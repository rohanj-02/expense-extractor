# Expense Extractor
#
#   make setup      uv venv + locked dependencies (Python 3.12)
#   make demo       full pipeline on synthetic data, then the sign-off UI on http://127.0.0.1:5001/
#   make test       pytest (synthetic data only; no accounts, no network)
#
# Everything below `make test` is for running it on your own data (see README).

PY   := uv run --extra dev python
# Targets that run on your own data also read .env (variables you already exported win).
OWN  := uv run $(if $(wildcard .env),--env-file .env,) --extra dev python
PORT ?= 5001
RUN_ARG = $(if $(RUN),--run $(RUN),)

.DEFAULT_GOAL := help
.PHONY: help setup demo demo-run demo-ui demo-record benchmark benchmark-live test agent learn decision-model agent-dev agent-eval samples privacy-check \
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
	@echo "  make agent RUN=id   let the local agent investigate a run's uncertain rows"
	@echo "  make learn          write or revise the agent's rulebook from what you signed off"
	@echo "  make decision-model prepare the optional second opinion (4.4 GB download)"
	@echo "  make agent-dev      compare agent models on folds of your training rows (MODELS=a,b)"
	@echo "  make agent-eval     score the agent once on the sealed holdout"
	@echo ""
	@echo "  make demo-record    re-record the demo's agent turns with a live local model"
	@echo "  make benchmark      score the agent on the synthetic benchmark (recorded turns)"
	@echo "  make benchmark-live the same with your local model, recording its turns"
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

demo-record:
	$(PY) -m demo.record_agent

# Synthetic agent benchmark (demo/benchmark/): invented data, not real-world accuracy.
benchmark:
	$(PY) -m demo.benchmark --score
	$(PY) -m demo.benchmark --score --first

benchmark-live:
	$(PY) -m demo.benchmark --score --live
	$(PY) -m demo.benchmark --score --live --first

test:
	EXPENSE_FIXTURE_MODE=1 $(PY) -m pytest tests/ -q

samples:
	$(PY) -m demo.synth

privacy-check:
	$(PY) scripts/check_private_data.py $$(git ls-files)

# --- Your own data ---------------------------------------------------------
auth:
	$(OWN) scripts/auth.py

introspect:
	$(OWN) scripts/introspect_mm.py

# Labelled history: MM notes (core.golden) + statement↔MM pairs (core.statement_golden).
golden:
	$(OWN) -m core.golden
	$(OWN) -m core.statement_golden

memory: golden
	$(OWN) -m core.memory
	$(OWN) -m core.merchant_memory

eval: memory
	$(OWN) eval/run_eval.py --gate

ingest:
	$(OWN) -m core.ingest

extract:
	$(OWN) -m core.extract $(RUN_ARG)

match:
	$(OWN) -m core.match $(RUN_ARG)

categorize:
	$(OWN) -m core.categorize $(RUN_ARG)

stage:
	$(OWN) -m core.stage $(RUN_ARG)

commit:
	$(OWN) -m core.commit $(RUN_ARG)

autopilot:
	$(OWN) scripts/autopilot.py $(if $(NO_INGEST),--no-ingest,) $(if $(YEAR),--year $(YEAR),)

# The agent for uncertain rows. Needs Ollama and a tool-calling model (AGENT_MODEL).
agent:
	$(OWN) -m core.agent $(RUN_ARG)

# The learner writes rules for the agent (core/rulebook.py). Run it after signing off a statement.
learn:
	$(OWN) -m core.rulebook

# An optional second opinion with real probabilities (core/decide.py). The model is a 4.4 GB download; Ollama's
# default limit of 2,048 tokens is too short for the evidence, so this makes a copy with a longer one.
decision-model:
	ollama pull tev1:4b
	printf 'FROM tev1:4b\nPARAMETER num_ctx 8192\n' > .decision-model.tmp
	ollama create tev1-8k -f .decision-model.tmp; rm -f .decision-model.tmp
	@echo "Now run: DECISION_MODEL=tev1-8k make agent"

agent-dev:
	$(OWN) eval/run_agent_eval.py --dev $(if $(MODELS),--model $(MODELS),)

agent-eval:
	$(OWN) eval/run_agent_eval.py

signoff:
	$(OWN) -m web.signoff_app --port $(PORT) $(RUN_ARG)

review:
	$(OWN) -m web.review_app --port $(or $(PORT),5000) $(RUN_ARG)

# Removes only generated files: the demo workspace and derived golden/memory/eval artifacts.
clean:
	rm -rf .demo data/golden data/cache
	rm -f data/memory.json data/merchant_memory.json eval/metrics.json eval/failures.jsonl
