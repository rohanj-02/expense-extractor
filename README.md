# Expense Extractor

Turns bank and card statement PDFs and transaction emails into categorized expense records, counting each purchase once. Everything runs locally: issuer-specific statement parsers, a categorizer trained on your history, a local agent for ambiguous rows, and a sign-off UI before anything is written to the database.

![The sign-off screen: one payment fills the page in the colour of its suggested category, next to the email that explains it](docs/images/spotlight.png)

> All data in this repository is synthetic. Real-data evaluation results are in [Does it work on real data?](#does-it-work-on-real-data).

## Try it in two commands

Requirements: [uv](https://docs.astral.sh/uv/) (installs Python 3.12 automatically) and `make`. No accounts, API keys, or network access are required after setup.

```bash
make setup   # creates .venv with locked dependencies
make demo    # runs the pipeline on mock data and opens http://127.0.0.1:5001/
```

The demo runs two mock statements ([`demo/sample_data/`](demo/sample_data/README.md)) and nine emails through the full pipeline, prints a JSON summary, and starts the sign-off UI. Agent responses are replayed from recordings so no local model is required; set `DEMO_AGENT_LIVE=1 make demo` to run the agent live on Ollama.

| Review complete | Synthetic benchmark | Mock card statement |
|---|---|---|
| ![June is sorted: the full list, ready to sign off](docs/images/sorted.png) | ![95 of 100 right with the agent, 22 with keyword rules](docs/images/results.png) | ![Mock card statement](docs/images/mock-card-statement.png) |

The UI displays only rows that need manual review, one at a time, ordered by confidence. You can accept the suggestion, pick another category, or exclude the row. The bottom strip shows the full month and lets you inspect why any row was categorized the way it was. Signing off writes to a copy of the database and exports a CSV import file. You can also upload the sample PDFs manually (savings statement password: `demo1234`). Use `make demo-ui` to reopen the UI later, or `make test` to run the test suite.

## The problem

A single purchase often appears in multiple places—a card statement line, a bank alert email, an order confirmation, and sometimes a resent confirmation—each in a different format, with cryptic statement descriptors (`ECOM SHOPSPHERE OLDTOWN 7781`). Naive importers double-count purchases, and manual reconciliation is tedious. This pipeline reconciles those sources automatically and surfaces only the ambiguous rows for review.

## How it works

```mermaid
flowchart LR
    S["Statement PDFs / CSVs"] --> X
    G["Gmail, read-only"] --> I["ingest<br/>content-addressed cache"] --> X["extract<br/>issuer parsers + email signals"]
    X --> M["match + enrich<br/>emails attach to statement rows"]
    M --> C["categorize<br/>cascade of tiers"]
    H[("Expense history<br/>Money Manager backup")] --> L["golden + memory<br/>train / sealed holdout"]
    L --> C
    L --> E["eval + gates"]
    C --> ST["stage<br/>proposals for review"]
    ST -->|"uncertain rows"| A["agent<br/>searches history + emails,<br/>suggests with evidence"]
    ST --> R["sign-off UI<br/>manual approval"]
    A -->|suggestions| R
    R --> K["commit<br/>DB copy + CSV import"]
```

### Key design choices

- **Statements as the source of truth:** Emails only enrich existing statement rows with merchant names, line items, and order IDs; they never create new transactions. This avoids duplicates when a single purchase triggers multiple emails.
- **Issuer-specific PDF parsers:** Bank statements rarely follow clean table layouts—credits may be indicated only by font color, or summary boxes may resemble transactions. Custom issuer hooks reconstruct lines from raw PDF character coordinates and cross-check extracted rows against the statement's printed totals, throwing an error on a mismatch. Standard ruled tables fall back to a generic parser (without total reconciliation). Password-protected PDFs are decrypted locally.
- **Tiered categorization:** Transactions pass through a cascade ordered from deterministic to statistical: user-defined merchant aliases, regex rules, exact history matches, learned merchant tokens, and TF-IDF nearest neighbors. Predictions receive a review tier: **A** (exact), **B** (likely), or **C** (low confidence, defaulted to the parent category). Unrecognized entries like cryptic UPI transfers are marked `unknown`.
- **Constrained local LLM fallback:** Descriptors that fall through all earlier tiers go to a local Ollama model (`temperature: 0`, cached). Output is restricted to a JSON schema with a single enum field of your existing categories; invalid responses are discarded and the row stays `unknown`.
- **Investigation agent for uncertain rows:** Unknown, low-confidence, and historically inconsistent merchants are passed to a plain-Python agentic loop. Starting with basic context (same-amount receipts, closest past expenses, legal-to-brand name mappings), the local model uses three read-only tools—searching past expenses, searching emails, and listing nearby transactions—to propose a category or return nothing. Validation is enforced in code: suggestions must cite actual tool outputs and use an existing category. Rows approved in the sign-off UI become searchable immediately. ([Details](docs/architecture.md#the-agent-for-uncertain-rows))
- **Leakage-guarded evaluation:** The categorizer is evaluated against a deterministic holdout split of your history, with rules and memory built strictly from the training split. `make eval` enforces three gates: category accuracy ≥ 0.95, tier-A precision ≥ 0.99, and match F1 ≥ 0.90.
- **Manual sign-off before commit:** Nothing writes to the database automatically. Once approved, the commit step writes to a copy of the Money Manager SQLite backup (leaving the original read-only), maintains its Core Data metadata, deduplicates via stable IDs, and records transfers as double entries.

Further reading: [architecture](docs/architecture.md) · [sequence flows](docs/sequence.md) · [design contract](docs/design.md).

## What the demo shows

Output from `make demo` on synthetic data (verifies pipeline behavior, not real-world accuracy):

| Metric | Result |
|---|---|
| Statement rows parsed | 25 from 2 PDFs (18 card, 7 savings); card rows reconciled against printed totals |
| Emails | 9 total, 6 linked to a statement row, 0 standalone expenses created |
| Rows before review | 24/24 correct (1 additional row already in history): 18 categorized, 3 transfers routed, 3 flagged `unknown` |
| Agent (4 uncertain rows) | 3 suggestions, all correct (including linking a group-booking email to `UPI PAYEE 1187 TRANSFER` four days outside the matcher's window; 2 marked low confidence); 1 correctly returned no suggestion |
| Categorizer, sealed holdout (n = 30) | Accuracy 1.00, tier-A precision 1.00 |
| Email matcher, hand-labelled pairs | Precision 1.00, recall 0.80, F1 0.89 |

The matcher's single miss is intentional: an order confirmation and its resend share an order ID, and order-ID deduplication keeps the resent copy (email dates lack time-of-day, so ties break on message ID). Because the ground-truth labels reference the original, it counts as a miss and keeps F1 just below the 0.90 gate.

The demo exercises every tier: history and rules, a confirmed alias, merchant tokens, email-enriched matches, an LLM placement (rolled up to its parent for review), a rejected out-of-schema LLM reply, card-bill and ATM transfers, and a previously hand-logged purchase.

### Synthetic agent benchmark

> These numbers are from synthetic data designed to test agent capabilities. Real-data scores are lower and are reported in the [next section](#does-it-work-on-real-data).

The demo includes a small benchmark ([`demo/benchmark/`](demo/benchmark/README.md)): 289 synthetic expenses from January–May for history, and 100 from June for testing.

| Test row type | Rows | Categorizer alone | With agent |
|---|---|---|---|
| Known merchant from history | 70 | 70 | 70 |
| Multi-category marketplace (receipt decides) | 11 | 3 | 11 |
| New merchant (explained by email) | 10 | 0 | 10 |
| Known payee under another name | 6 | 5 | 6 |
| Unexplainable (should return no suggestion) | 3 | 0 | 0 |
| **All** | **100** | **78%** | **97%** |

The ceiling is 97% because three rows intentionally have no supporting evidence. Recorded turns are from a live `qwen3.6` run (earlier versions scored 95–96%; `gpt-oss:20b` scored 94%). After an initial 93% run, 25 training rows with owner notes were added to cover ambiguous marketplace categories; test rows were unchanged. Run `make benchmark` to reproduce.

**Agent with minimal rules:** Replacing the full history-learning categorizer with 10 generic keyword rules forces the agent to learn from history via search:

| Baseline before agent | Alone | With agent |
|---|---|---|
| 10 fixed keyword rules | 22% | **95%** |
| Full categorizer | 78% | **97%** |

## Does it work on real data?

The agent provides a significant lift over the categorizer alone. All numbers below are evaluated against hand-assigned categories on real personal data, assuming every agent suggestion is accepted as-is.

### Cross-validation (5 folds, n = 189)

Each fold is scored with its own rows removed from history. Final code was run twice.

| Subset | n | Categorizer alone | With agent (2 runs) | Gain per fold (mean ± SD) |
|---|---|---|---|---|
| All | 189 | 69% (131) | 85%, 84% (160, 159) | +14.9 ± 2.8 pts |
| Excluding UPI lines | 180 | 70% (126) | 84%, 83% (151, 150) | +13.3 ± 4.0 pts |
| Also excluding UPI-linked card | 145 | 75% (109) | 87%, 87% (126, 126) | +10.9 ± 4.7 pts |

### Holdout (n = 44)

Scored once with the final code.

| Subset | n | Categorizer alone | With agent |
|---|---|---|---|
| All | 44 | 70% (31) | 77% (34) |
| Excluding UPI-linked card | 29 | 79% (23) | 86% (25) |

**Caveats and observations:**
- **Optimistic folds:** The agent was developed by inspecting errors on these folds, and random splitting means history can include purchases made after the test rows.
- **Holdout reuse:** Earlier versions were scored on the holdout several times (without tuning on it). At n = 44, a single row shifts accuracy by >2%.
- **Label ceiling:** Remaining errors are mostly unrecoverable (e.g., a gift bought at a clothing store) or inconsistently labelled across months. An oracle picking the better of two models per row reaches only 91% without UPI payments.
- **UPI breakdown:** Peer-to-peer UPI payments rarely contain merchant context. The split was chosen post-hoc, so all-row numbers are always reported alongside it.
- **Confidence calibration:** Across both runs, high-confidence suggestions were right 76/90 times; medium/low confidence were right 35/66 times.
- **Low regression rate:** Accepting all suggestions overwrote only 1 previously correct row per run.

### Fixed keyword rules only

Setting `CATEGORIZER=rules` disables all history-based categorizer tiers, leaving only the user's original keyword rules in front of the agent.

| Subset | n | Keyword rules alone | Keyword rules + agent (2 runs) |
|---|---|---|---|
| All | 189 | 13% (25) | 84%, 84% (159, 159) |
| Excluding UPI lines | 180 | 12% (22) | 83%, 83% (150, 150) |
| Also excluding UPI-linked card | 145 | 12% (17) | 88%, 89% (127, 129) |
| Holdout, all | 44 | 18% (8) | 77% (34) |

The agent alone matches the five-layer categorizer + agent pipeline, though the deterministic layers remain useful because they are instant and repeatable while the agent takes seconds per row.

### Month-by-month simulation

To mirror real usage, everything after June 2025 is hidden. July is categorized using only pre-July history; July's true labels are then added before running August, and so on through December. The agent processes every row with no rules in front of it, while the categorizer is retrained monthly.

| Month | Rows | Keyword rules | Categorizer (retrained monthly) | Agent | Agent + rulebook |
|---|---|---|---|---|---|
| July | 13 | 8% (1) | 85% (11) | 69% (9) | 69% (9) |
| August | 22 | 18% (4) | 55% (12) | 73% (16) | 73% (16) |
| September | 25 | 12% (3) | 60% (15) | 80% (20) | 76% (19) |
| October | 44 | 16% (7) | 59% (26) | 80% (35) | 77% (34) |
| November | 39 | 15% (6) | 64% (25) | 82% (32) | 79% (31) |
| December | 18 | 22% (4) | 61% (11) | 67% (12) | 67% (12) |
| **All** | **161** | **16% (25)** | **62% (100)** | **77% (124)** | **75% (121)** |

- **Expected daily accuracy:** 77% overall (80% / 97 of 121 excluding the UPI-linked card, vs. 67% for the categorizer and 14% for keyword rules). Scores are lower than the folds because there is no future-month leakage.
- **Rulebook learner (`core/rulebook.py`):** A second model generates and revises rules monthly (e.g., `"kestrel" -> Movies`), validated against past rows before saving. It showed no measurable gain (75% vs. 77%) because the agent already surfaces the same patterns via search.
- **Free-text lessons:** Allowing the learner to write advice from past mistakes dropped accuracy to 71% (115/161) due to overfitting on edge cases. Disabled by default.

### Later experiments (patterns, cleaning, fast classifiers)

Folds and holdout start from keyword rules; month-by-month runs the agent on every row.

| Version | Month-by-month (161) | No UPI (121) | Folds (189) | No UPI (145) | Holdout (44) |
|---|---|---|---|---|---|
| Baseline agent (2 runs) | 77%, 76% (124, 123) | 80%, 80% (97, 97) | 84%, 84% (159, 159) | 88%, 89% (127, 129) | 77% (34) |
| + near-duplicate payments, repeated amounts, cleaned history | 75% (121) | 79% (95) | 86% (162) | 88% (128) | 77% (34) |
| + recurring-pattern rulebook | 78% (125) | 83% (100) | — | — | 77% (34) |

Differences are within noise and the holdout did not move (scored once more for this table).

- **Recurring-pattern rules:** Requiring ≥4 payments across ≥3 days (optionally with fixed amounts/weekdays) produced high-precision rules (56/60 correct when cited), such as a weekday canteen with six fixed prices. However, none of the improved rows actually cited a rule—the agent already found them via search.
- **History cleaning:** Fewer than 10 of ~1,850 historical rows contradicted their neighbors. Noise comes from inconsistent target labels: 35 of 189 fold rows belong to payees filed under multiple categories.
- **Decision model (`tev1:4b`):** Single-pass probability estimator. Scores 77% (146/189) on folds and 65% (104/161) month-by-month alone, but when ≥95% confident it is right 96% of the time (111/116 folds; 74/77 monthly). Used as a confidence signal rather than to overrule the agent. `nimble:9b` matched it on folds (146/189).
- **Fast classifiers as a first pass:** Single-pass classifiers (no search) used to short-circuit rows at ≥95% confidence before invoking the agent (no rulebook).

  | Classifier | Folds (189) | Monthly (161) | Holdout (44) | First-pass (folds) | First-pass (monthly) |
  |---|---|---|---|---|---|
  | None (agent on all rows) | 86% (162) | 75% (121) | 77% (34) | — | — |
  | Perplexity Decider Flash v1.3 (4B) | 79% (150) | 68% (109) | 73% (32) | 162 (keeps 128) | 123 (keeps 90) |
  | MiniLM (22M, fine-tuned) | 75% (142) | 58% (93) | 73% (32) | 160 (keeps 92) | 124 (keeps 45) |
  | Logistic regression | 73% (138) | 54% (87) | 70% (31) | 163 (keeps 82) | 122 (keeps 35) |

  First-pass filtering changes accuracy by ≤3 rows (noise) while cutting agent calls: logistic regression is essentially free and handles 43% of fold rows and 22% of monthly rows. Decider handles more rows but runs on a slow fallback path on Mac (5–6 s/row), offering no wall-clock speedup. (Holdout was scored three more times for this table.)
- **Data scarcity:** History contains 2,458 labelled expenses across 58 categories, 25 of which have fewer than 10 examples. Logistic regression got 4/14 right on categories with <10 examples vs. 76/100 on categories with ≥50. Scaling history (25%, 50%, 75%, 100%) yielded ~112, 125, 134, and 138 of 189.
- **Model ensembling:** Majority voting across three models reached 166/189 vs. 164 for the best single model at 3× the compute. All five models miss the same 19 rows.

### Model comparison

Run on an Apple M5 Pro (48 GB) on the same folds using a slightly earlier version of the agent.

| Model | All (189) | No UPI (145) | Typical time / row |
|---|---|---|---|
| `inkling-2-mini:26b` (low thinking) | 87% (164) | 88% (128) | 5 s |
| `qwen3.6` (thinking off) | 86% (163) | 90% (130) | 4 s |
| `muse-glimmer-1.5:30b` (low thinking) | 85% (161) | 87% (126) | 18 s |
| `gemma4:26b` (thinking off) | 82% (155) | 87% (126) | 2 s |
| `gpt-oss:20b` (low thinking, prior default) | 80% (151) | 84% (122) | 11 s |

The top three are within 3 rows of each other (within run-to-run variance). `qwen3.6` is the default for speed and non-UPI accuracy.

## Repository layout

```text
connectors/   Gmail (OAuth read-only / IMAP / offline fixtures) and statement parsers (PDF hooks, generic table, CSV)
core/         ingest, extract, match, enrich, categorize (+ llm), agent, legal_names, memories, golden, transfer linking, stage, commit
eval/         run_eval.py (sealed-holdout categorizer & matcher eval, gates), run_agent_eval.py
web/          signoff_app.py (upload, review, commit), spotlight.py, static/, review_app.py (batch review)
scripts/      autopilot (daily loop), Gmail auth, schema introspection, privacy guard
demo/         synthetic data generator (synth.py), PDF renderer (statements.py), demo runner, sample_data/,
              recorded agent turns (agent_replay.json), synthetic benchmark (benchmark.py, benchmark/)
config/       examples/ only; real configs are git-ignored
tests/        pytest suite (synthetic data only)
docs/         architecture, sequence flows, design contract
```

## Using it on your own data

Targets the [Money Manager](https://apps.apple.com/app/money-manager-expense-budget/id583718245) SQLite backup, using its hand-categorized history as both pattern memory and ground truth.

1. Run `cp .env.example .env`. For Gmail, create a Desktop OAuth client in Google Cloud and run `make auth` (`gmail.readonly` scope). IMAP with an app password is supported as a fallback.
2. Copy templates from [`config/examples/`](config/examples/README.md) into `config/` (accounts, statement matchers, rules, transfer rules, PDF passwords).
3. Place your backup at `data/<name>.mmbak` (or set `MM_BACKUP`) and run `make introspect golden memory eval`.
4. Add an issuer hook for each statement layout (see the docstring in `connectors/statements/pdf_parser.py`); standard ruled tables work out of the box.
5. Daily workflow: run `make autopilot`, then `make signoff` to review and commit.
6. For the agent, install [Ollama](https://ollama.com) and pull a tool-calling model (`ollama pull qwen3.6`, ~23 GB; override via `AGENT_MODEL`). Trigger it from the UI (**Let the agent look**) or via `make agent RUN=<id>`.
   - `make agent-dev MODELS=a,b` compares models on your training rows.
   - `CATEGORIZER=rules` restricts the categorizer to fixed keyword rules.
   - `make learn` generates/updates the optional rulebook (`LEARNER_MODEL`).
   - `make decision-model` prepares the optional confidence model.

## Privacy

- All inference is local (Ollama, scikit-learn, rapidfuzz). Gmail access is read-only.
- `data/`, real configs, `.env`, tokens, and statement files are git-ignored.
- `scripts/check_private_data.py` runs as a pre-commit hook to block data files, secrets, card numbers, UPI IDs, phone numbers, and personal emails. Synthetic files pass only if their hash is listed in `tests/fixtures/SYNTHETIC_MANIFEST.txt`. `gitleaks` runs as a second hook (`uvx pre-commit install`).

## Development

```bash
make test           # run tests (synthetic data only)
make benchmark      # score agent on synthetic benchmark (recorded turns)
make demo-record    # re-record demo agent turns with a live local model
make samples        # regenerate tests/fixtures and demo/sample_data (byte-identical)
make privacy-check  # scan tracked files for private data
```
