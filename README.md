# Expense Extractor

Turns bank and card **statement PDFs** and **transaction emails** into clean, categorized expense records,
with **each purchase counted once**. It runs entirely on your machine: a parser per statement layout, a
categorizer that learns from your history, a **local agent that investigates the rows the categorizer cannot
explain**, and a human sign-off screen before anything is written.

![The sign-off screen: one payment fills the page in the colour of its suggested category, next to the email that explains it](docs/images/spotlight.png)

> **All the data in this repository is synthetic.** The pipeline was built for one person's real statements,
> emails and expense history. None of that data, and no configuration derived from it, is here. The demo
> generates a fake bank, fake merchants and a fake history, then runs the real code on them. Scores on the
> real data are reported in [one section](#does-it-work-on-real-data), as totals only.

## Try it in two commands

Requirements: [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 for you) and `make`. No accounts,
API keys or network access are needed after setup.

```bash
make setup   # creates .venv with the locked dependencies
make demo    # runs the whole pipeline on the mock data, then opens http://127.0.0.1:5001/
```

The demo pushes two mock statements ([`demo/sample_data/`](demo/sample_data/README.md)) and nine emails
through every stage, prints a JSON summary, and starts the sign-off UI. The model's replies are recordings, so
you need no model; to watch the agent run live on Ollama, use `DEMO_AGENT_LIVE=1 make demo`.

| When nothing is left to decide | The synthetic benchmark | Mock card statement it parsed |
|---|---|---|
| ![June is sorted: the full list, ready to sign off](docs/images/sorted.png) | ![95 of 100 right with the agent, 22 with keyword rules](docs/images/results.png) | ![Mock card statement](docs/images/mock-card-statement.png) |

The screen shows only the payments that need you, one at a time, surest suggestion first. File each one, choose
another category, or leave it out. The strip at the bottom is the whole month: open any square to see why that
payment was sorted the way it was. Once nothing is left, look through the full list and sign off. That writes to
a *copy* of the database plus a CSV import file. You can also upload the sample PDFs yourself (the savings
statement's password is `demo1234`). `make demo-ui` reopens the UI later; `make test` runs the test suite.

## The problem

One purchase shows up in several places: as a line on the card statement, as a bank alert email, as an
order confirmation, sometimes as a resent confirmation too. Each comes in a different format, and the
statement line itself is cryptic (`ECOM SHOPSPHERE OLDTOWN 7781`). A naive importer counts the purchase
two or three times. Reconciling by hand takes an evening a month. This pipeline does the reconciliation and
leaves the person only the decisions it cannot make.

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
    ST --> R["sign-off UI<br/>a person approves"]
    A -->|suggestions| R
    R --> K["commit<br/>DB copy + CSV import"]
```

What makes it work:

- **The statement is the source of truth.** Emails enrich statement rows (merchant, items, order ID). They
  never create a row, so a purchase seen in three emails is still one expense. Paying the card bill from
  savings is recognised as a **transfer** on both statements, not as two expenses.
- **A parser per statement layout.** Real statements are not tidy tables: credits may be marked only by font
  colour, product names hide on page 4, summary boxes look like transactions. An issuer hook rebuilds lines
  from the PDF's characters, and can **reconcile its rows against the totals printed on the statement**, as the
  demo card hook does, so a misread row fails loudly instead of producing wrong numbers. Plain ruled tables go
  through a generic parser, which has no totals check. Password-protected statements are decrypted locally.
- **A categorizer with honest confidence.** The tiers run cheapest and most certain first: your own merchant
  aliases, regex rules, exact matches with your history, merchant tokens learned from it, then TF-IDF
  nearest neighbours. Each prediction gets a review tier: **A** (exact), **B** (likely), **C** (low
  confidence, defaulted to the parent category). Rows nobody can place, such as a cryptic person-to-person
  UPI payment, are flagged **unknown**, never guessed.
- **The LLM is the last resort, and fenced in.** Only descriptors no earlier tier can place reach it. It must
  answer with JSON matching a schema whose only field is an **enum of your categories** (local Ollama,
  `temperature: 0`, cached). Any other reply is rejected and the row stays unknown. No transaction data
  leaves the machine.
- **An agent for what is left.** A fixed pipeline cannot explain `UPI PAYEE 1187 TRANSFER`; that takes looking
  around. It takes the unknown and low-confidence rows, plus rows whose merchant you have filed in different ways
  before. The local model starts from what is already known about the row: receipts for the same amount, the
  closest past expenses, the brand behind a company's legal name. It then has three read-only tools (search past
  expenses, search emails, list nearby transactions), chooses its own searches, and ends with a suggestion or
  with "no suggestion". Past expenses means **decisions you made**: your categorized history, and rows you
  approved in the sign-off UI, which are searchable at once. Code, not the prompt, enforces the limits: every suggestion must **cite results its
  searches really returned**, it can only pick an existing category, and it changes nothing until you
  file the row. It is plain Python, no framework.
  ([How it works](docs/architecture.md#the-agent-for-uncertain-rows))
- **Evaluation came first.** The categorizer is scored on a sealed holdout split deterministically from the
  history; rules and memory may only come from the training side, and leakage is defined and guarded
  against. Gates: category accuracy ≥ 0.95, tier-A precision ≥ 0.99, match F1 ≥ 0.90. `make eval` fails
  when a gate fails.
- **A person signs off on everything.** Nothing is committed automatically. Commit writes into a copy of
  the expense app's SQLite backup, keeps its Core Data bookkeeping consistent, deduplicates on stable IDs
  and writes transfers as double entries. The original backup is opened read-only.

Details: [architecture](docs/architecture.md) · [sequence flows](docs/sequence.md) ·
[design contract](docs/design.md).

## What the demo shows

Numbers from `make demo` on the synthetic data (they show that the plumbing works, not real-world accuracy):

| | Result |
|---|---|
| Statement rows parsed | 25 from 2 PDFs (18 card, 7 savings); the card rows are reconciled against the printed totals |
| Emails | 9, of which 6 link to a statement row; 0 expenses were created from an email |
| Rows before review | 24 of 24 right (one more was already in the history and is shown as such): 18 categorized, 3 transfers routed, 3 flagged unknown for the person to tag |
| Agent, on the 4 rows left uncertain | 3 suggestions, all right: it finds the group-booking email behind `UPI PAYEE 1187 TRANSFER`, four days outside the matcher's window. Two are marked low confidence. For the fourth row it says it found nothing |
| Categorizer, sealed holdout (n = 30) | accuracy 1.00, tier-A precision 1.00 |
| Email matcher, hand-labelled pairs | precision 1.00, recall 0.80, F1 0.89 |

The matcher's one miss is a real quirk, left visible on purpose: an order confirmation and its resend share
an order ID, and order-ID dedup keeps the resent copy (email dates carry no time of day, so the tie breaks on
message ID). The labels name the original, so the link counts as a miss, and F1 sits just under its 0.90 gate.

Every tier appears in the demo: history and rules, a confirmed alias, merchant tokens, email-enriched
matches, an LLM placement (rolled up to its parent for review), an LLM reply outside the allowed
categories (rejected), card-bill and ATM transfers, and one purchase the owner had already logged by hand.

### What the agent adds, on synthetic demo data

> **Synthetic demo data, not a real-world score.** Both the training and the test expenses were invented to show
> what the agent is for. Real-data results are in the [next section](#does-it-work-on-real-data), and they are lower.

The demo's home page also shows a small benchmark ([`demo/benchmark/`](demo/benchmark/README.md)): 289 invented
expenses from January to May to learn from, and 100 from June to test on.

| Kind of test row | Rows | Categorizer alone | With the agent |
|---|---|---|---|
| A merchant from the history | 70 | 70 | 70 |
| A marketplace filed in different ways; the receipt decides | 11 | 3 | 11 |
| A new merchant; an email shows what was bought | 10 | 0 | 10 |
| A known payee under another name; past expenses explain it | 6 | 5 | 6 |
| Nothing explains it, so the agent should say so | 3 | 0 | 0 |
| **All** | **100** | **78%** | **97%** |

The most anyone could score is 97%, because three rows have no evidence on purpose. The agent's turns are a
recording of a live `qwen3.6` run. Live runs of slightly earlier versions scored 95% and 96%, and `gpt-oss:20b`, the
first model used, 94%. The first version of the data scored 93%; after that run, 25 training rows with an owner's note
were added, because nothing in the history showed how the owner files some marketplace purchases. The test rows did not
change. `make benchmark` repeats the scoring.

**From a few keyword rules.** The categorizer above already learns from the history, which is most of the work. With only
ten generic keyword rules in front of it, the agent does that learning itself, by searching:

| Before the agent | Alone | With the agent |
|---|---|---|
| Ten fixed keyword rules | 22% | **95%** |
| The full categorizer | 78% | **97%** |

## Does it work on real data?

It helps a lot, and it is still short of its target of 95%. These are the only real-data numbers in this repository:
scores against categories the owner had assigned by hand, with nothing else from that data. "With the agent" means every
suggestion accepted as is.

**Cross-validation.** 189 labelled rows in 5 folds; each fold is scored with its own rows removed from the history.
The final code ran twice.

| Rows scored | n | Categorizer alone | With the agent, two runs | Gain per fold, mean ± SD |
|---|---|---|---|---|
| All | 189 | 69% (131) | 85%, 84% (160, 159) | +14.9 ± 2.8 points |
| Without lines that say UPI | 180 | 70% (126) | 84%, 83% (151, 150) | +13.3 ± 4.0 points |
| Also without the card used for UPI payments | 145 | 75% (109) | 87%, 87% (126, 126) | +10.9 ± 4.7 points |

**Holdout.** 44 rows, scored once with the final code.

| Rows scored | n | Categorizer alone | With the agent |
|---|---|---|---|
| All | 44 | 70% (31) | 77% (34) |
| Also without the card used for UPI payments | 29 | 79% (23) | 86% (25) |

- **The folds are optimistic.** The agent was developed on them: its mistakes there were read and the general ones
  fixed. They are also split at random, so the history includes purchases made after the test rows.
- **The holdout is no longer untouched.** Earlier versions were scored on it several times, though nothing was tuned on
  its rows. With 44 rows, one row is more than 2 points.
- **There is a ceiling.** The rows that are still wrong mostly have no clue anywhere, such as a gift bought at a clothes
  shop, or were filed differently from the same purchase in another month. Picking the better of two models' answers on
  every row, with the labels in hand, would still reach only 91% without UPI payments.
- **Why UPI is shown separately:** a payment to a person rarely says what it was for, so its label often cannot be
  recovered from the data. The choice to separate it was made after seeing results, so all rows are reported too.
- **The agent's confidence is informative.** Over the two runs its suggestions were right 76 of 90 times at high
  confidence and 35 of 66 at medium or low. Treat a low one as a hint.
- **It rarely does harm.** Accepting everything broke 1 previously right row in one run and 1 in the other.

**From fixed keyword rules alone.** `CATEGORIZER=rules` switches off everything the categorizer learns from the history
(aliases, exact matches, merchant words, nearest neighbours) and leaves that to the agent. The keyword rules were not made
worse for this: they are the owner's own, and only ever covered a few merchants.

| Rows scored | n | Keyword rules alone | Keyword rules, then the agent, two runs |
|---|---|---|---|
| All | 189 | 13% (25) | 84%, 84% (159, 159) |
| Without lines that say UPI | 180 | 12% (22) | 83%, 83% (150, 150) |
| Also without the card used for UPI payments | 145 | 12% (17) | 88%, 89% (127, 129) |
| Holdout, all | 44 | 18% (8) | 77% (34) |

So the agent alone does about as well as five hand-built layers and the agent together. The layers still earn their place:
they are instant and always give the same answer, while the agent takes seconds per row. Compare the agent with the 69%
those layers reach without a model, not only with the 13%.

**Month by month, the way it would really be used.** Everything after June 2025 is hidden. The agent files July using only
what was known before July; then July's true labels join the history, and it files August, and so on to December. Here it
files every row itself, with no rules in front of it. The categorizer is retrained before each month.

| | Rows | Keyword rules | Categorizer, retrained monthly | Agent | Agent with a rulebook it keeps |
|---|---|---|---|---|---|
| July | 13 | 8% (1) | 85% (11) | 69% (9) | 69% (9) |
| August | 22 | 18% (4) | 55% (12) | 73% (16) | 73% (16) |
| September | 25 | 12% (3) | 60% (15) | 80% (20) | 76% (19) |
| October | 44 | 16% (7) | 59% (26) | 80% (35) | 77% (34) |
| November | 39 | 15% (6) | 64% (25) | 82% (32) | 79% (31) |
| December | 18 | 22% (4) | 61% (11) | 67% (12) | 67% (12) |
| **All** | **161** | **16% (25)** | **62% (100)** | **77% (124)** | **75% (121)** |

- **This is the number to expect in daily use**, and it is lower than the folds because the agent cannot look at later
  months. Without the card used for UPI payments (121 rows) it is 80% (97) for the agent, 67% (81) for the categorizer
  and 14% (17) for the keyword rules.
- **The rulebook.** A second model (the learner, `core/rulebook.py`) reads the past, writes rules such as "a line with
  *kestrel* is Movies", and revises them after each month. Code tests every rule on past rows before it is saved, and
  retires it when it stops holding. The agent gets the rules that match a line as evidence, and can leave notes about
  patterns it saw. It made no measurable difference: 75% against 77% without one. The agent already finds the same
  patterns by searching the history.
- **Free-text lessons made it worse.** When the learner could also write advice from the agent's mistakes, accuracy fell
  to 71% (115 of 161), because advice drawn from one odd row misfiled later ones. It is off by default.

**Patterns, cleaning and a second opinion.** Three later additions. The folds and the holdout
start from the keyword rules; month by month the agent files every row itself.

| Version | Month by month, 161 | Without UPI payments, 121 | Folds, 189 | Without UPI payments, 145 | Holdout, 44 |
|---|---|---|---|---|---|
| Agent as described above, two runs | 77%, 76% (124, 123) | 80%, 80% (97, 97) | 84%, 84% (159, 159) | 88%, 89% (127, 129) | 77% (34) |
| + nearly identical payments, repeated amounts, cleaned history | 75% (121) | 79% (95) | 86% (162) | 88% (128) | 77% (34) |
| + a rulebook of recurring patterns | 78% (125) | 83% (100) | not run | not run | 77% (34) |

**These differences are too small to count as progress.** They go in both directions, and the holdout did not move. Runs of
one version repeat almost exactly, so two equal scores are not two pieces of evidence. The holdout was scored once more for
this table.

- **Recurring patterns only.** The learner now needs at least four payments on three different days for a rule, and may use
  a set of amounts and working days. From the data before July it found a canteen that charges one of six set prices from
  Monday to Friday. Suggestions that cite a rule were right 56 times out of 60. But none of the rows that improved cites
  one: the agent already finds these patterns by searching.
- **Cleaning found little to clean.** Fewer than 10 of about 1,850 past rows contradict their neighbours. The noise is in
  the labels being predicted: 35 of the 189 fold rows belong to payees that were filed in different ways.
- **A decision model is weaker alone, but knows when it is right.** `tev1:4b` reads the first look once and gives each
  category a probability. Alone it gets 77% (146 of 189) of the fold rows and 65% (104 of 161) month by month. When it is at
  least 95% sure, it was right 96% of the time in both tests (111 of 116, and 74 of 77). So it is used for confidence, not
  to overrule the agent. `nimble:9b` was no better on the folds (146 of 189).
- **Fast classifiers do not replace the agent.** Each of these answers a row once, without searching. The last two columns
  use one as a first pass: it keeps the rows it is at least 95% sure of and the agent does the rest. That cut-off was
  fixed beforehand. The agent here has no rulebook.

  | Classifier | Folds, 189 | Month by month, 161 | Holdout, 44 | As a first pass, folds | As a first pass, months |
  |---|---|---|---|---|---|
  | None, the agent files every row it is asked about | 86% (162) | 75% (121) | 77% (34) | | |
  | Perplexity Decider Flash v1.3, 4B, not trained further | 79% (150) | 68% (109) | 73% (32) | 162, keeps 128 rows | 123, keeps 90 rows |
  | MiniLM, 22M parameters, fine-tuned on the past expenses | 75% (142) | 58% (93) | 73% (32) | 160, keeps 92 rows | 124, keeps 45 rows |
  | Logistic regression on words and letters | 73% (138) | 54% (87) | 70% (31) | 163, keeps 82 rows | 122, keeps 35 rows |

  A first pass changes the score by at most three rows, which is noise. What it saves is work: the regression costs nothing
  to run and spares the agent 43% of the fold rows and 22% month by month. Decider spares more, but on a Mac it runs on
  slow fallback code, at 5 to 6 seconds a row, so it saves no time here. The holdout was scored three more times for this
  table.
- **There is little to fine-tune on.** The history has 2,458 labelled expenses in 58 categories, and 25 of those have fewer
  than ten. The regression got 4 of the 14 fold rows right whose category had fewer than ten examples, against 76 of 100
  where it had at least fifty. More history helps, but less each time: a quarter, half, three quarters and all of it gave
  about 112, 125, 134 and 138 of 189.
- **Voting is not worth it.** The best vote of three models got 166 of 189 fold rows, against 164 for the best one alone,
  for three times the work. On 19 rows, all five models are wrong.

**Which model.** All ran on this computer (an M5 Pro with 48 GB), on the same folds and the same version of the agent,
slightly older than the final one.

| Model | All 189 | Without UPI payments, 145 | Typical time per row |
|---|---|---|---|
| `inkling-2-mini:26b`, low thinking | 87% (164) | 88% (128) | 5 s |
| `qwen3.6`, thinking off | 86% (163) | 90% (130) | 4 s |
| `muse-glimmer-1.5:30b`, low thinking | 85% (161) | 87% (126) | 18 s |
| `gemma4:26b`, thinking off | 82% (155) | 87% (126) | 2 s |
| `gpt-oss:20b`, low thinking, the earlier default | 80% (151) | 84% (122) | 11 s |

The first three are too close to call: 3 rows separate them, and repeated runs of one model have differed by as many.
`qwen3.6` is the default because it is fast and does best without UPI payments. `gpt-oss` shared the computer with other
tests, so its time is on the high side.

## Repository layout

```
connectors/   Gmail (OAuth read-only / IMAP / offline fixtures) and statement parsers (PDF hooks, generic table, CSV)
core/         ingest, extract, match, enrich, categorize (+ llm), agent, legal_names, memories, golden, transfer linking, stage, commit
eval/         run_eval.py: sealed-holdout categorizer eval, matcher eval, gates; run_agent_eval.py: the agent
web/          signoff_app.py (the server: upload, review, commit), spotlight.py (what each screen says), static/ (script,
              styles, typeface), review_app.py (batch review)
scripts/      autopilot (daily loop), Gmail auth, schema introspection, privacy guard
demo/         synthetic world (synth.py), statement PDF renderer (statements.py), demo runner, sample_data/,
              recorded agent turns (agent_replay.json, made by record_agent.py),
              synthetic agent benchmark (benchmark.py, benchmark/)
config/       examples/ only; real configs are git-ignored
tests/        pytest, synthetic data only
docs/         architecture, sequence flows, design contract
```

## Using it on your own data

The pipeline targets the [Money Manager](https://apps.apple.com/app/money-manager-expense-budget/id583718245)
app's SQLite backup, whose hand-categorized history is both the pattern memory and the answer key.

1. `cp .env.example .env`. For Gmail, create a Desktop OAuth client in Google Cloud and run `make auth`
   (scope `gmail.readonly`). IMAP with an app password is a fallback.
2. Copy the files you need from [`config/examples/`](config/examples/README.md) into `config/`: accounts and
   how to recognise their statements, rules, transfer rules, statement passwords.
3. Put the backup at `data/<name>.mmbak` (or set `MM_BACKUP`) and run `make introspect golden memory eval`.
4. Write an issuer hook for each statement layout you receive (see the docstring in
   `connectors/statements/pdf_parser.py`); ruled tables work without one.
5. Daily: `make autopilot`, then `make signoff` to review and commit.
6. For the agent, install [Ollama](https://ollama.com) and a model with tool calling
   (`ollama pull qwen3.6`, about 23 GB; `AGENT_MODEL` picks another). Then press **Let the agent look** on
   a payment, or run `make agent RUN=<id>`. `make agent-dev MODELS=a,b` compares models on your own training rows.
   `CATEGORIZER=rules` leaves everything but the fixed keyword rules to the agent. `make learn` writes or revises the
   rulebook, which is optional; `LEARNER_MODEL` picks its model. `make decision-model` prepares the
   optional second opinion.

## Privacy

- Inference is local: Ollama (LLM tier and agent), scikit-learn and rapidfuzz. Gmail access is read-only, enforced by Google.
- `data/`, real configs, `.env`, tokens and statement files are git-ignored.
- `scripts/check_private_data.py` runs as a pre-commit hook and blocks data files, secrets, card-like numbers,
  UPI IDs, phone numbers and personal email addresses. Synthetic files pass only if their hash is in
  `tests/fixtures/SYNTHETIC_MANIFEST.txt`. gitleaks runs as a second hook (`uvx pre-commit install`).

## Development

```bash
make test           # synthetic data only
make benchmark      # score the agent on the synthetic benchmark (recorded turns)
make demo-record    # re-record the demo's agent turns with a live local model
make samples        # regenerate tests/fixtures and demo/sample_data (byte-identical)
make privacy-check  # scan tracked files
```
