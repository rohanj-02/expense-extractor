# Expense Extractor

Turns bank and card **statement PDFs** and **transaction emails** into clean, categorized expense records,
with **each purchase counted once**. It runs entirely on your machine: parsers that reconcile against the
statement's own totals, a categorizer that learns from your history, a local LLM as the last resort, and a
human sign-off screen before anything is written.

![Sign-off UI: every statement row with its category, confidence tier and the email that explains it](docs/images/review-card.png)

> **Everything in this repository is synthetic.** The pipeline was built for one person's real statements,
> emails and expense history. None of that data, and no configuration derived from it, is here. The demo
> generates a fake bank, fake merchants and a fake history, then runs the real code on them.

## Try it in two commands

Requirements: [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 for you) and `make`. No accounts,
API keys or network access are needed after setup.

```bash
make setup   # creates .venv with the locked dependencies
make demo    # runs the whole pipeline on the mock data, then opens http://127.0.0.1:5001/
```

The demo pushes two mock statements ([`demo/sample_data/`](demo/sample_data/README.md)) and eight emails
through every stage, prints a JSON summary, and starts the sign-off UI:

| Home: results and statements | Mock card statement it parsed |
|---|---|
| ![Demo home page](docs/images/home.png) | ![Mock card statement](docs/images/mock-card-statement.png) |

In the UI you can open a statement, change categories, approve or reject rows, and commit. Commit writes to
a *copy* of the database plus a CSV import file. You can also upload the sample PDFs yourself (the savings
statement's password is `demo1234`). `make demo-ui` reopens the UI later; `make test` runs the 103 tests.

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
    ST --> R["sign-off UI<br/>a person approves"]
    R --> K["commit<br/>DB copy + CSV import"]
```

What makes it work:

- **The statement is the source of truth.** Emails enrich statement rows (merchant, items, order ID). They
  never create a row, so a purchase seen in three emails is still one expense. Paying the card bill from
  savings is recognised as a **transfer** on both statements, not as two expenses.
- **Parsers that check themselves.** Real statements are not tidy tables: credits may be marked only by font
  colour, product names hide on page 4, summary boxes look like transactions. Each issuer hook rebuilds lines
  from the PDF's characters and then **reconciles its rows against the totals printed on the statement**, so
  a misread row fails loudly instead of producing wrong numbers. Password-protected statements are decrypted
  locally.
- **A categorizer with honest confidence.** The tiers run cheapest and most certain first: your own merchant
  aliases, regex rules, exact matches with your history, merchant tokens learned from it, then TF-IDF
  nearest neighbours. Each prediction gets a review tier: **A** (exact), **B** (likely), **C** (low
  confidence, defaulted to the parent category). Rows nobody can place, such as a cryptic person-to-person
  UPI payment, are flagged **unknown**, never guessed.
- **The LLM is the last resort, and fenced in.** Only descriptors no earlier tier can place reach it. It must
  answer with JSON matching a schema whose only field is an **enum of your categories** (local Ollama,
  `temperature: 0`, cached). Any other reply is rejected and the row stays unknown. No transaction data
  leaves the machine.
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
| Statement rows parsed | 25 from 2 PDFs (18 card, 7 savings), each reconciled against its stated totals |
| Emails | 8, of which 6 link to a statement row; 0 expenses were created from an email |
| Rows before review | 24 of 24 right (one more was already in the history and is shown as such): 18 categorized, 3 transfers routed, 3 flagged unknown for the person to tag |
| Categorizer, sealed holdout (n = 30) | accuracy 1.00, tier-A precision 1.00 |
| Email matcher, hand-labelled pairs | precision 1.00, recall 0.80, F1 0.89 |

The matcher's one miss is a real quirk, left visible on purpose: an order confirmation and its resend share
an order ID, and order-ID dedup keeps the resent copy (email dates carry no time of day, so the tie breaks on
message ID). The labels name the original, so the link counts as a miss, and F1 sits just under its 0.90 gate.

Every tier appears in the demo: history and rules, a confirmed alias, merchant tokens, email-enriched
matches, an LLM placement (rolled up to its parent for review), an LLM reply outside the allowed
categories (rejected), card-bill and ATM transfers, and one purchase the owner had already logged by hand.

## Repository layout

```
connectors/   Gmail (OAuth read-only / IMAP / offline fixtures) and statement parsers (PDF hooks, generic table, CSV)
core/         ingest, extract, match, enrich, categorize (+ llm), memories, golden, transfer linking, stage, commit
eval/         run_eval.py: sealed-holdout categorizer eval, matcher eval, gates
web/          signoff_app.py (upload + review + commit), review_app.py (batch review)
scripts/      autopilot (daily loop), Gmail auth, schema introspection, privacy guard
demo/         synthetic world (synth.py), statement PDF renderer (statements.py), demo runner, sample_data/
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

## Privacy

- Inference is local: Ollama, scikit-learn and rapidfuzz. Gmail access is read-only, enforced by Google.
- `data/`, real configs, `.env`, tokens and statement files are git-ignored.
- `scripts/check_private_data.py` runs as a pre-commit hook and blocks data files, secrets, card-like numbers,
  UPI IDs, phone numbers and personal email addresses. Synthetic files pass only if their hash is in
  `tests/fixtures/SYNTHETIC_MANIFEST.txt`. gitleaks runs as a second hook (`uvx pre-commit install`).

## Development

```bash
make test           # 103 tests, synthetic data only
make samples        # regenerate tests/fixtures and demo/sample_data (byte-identical)
make privacy-check  # scan tracked files
```
