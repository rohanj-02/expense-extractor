# Architecture

## Goals

1. **Every real transaction exactly once.** The bank or card statement is the authoritative list; nothing
   else may add or drop a row.
2. **Explain each row.** Attach the email that says what a cryptic statement line was, and say why a
   category was chosen and how sure the system is.
3. **Never write a guess silently.** A person approves every row before commit; rows nobody can place are
   flagged, not guessed.
4. **Local and private.** No cloud API sees transaction data. Gmail access is read-only.
5. **Reproducible.** Same inputs, same outputs, byte for byte, so evaluation numbers mean something.

## System context

```mermaid
flowchart LR
    subgraph inputs["Inputs (read-only)"]
        GM["Gmail<br/>gmail.readonly"]
        PDF["Statement PDFs / CSVs<br/>e-mailed or dropped in a folder"]
        MM[("Money Manager backup<br/>.mmbak, SQLite")]
    end
    subgraph local["Your machine"]
        P["Expense Extractor<br/>pipeline + sign-off UI"]
        OL["Ollama<br/>optional local LLM"]
    end
    subgraph outputs["Outputs"]
        COPY[("Copy of the backup<br/>with approved rows")]
        CSV["CSV import file"]
    end
    GM --> P
    PDF --> P
    MM --> P
    P <--> OL
    P --> COPY
    P --> CSV
    U(("You")) <-->|"review, approve, commit<br/>http://127.0.0.1"| P
```

The original backup is opened read-only; commit always writes to a copy in the run directory.

## Components

```mermaid
flowchart TB
    subgraph connectors["connectors/"]
        GMAIL["gmail.py<br/>OAuth / IMAP / fixture backends"]
        PDFP["statements/pdf_parser.py<br/>issuer hooks + generic table parser"]
        CSVP["statements/csv_parser.py<br/>column map from accounts config"]
    end
    subgraph ingest_extract["ingest and extract"]
        ING["core/ingest.py<br/>content-addressed raw cache"]
        EXT["core/extract.py<br/>decrypt, resolve account, parse;<br/>email signals: amounts, order ID, items"]
        ACC["core/accounts.py + secrets.py<br/>statement → account; PDF passwords"]
    end
    subgraph linking["linking"]
        MATCH["core/match.py<br/>statement row ↔ N emails (batch, eval)"]
        ENR["core/enrich.py<br/>best email per row, bank-alert parsing,<br/>card-bill transfer detection"]
        XFER["core/transfer_link.py<br/>transfer routing, out/in leg pairing"]
    end
    subgraph learning["learning and evaluation"]
        GOLD["core/golden.py + statement_golden.py<br/>labelled history, train / sealed holdout"]
        MEM["core/memory.py + merchant_memory.py<br/>exact memory, merchant tokens"]
        CAT["core/categorize.py + llm.py<br/>tier cascade, schema-constrained LLM"]
        EVAL["eval/run_eval.py<br/>metrics + gates"]
    end
    subgraph signoff["staging and sign-off"]
        PIPE["core/pipeline.py<br/>one statement → staged rows"]
        STAGE["core/stage.py<br/>review records, tier-C roll-up, unknowns"]
        UI["web/signoff_app.py<br/>stdlib http.server on 127.0.0.1"]
        COMMIT["core/commit.py<br/>DB copy + CSV, dedup, double entry"]
    end
    AUTO["scripts/autopilot.py<br/>daily loop"]

    GMAIL --> ING --> EXT
    PDFP --> EXT
    CSVP --> EXT
    ACC --> EXT
    EXT --> MATCH
    EXT --> PIPE
    ENR --> PIPE
    XFER --> PIPE
    GOLD --> MEM --> CAT
    GOLD --> EVAL
    CAT --> EVAL
    CAT --> PIPE
    MATCH --> EVAL
    PIPE --> STAGE --> UI --> COMMIT
    AUTO --> ING
    AUTO --> PIPE
```

Two orchestrations share these components:

| Entry point | Used for | Path |
|---|---|---|
| `core/pipeline.py` | the sign-off UI (one uploaded statement), `scripts/autopilot.py` (daily), the demo | parse → tag rows already in the history → enrich with emails → transfer routing or categorize → stage |
| stage CLIs (`python -m core.<stage>`) | step-by-step runs and evaluation | ingest → extract → match → categorize → stage → commit |

## The categorizer cascade

The first tier that is confident wins. Earlier tiers are cheaper and more certain.

```mermaid
flowchart LR
    D["statement descriptor<br/>(+ email merchant, if linked)"] --> T0
    T0{"merchant alias<br/>you confirmed"} -->|miss| T1{"regex rule"}
    T1 -->|miss| T2{"exact memory<br/>(history)"}
    T2 -->|miss| T3{"category-name<br/>alias"}
    T3 -->|miss| T4{"merchant token<br/>learned from history"}
    T4 -->|miss| T5{"kNN<br/>TF-IDF char n-grams"}
    T5 -->|"miss or below 0.40"| T6{"LLM<br/>enum-constrained JSON"}
    T6 -->|"reply outside the enum"| U["unknown: tag at sign-off"]
    T0 & T1 & T2 & T3 & T4 & T5 & T6 -->|hit| R["category + tier + confidence + rationale"]
```

| Review tier | When | In the UI |
|---|---|---|
| **A** | exact memory or a confirmed alias | can be bulk-approved ("Approve new Tier-A") |
| **B** | rules, merchant tokens, kNN ≥ 0.70 similarity | the leaf category is proposed |
| **C** | low-confidence kNN, LLM placements | the **parent** category is proposed; you narrow it |
| unknown | nothing confident, or the LLM reply was rejected | blank picker, highlighted; cannot be committed until tagged |

Transfers (card bill payments, ATM withdrawals, investments) are routed before categorization by
`config/transfer_rules.yaml` plus card-tail detection, and are committed as two linked rows.

## Data artifacts

Every stage reads files and writes files; there is no shared mutable state.

| Stage | Writes |
|---|---|
| ingest | `data/raw/emails/<sha1>.json`, `data/raw/attachments/…`, `data/raw/index.json` |
| golden | `data/golden/train.jsonl`, `data/golden/combined_train.jsonl`, `eval/statement_holdout.jsonl` |
| memory | `data/memory.json`, `data/merchant_memory.json` |
| extract | `data/runs/<run>/statement_tx.jsonl`, `email_signals.jsonl` |
| match | `data/runs/<run>/matches.jsonl` |
| categorize / pipeline | `data/runs/<run>/proposals.jsonl`, `report.json` |
| stage | `data/runs/<run>/staged.jsonl`, `staged.mmbak` (working copy), `staged_review.csv` |
| sign-off | `data/runs/<run>/decisions.json` |
| commit | rows inserted into `staged.mmbak`, `mm_import_<date>.csv` |
| eval | `eval/metrics.json`, `eval/failures.jsonl` |

## Key decisions and trade-offs

| Decision | Why | Cost |
|---|---|---|
| Statements are the source of truth; emails only enrich | Emails are duplicated, resent, or are newsletters with prices in them; statements are complete | A purchase with no statement yet (pending) waits for the statement |
| One parser hook per statement layout, with totals reconciliation | Generic table extraction silently mis-reads real statements | A new bank needs ~50 lines of code |
| Statement ↔ account by product title or own account number, never card tail | Statements mention each other's cards (an autopay line names the card), so tails are ambiguous | The accounts config needs one distinctive string per account |
| Cascade instead of one model | Cheap, explainable, near-certain tiers handle most rows; uncertainty is visible | More moving parts than one classifier |
| LLM only for novelty, enum-constrained, local | Keeps data private and makes free-text hallucinated categories impossible | Needs Ollama for that tier; off by default in the daily loop |
| Eval set built from statement ↔ history pairs | Production input is the cryptic bank descriptor, not the note typed into the app | Needs statements for months already in the history |
| Commit into a copy + CSV | The original backup can never be corrupted | Importing the copy back into the app is a manual step |
| stdlib `http.server` UI | Zero dependencies, binds to 127.0.0.1 only | Single user, no auth: local use only |

## Extension points

- **A new statement layout:** add a hook to `ISSUER_HOOKS` in `connectors/statements/pdf_parser.py`.
- **A new email source:** emails flow through `core/extract.py` (signals) and `core/enrich.py` (alerts,
  transfers); both are pattern-based, not sender-specific.
- **A different LLM:** implement the small `LLMBackend` protocol in `core/llm.py`.
- **Another expense app:** the target is isolated in `core/golden.py` (read history), `core/stage.py` and
  `core/commit.py` (write rows).
