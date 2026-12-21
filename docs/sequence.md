# Sequence flows

Four flows cover the system: the demo run, a statement uploaded in the sign-off UI, sign-off and commit,
and the life of one purchase across a statement and three emails.

## 1. `make demo`

`demo/run_demo.py` copies the code into a throwaway workspace (`.demo/`), so every stage's project root is
that workspace and the repository's own `data/` is never touched. Gmail runs in fixture mode and the LLM
replays recorded replies, so nothing needs an account or the network.

```mermaid
sequenceDiagram
    autonumber
    actor Dev as You
    participant Demo as demo/run_demo.py
    participant Synth as demo/synth.py
    participant WS as .demo/ workspace
    participant Stages as stage CLIs
    participant Pipe as core.pipeline
    participant UI as web/signoff_app.py

    Dev->>Demo: make demo
    Demo->>WS: copy core/, connectors/, web/, eval/, demo/
    Demo->>Synth: build_world(.demo)
    Synth->>WS: synthetic .mmbak history, configs, PDF password,<br/>emails, holdout, match labels, mock LLM replies
    Synth->>WS: copy demo/sample_data/statements/*.pdf to data/raw/statements_in/
    loop golden, memory, merchant_memory, ingest, extract, match, eval
        Demo->>Stages: python -m core.<stage> (cwd = .demo)
        Stages->>WS: read previous stage's files, write this stage's files
    end
    loop each mock statement PDF
        Demo->>Pipe: python -m core.pipeline <pdf> --run <pdf name>
        Pipe->>WS: data/runs/<pdf name>/staged.jsonl + report.json
    end
    Demo->>Demo: score staged rows against demo/truth.json
    Demo->>WS: data/runs/demo_summary.json
    Demo-->>Dev: JSON summary
    Demo->>UI: python -m web.signoff_app --port 5001 (cwd = .demo)
    UI-->>Dev: http://127.0.0.1:5001/
```

## 2. Upload a statement in the sign-off UI

The same path runs for each statement in the daily autopilot and in the demo.

```mermaid
sequenceDiagram
    autonumber
    actor User as You (browser)
    participant UI as web/signoff_app.py
    participant Pipe as core/pipeline.py
    participant Ext as core/extract.py
    participant Acc as core/accounts.py
    participant PDF as pdf_parser.py
    participant MM as Money Manager backup (read-only)
    participant Enr as core/enrich.py
    participant Cat as core/categorize.py
    participant Stage as core/stage.py

    User->>UI: POST /upload (statement.pdf)
    UI->>Pipe: stage_statement_file(file, run_dir)
    Pipe->>Ext: open the PDF, trying each password in config/secrets.yaml
    Ext-->>Pipe: full text + working password
    Pipe->>Acc: resolve_account(text)
    Acc-->>Pipe: the one account whose statement_match is in the text (ambiguous → error)
    Pipe->>PDF: parse(file, password)
    PDF->>PDF: detect issuer hook → rebuild lines from characters,<br/>read credits from colour, reconcile with printed totals
    PDF-->>Pipe: statement rows (or a reconciliation error)
    Pipe->>MM: rows for the same account, amount (whole rupee) and date ±3 days
    MM-->>Pipe: rows already recorded → flagged "already in MM"
    Pipe->>Enr: enrich_transactions(rows, cached email signals)
    Enr-->>Pipe: best email per row (amount ±1%, date ±2 days), transfer flags
    loop each row
        alt transfer rule or card-tail match
            Pipe->>Pipe: route as transfer (out or in, destination account)
        else
            Pipe->>Cat: classify(descriptor, email merchant)
            Cat-->>Pipe: category, tier, confidence, rationale
        end
    end
    Pipe->>Stage: run_stage(run_dir)
    Stage-->>Pipe: staged.jsonl (tier-C rows default to the parent; unknowns flagged)
    Pipe-->>UI: report.json
    UI-->>User: 303 → /run/<id>: every row with its statement line,<br/>category, tier badge and the email that explains it
```

## 3. Sign-off and commit

```mermaid
sequenceDiagram
    autonumber
    actor User as You (browser)
    participant UI as web/signoff_app.py
    participant Commit as core/commit.py
    participant Copy as staged.mmbak (copy)

    User->>UI: approve, reject, change categories, tag unknowns
    User->>UI: POST /save
    UI->>UI: decisions.json (decision, category, feedback flags, note)
    User->>UI: POST /commit (after a confirmation)
    UI->>Commit: run_commit(run_dir)
    Commit->>Copy: read Z_PRIMARYKEY.Z_MAX and existing ZUIDs
    loop each approved row with a category
        alt ZUID already present
            Commit->>Commit: skip as duplicate
        else transfer with a known destination
            Commit->>Copy: insert two rows sharing ZTXUIDTRANS (out leg, in leg)
        else expense or income
            Commit->>Copy: insert one row (next Z_PK)
        end
    end
    Commit->>Copy: bump Z_MAX
    Commit->>Commit: write mm_import_<date>.csv
    Commit-->>UI: inserted / duplicates / incomplete counts
    UI-->>User: "Committed N → mm_import_<date>.csv"
```

Pending, rejected and still-unknown rows are never written. Re-running commit is safe: duplicates are
skipped by ZUID.

## 4. One purchase, four sources, one expense

A ₹1,449 online order in the demo produces one statement line and three emails.

```mermaid
sequenceDiagram
    autonumber
    participant Stmt as Card statement row<br/>ECOM SHOPSPHERE OLDTOWN 7781
    participant Order as Order confirmation<br/>Order ID SS-ORDER-7781
    participant Resend as Resent confirmation<br/>same order ID
    participant Alert as Bank alert<br/>"Rs.1449.00 spent … at SHOPSPHERE"
    participant P as Pipeline
    participant Out as Staged rows

    Stmt->>P: 1 row (the source of truth)
    Order->>P: signal: ₹1,449, order ID, items
    Resend->>P: signal: same order ID
    P->>P: dedup email signals by order ID (keeps one copy)
    Alert->>P: signal: ₹1,449, merchant SHOPSPHERE (bank alert, adds no new merchant information)
    P->>P: link: amount within 1%, date within 2 days, merchant similarity
    P->>P: categorize the statement line: merchant token "shopsphere" → Online (tier B)
    P->>Out: 1 expense: ₹1,449 Shopping › Online, with the linked email as evidence
    Note over Order,Out: Emails never add rows. A newsletter quoting a price<br/>matches no statement row and changes nothing.
```
