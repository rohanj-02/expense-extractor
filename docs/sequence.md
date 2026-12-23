# Sequence flows

Five flows cover the system: the demo run, a statement uploaded in the sign-off UI, the agent investigating
an uncertain row, sign-off and commit, and the life of one purchase across a statement and three emails.

## 1. `make demo`

`demo/run_demo.py` copies the code into a throwaway workspace (`.demo/`), so every stage's project root is
that workspace and the repository's own `data/` is never touched. Gmail runs in fixture mode and the LLM
replays recorded replies, as do the agent's model turns, so nothing needs an account or the network.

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
        Pipe->>WS: data/runs/<pdf name>/staged.jsonl + report.json<br/>(with agent suggestions on uncertain rows)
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
    PDF->>PDF: issuer hook: rebuild lines, read credits from colour,<br/>reconcile with printed totals (or use the generic table parser)
    PDF-->>Pipe: statement rows (or an error, if a hook's totals disagree)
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
    Stage-->>Pipe: staged.jsonl (tier-C rows default to the parent, unknowns flagged)
    Pipe-->>UI: report.json
    UI-->>User: 303 → /run/<id>: the payments that need you, one at a time,<br/>with the email that explains each
```

## 3. The agent investigates an uncertain row

Runs when you press **Let the agent look** (or with `PIPELINE_AGENT=1`, as the demo does). The example is
the demo's `UPI PAYEE 1187 TRANSFER`: the email that explains it is four days older than the payment, outside
the fixed matcher's two-day window.

```mermaid
sequenceDiagram
    autonumber
    actor User as You (browser)
    participant UI as web/signoff_app.py
    participant Agent as core/agent.py
    participant Model as local model (Ollama)
    participant Tools as ToolBox (read-only)

    User->>UI: POST /agent
    UI->>Agent: run_agent(run_dir)
    loop each row that is unknown, tier C or contested
        Agent->>Tools: first look: receipts for the amount, closest past expenses
        Agent->>Model: the statement line, amount, date, first look + tool list
        loop at most 6 turns
            Model-->>Agent: search_emails(amount = 1500)
            Agent->>Tools: run the search
            Tools-->>Agent: E1: group booking, "send ₹1,500.00 to PAYEE 1187"
            Agent->>Model: the results, with their ids
        end
        Model-->>Agent: suggest_category(Movies, reason, evidence = [E1])
        Agent->>Agent: check: known category? ids really returned?<br/>past expenses agree? cap the confidence
        alt accepted
            Agent->>Agent: store it in the row's agent field
        else rejected
            Agent->>Model: what was wrong (it may try again)
        else nothing found, or out of turns
            Agent->>Agent: store "no suggestion" and the reason
        end
    end
    Agent-->>UI: counts
    UI-->>User: one payment at a time: the suggestion, the email behind it,<br/>and where the agent looked
    User->>UI: File as Movies, choose another category, or leave it out
```

## 4. Sign-off and commit

```mermaid
sequenceDiagram
    autonumber
    actor User as You (browser)
    participant UI as web/signoff_app.py
    participant Commit as core/commit.py
    participant Copy as staged.mmbak (copy)

    loop each payment that needs you
        User->>UI: file it, change the category, or leave it out
        UI->>UI: POST /save names the run and the payment,<br/>and adds it to decisions.json (decision, category, flags, note)
    end
    UI-->>User: the full list, with everything that was sorted automatically
    User->>UI: Sign off → POST /commit, one per statement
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
    UI-->>User: how many were saved, and how many could not be
```

Pending, rejected and still-unknown rows are never written. Re-running commit is safe: duplicates are
skipped by ZUID.

## 5. One purchase, four sources, one expense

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
