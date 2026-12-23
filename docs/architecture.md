# Architecture

## Goals

1. **Every real transaction exactly once.** The bank or card statement is the authoritative list; nothing
   else may add or drop a row.
2. **Explain each row.** Attach the email that says what a cryptic statement line was, and say why a
   category was chosen and how sure the system is.
3. **Never write a guess silently.** A person approves every row before commit; rows nobody can place are
   flagged, not guessed.
4. **Local and private.** No cloud API sees transaction data. Gmail access is read-only.
5. **Reproducible.** Same inputs, same outputs, byte for byte, so evaluation numbers mean something. The
   optional model steps run at temperature 0 with a fixed seed, which is close to that but not a guarantee.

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
        OL["Ollama<br/>optional local models:<br/>LLM tier and agent"]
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
        AGENT["core/agent.py<br/>investigates uncertain rows,<br/>suggests with evidence"]
        UI["web/signoff_app.py + spotlight.py<br/>stdlib http.server on 127.0.0.1"]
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
    STAGE -->|"uncertain rows"| AGENT -->|"suggestions"| UI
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
| **A** | exact memory or a confirmed alias | already sorted: approved with the rest at sign-off, or opened and changed first |
| **B** | rules, merchant tokens, kNN ≥ 0.70 similarity | the same, with the leaf category |
| **C** | low-confidence kNN, LLM placements | waits for you; the **parent** category is proposed until the agent or you narrow it |
| unknown | nothing confident, or the LLM reply was rejected | waits for you, with no category filled in; cannot be committed until you pick one |

Transfers (card bill payments, ATM withdrawals, investments) are routed before categorization by
`config/transfer_rules.yaml` plus card-tail detection, and are committed as two linked rows.

## The agent for uncertain rows

Everything above is a fixed pipeline: the same steps in the same order. That is right for most rows and
useless for the rest, because explaining a cryptic line takes looking around, and where to look depends on
what turns up. So four kinds of rows can go to an agent (`core/agent.py`): those the cascade leaves
**unknown**, those in **tier C**, **contested** ones, whose merchant you filed in different ways before
(a marketplace, say), and **misfits**, whose category you never used for money going that way (a salary filed
as rent). The agent is a local model in a loop with three read-only tools, which chooses its own searches and
decides when it has seen enough.

Before its first turn, code gathers a **first look**: receipts for the same amount within three days, the
closest past expenses, and, when the line shows a well-known company's legal name, the brand behind it
(`core/legal_names.py`). It also says what your other payments of about that size on the same account were for,
because a driver or a stall is paid under a private name and nothing else can explain it. Often that is enough
to answer at once.

Two more things are looked up in code, because they are what a person would remember first:

- **Nearly identical payments:** the same statement line, almost letter for letter, for about the same amount. They are shown
  only if the latest six were all filed one way.
- **An amount that keeps coming back:** an unusual amount paid on at least three different days, on any account, and mostly
  for one thing. It explains a set lunch that suddenly shows up under a catering company's legal name. If it only ever
  happened on working days, it is not used for a weekend.

**What counts as noise.** Banks end a line with a city and a state. Left in, every payee in one city looks alike, so those words
are ignored when past expenses are searched. A city glued to the name is kept: it can tell two uses of one merchant apart. A past row that contradicts at least four nearly identical
ones, before and after it, is treated as a slip and not shown as an example (`core/clean.py`). It stays in the data, and rows
being filed or scored are never dropped.

A category's name rarely says what you use it for, so the list in the prompt shows, for each one, how often and
how recently you used it and the words that mark it in your own history. The model sees recent use because
people change how they file.

`search_past_expenses` is the agent's memory of human decisions. It covers the labelled history (every
expense you categorized in the app, and the bank lines matched to them) plus every row you have approved in
the sign-off UI since, without waiting for a new backup. Pending and rejected rows are left out, and so are
the agent's own suggestions unless you approved them.

```mermaid
flowchart LR
    R["uncertain row<br/>+ first look"] --> M{"local model<br/>picks the next step"}
    M -->|search_past_expenses| H[("labelled history<br/>+ rows you approved")]
    M -->|search_emails| E[("cached emails<br/>±10 days")]
    M -->|nearby_transactions| N[("other rows")]
    H & E & N -->|"results with ids: H1, E1, S1"| M
    M -->|no_suggestion| U["row stays as it was,<br/>with the reason"]
    M -->|"suggest_category<br/>+ cited ids"| V{"checks in code"}
    V -->|"rejected: the model is told why"| M
    V -->|accepted| S["suggestion on the row"]
    S --> P(("You decide<br/>in the UI"))
```

The model is not trusted to follow rules. The code enforces them:

| Rule | How |
|---|---|
| It never decides | The result is stored in a separate `agent` field. The row's category and its pending state do not change; the screen offers the suggestion with its evidence, and only your click files it |
| No evidence, no suggestion | It must cite ids that its own searches returned. Citing nothing, an unseen id, or only past expenses filed under other categories is rejected |
| A receipt is not ignored | If the first look holds a receipt that names the payee, for the exact amount, and the suggestion does not use it, the model is asked once to read it. A receipt that names someone else is questioned instead |
| A habit is weak evidence | Similar amounts alone support only the category that leads among them, only when it has at least a third of them, and only at low confidence |
| Categories you dropped | If your last ten payments in a broad group all went to its members, a suggestion of the group itself is questioned once |
| Contested rows are never approved in bulk | They wait on screen one by one, even on an exact match with the history, and sign-off is not offered until each is decided |
| Honest confidence | Capped at low when it cites only the statement line, at medium when the cited past expenses disagree |
| Closed set | The category must be one used before for that kind of row (income or expense) |
| Hostile emails are harmless | Tools only read local files. Nothing sends, writes or fetches, so instructions hidden in an email have nothing to act with, and the UI only ever shows it as text |
| It looks before it gives up | "No suggestion" before any search is sent back once. So is giving up on a private name when most payments of that size were for one thing |
| Bounded | At most 6 model turns per row; the last one offers only the two finishing tools |

**The rulebook.** `make learn` has a model (`LEARNER_MODEL`, the agent's own by default) read the labelled history and write
rules: words on the line, optionally an account and an amount range, and a category. The learner proposes and code decides.
A rule is about something that keeps happening: it is saved only if it held at least 70% of the time, on at least four recent
payments from three different days, so nothing is learned from a single row and a rule can still replace an old way of filing.
Besides words, a rule can be a fixed set of amounts and can apply only on working days. The learner starts from a page of
regular payments that code finds: what repeats, on which days, how often, and whose email comes with it. Run it again after signing off a statement: each rule's record is updated with what you approved, rules that were
wrong more often than right lately are retired, and the learner sees the agent's mistakes. Rules reach the agent as evidence
with ids (`R1`), next to its own searches, and it may leave notes for the learner. `eval/walk_forward.py` measures all this
month by month. Without `data/rulebook.json` the agent works as described above.

**A second opinion.** Decision models (the "Jev" kind) write no text. They read a situation and a list of options once and give
each option a probability. With `DECISION_MODEL` set, one of them sees the agent's first look and answers too
(`core/decide.py`; `make decision-model` prepares a small one). It cannot search, so it never overrules the agent. It adds a
probability that can be checked: its answer is shown next to the suggestion, a sure disagreement lowers the confidence, and
when the agent finds nothing its best option is offered as a guess, marked as one.

The agent is off in the daily loop by default because it takes seconds per row. Press **Let the agent look** on a payment
in the UI, run `make agent RUN=<id>`, or set `PIPELINE_AGENT=1`. Results on real data are in the
[README](../README.md#does-it-work-on-real-data).

### Agent-first mode

`CATEGORIZER=rules` switches off everything the cascade learns from past decisions: aliases, both memories and
nearest neighbours. Only the fixed keyword rules and transfer routing still run first; every other row is unknown, so it goes
to the agent, which reads the same past decisions through its own searches. It is slower, because most rows need the
model, and it replaces five hand-built layers with one loop. Without a model, those rows stay unknown for you to tag.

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
| agent (optional) | an `agent` field on the uncertain rows of `staged.jsonl`: suggestion, evidence, searches made |
| sign-off | `data/runs/<run>/decisions.json` |
| commit | rows inserted into `staged.mmbak`, `mm_import_<date>.csv` |
| eval | `eval/metrics.json`, `eval/failures.jsonl`; `eval/agent_*.json` for the agent |

## Key decisions and trade-offs

| Decision | Why | Cost |
|---|---|---|
| Statements are the source of truth; emails only enrich | Emails are duplicated, resent, or are newsletters with prices in them; statements are complete | A purchase with no statement yet (pending) waits for the statement |
| One parser hook per free-text statement layout; ruled tables use a generic parser | Generic table extraction silently mis-reads many real statements. A hook can also check its rows against the printed totals, as the demo card hook does | A new bank needs ~50 lines of code; the generic table parser has no totals check |
| Statement ↔ account by product title or own account number, never card tail | Statements mention each other's cards (an autopay line names the card), so tails are ambiguous | The accounts config needs one distinctive string per account |
| Cascade instead of one model | Cheap, explainable, near-certain tiers handle most rows; uncertainty is visible | More moving parts than one classifier |
| LLM only for novelty, enum-constrained, local | Keeps data private and makes free-text hallucinated categories impossible | Needs Ollama for that tier; off by default in the daily loop |
| An agent only for uncertain rows, plain Python loop | Open-ended search helps exactly where fixed steps fail; ~400 readable lines instead of a framework | Slow (seconds per row), and a model may be wrong, so a person confirms |
| Eval set built from statement ↔ history pairs | Production input is the cryptic bank descriptor, not the note typed into the app | Needs statements for months already in the history |
| Commit into a copy + CSV | The original backup can never be corrupted | Importing the copy back into the app is a manual step |
| stdlib `http.server` UI | Zero dependencies, binds to 127.0.0.1 only | Single user, no auth: local use only |

## Extension points

- **A new statement layout:** add a hook to `ISSUER_HOOKS` in `connectors/statements/pdf_parser.py`.
- **A new email source:** emails flow through `core/extract.py` (signals) and `core/enrich.py` (alerts,
  transfers); both are pattern-based, not sender-specific.
- **A different LLM:** implement the small `LLMBackend` protocol in `core/llm.py`.
- **A different agent model:** set `AGENT_MODEL` to any Ollama model with tool calling, and compare candidates
  with `make agent-dev MODELS=a,b` before trusting one.
- **Another agent tool:** add a read-only method to `ToolBox` and its description to `tool_specs`.
- **Another expense app:** the target is isolated in `core/golden.py` (read history), `core/stage.py` and
  `core/commit.py` (write rows).
