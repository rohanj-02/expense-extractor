# Design contract

The rules every stage follows. Code comments cite these sections by name.

## Locked decisions
1. **Gmail is read-only.** OAuth with the `gmail.readonly` scope (the credential cannot send, delete or modify mail);
   IMAP with an app password is a fallback.
2. **Commit writes both** a CSV import file and rows in a *copy* of the Money Manager SQLite backup. The original backup
   is opened read-only and never modified.
3. **Local models only.** No cloud API sees transaction data.
4. **A human signs off on everything.** Nothing is committed without review.

## Source of truth
| Source | Role |
|---|---|
| Bank and card statements | Complete, authoritative list of transactions per account |
| Transaction emails | Enrichment: merchant, items, order ID. They never create a transaction on their own. |
| Money Manager history | Pattern memory and the evaluation answer key |

## Determinism
1. Inputs are content-addressed: artifacts are keyed by the sha1 of their inputs, so a re-run is a no-op.
2. Stages are pure: each reads the previous stage's files, with no shared mutable state.
3. Ties in memory lookup break alphabetically by category name.
4. LLM calls use `temperature: 0` and a fixed seed under `options`, plus an on-disk cache keyed by
   `sha1(prompt + model + backend + ruleset_version)`. Bumping `version:` in `rules.yaml` invalidates the cache.
5. The train/holdout split is `sha1(id) mod 100 < 20 → holdout`, so it never changes for a given transaction.
6. New transactions get a synthetic stable ID: `sha1(account + date + amount + normalized descriptor)`. Two records with
   the same ID are the same transaction.

## Categorizer cascade (first confident tier wins)
| Tier | Source |
|---|---|
| merchant aliases | `config/merchant_aliases.yaml`: tokens the owner vouches for, checked first so they keep the final say |
| regex rules | `config/rules.yaml`: generalizable merchant patterns only |
| exact memory | normalized descriptor → most frequent category in train |
| category-name alias | the descriptor names a category directly |
| merchant tokens | brand tokens learned from train (dictionary words, places and names filtered out) |
| kNN | TF-IDF character n-grams (2–4), cosine similarity over train; rapidfuzz only when scikit-learn is missing |
| LLM | schema-constrained local model, for novel descriptors only (`core/llm.py`) |

Transfers are routed before the cascade (`config/transfer_rules.yaml` + card-tail detection).

## Agent for uncertain rows
1. It runs only on rows the cascade left unknown or in tier C, whose merchant was filed in different ways before (contested), or whose category was never used for money going that way (misfits), after staging (`core/agent.py`).
2. It suggests, it never decides: its output goes in the row's `agent` field and changes nothing else.
3. Its tools are read-only and local. It has no tool that sends, writes, fetches or approves.
4. A suggestion must cite results its own searches returned, from a closed set of categories. Code checks this, not
   the prompt.
5. Model and prompt are chosen on dev folds of the training rows (`make agent-dev`); the holdout is for the final score.

## Eval integrity
- The holdout is sealed. No rule, memory entry, alias or prompt may be derived from or tuned against it. Tune on a dev
  slice carved from train.
- No memorized descriptors as rules. A rule must be a generalizable merchant or keyword pattern. A token that appears
  in the holdout but not in train, if found in a rule, is proof of leakage.
- Label canonicalization (for example, mapping a merchant to its leaf category rather than the parent) is allowed only
  when the owner directs it (`config/label_canonicalization.yaml`), it is applied to train and holdout alike before the split, and it is reproducible from the
  backup.
- Report honest numbers. A failing gate with an honest number beats a passing gate built on leakage.

## Money Manager facts the code relies on
- Transactions live in `ZINOUTCOME` (active rows: `ZISDEL = 0`). Categories live in `ZCATEGORY`, with `ZPUID` → parent.
  Accounts live in `ZASSET`.
- `ZDATE` is Core Data time: `unix = ZDATE + 978307200`.
- `ZDO_TYPE`: `0` income, `1` expense, `3` transfer out, `4` transfer in. A transfer is two rows sharing `ZTXUIDTRANS`.
- New rows clone a template row and take the next `Z_PK`. `Z_PRIMARYKEY.Z_MAX` is bumped so the app never reuses a key.
