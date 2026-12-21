"""
core/golden.py — Build train/holdout golden dataset from Money Manager backup.

Reads ZINOUTCOME (ZISDEL=0), resolves category leaf + parent via ZCATEGORYUID→ZCATEGORY
join, converts ZDATE to ISO date, maps ZDO_TYPE, and performs a deterministic 80/20
train/holdout split by hashing ZUID.

Output:
  data/golden/train.jsonl   (TRAIN side only — the MM-history training breadth)

The EVAL holdout is NO LONGER built here. Evaluation runs on the production-faithful
statement holdout (eval/statement_holdout.jsonl, built by core/statement_golden), so
this builder emits only the train-side rows; holdout-side ZUIDs are excluded so they
can never leak into training (they are the statement holdout's eval rows).

Each record is a JSON object with fields matching core.schema.Transaction.as_dict(),
minus the pipeline-annotation fields (those are added during categorization).

Usage:
  python -m core.golden
  # or via Makefile: make golden
"""

from __future__ import annotations

import datetime
import hashlib
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).parent.parent
from core.mmdb import backup_path  # noqa: E402

DB_PATH = backup_path(PROJECT_ROOT / "data")
TRAIN_OUT = PROJECT_ROOT / "data" / "golden" / "train.jsonl"
HOLDOUT_OUT = PROJECT_ROOT / "eval" / "holdout.jsonl"

EPOCH_OFFSET = 978307200  # Core Data → Unix epoch

ZDO_TYPE_MAP = {
    "0": "income",
    "1": "expense",
    "3": "transfer_out",
    "4": "transfer_in",
}

# ---------------------------------------------------------------------------
# Label canonicalization (optional, user-directed; docs/design.md §"Eval integrity").
#
# Hand-kept expense histories drift: the same merchant gets filed under a parent
# category for a while ("Groceries") and later under its own leaf ("Quick commerce").
# Train and holdout then disagree with each other, and the categorizer is punished
# for being consistent. config/label_canonicalization.yaml lists the owner's stated
# convention as rules:
#
#   rules:
#     - match: "\\bfreshkart\\b"      # regex on the descriptor
#       from_category: Groceries      # only rows currently filed under this name/uid
#       to_category: Quick commerce
#       to_category_uid: "<leaf uid>"
#       to_parent: Groceries          # optional
#
# This is a GROUND-TRUTH normalization applied IDENTICALLY to train and holdout
# BEFORE the split. It is never derived from model predictions or holdout failures:
# it removes a labelling inconsistency rather than fitting to one.
# ---------------------------------------------------------------------------
CANON_PATH = PROJECT_ROOT / "config" / "label_canonicalization.yaml"


def _load_canon_rules(path: Path = CANON_PATH) -> list[dict]:
    if not path.exists():
        return []
    import yaml
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rules = []
    for r in data.get("rules", []) or []:
        rules.append({**r, "_rx": re.compile(r["match"], re.IGNORECASE)})
    return rules


_CANON_RULES: Optional[list[dict]] = None


def _canonicalize(record: dict) -> bool:
    """Apply the first matching label rule to `record` in place. Returns True if changed."""
    global _CANON_RULES
    if _CANON_RULES is None:
        _CANON_RULES = _load_canon_rules()
    for rule in _CANON_RULES:
        src = rule.get("from_category")
        if src and src not in (record.get("category"), record.get("category_uid")):
            continue
        if not rule["_rx"].search(record.get("descriptor") or ""):
            continue
        record["category"] = rule["to_category"]
        record["category_uid"] = rule.get("to_category_uid") or record.get("category_uid")
        if rule.get("to_parent"):
            record["category_parent"] = rule["to_parent"]
        return True
    return False


def _is_holdout(zuid: str) -> bool:
    """Deterministic 80/20 split: sha1(ZUID) mod 100 < 20 → holdout."""
    h = int(hashlib.sha1(zuid.encode()).hexdigest(), 16)
    return (h % 100) < 20


def _ts_to_iso(core_data_ts: float) -> str:
    unix_ts = core_data_ts + EPOCH_OFFSET
    return datetime.datetime.fromtimestamp(unix_ts, datetime.timezone.utc).date().isoformat()


QUERY = """
SELECT
    t.ZUID,
    t.ZCONTENT,
    t.ZMEMO,
    t.ZAMOUNT,
    t.ZMONEY,
    t.ZDATE,
    t.ZASSETUID,
    t.ZASSET_NAME,
    t.ZDO_TYPE,
    t.ZCATEGORYUID,
    c.ZNAME       AS category_name,
    c.ZPUID       AS category_parent_uid,
    p.ZNAME       AS category_parent_name,
    t.ZCURRENCY
FROM ZINOUTCOME t
LEFT JOIN ZCATEGORY c  ON t.ZCATEGORYUID = c.ZUID
LEFT JOIN ZCATEGORY p  ON c.ZPUID = p.ZUID
WHERE t.ZISDEL = 0
ORDER BY t.ZDATE
"""


def build_golden(db_path: Path = DB_PATH) -> tuple[int, int]:
    """
    Read the DB and write train.jsonl + holdout.jsonl.
    Returns (train_count, holdout_count).
    """
    if not db_path.exists():
        print(f"ERROR: DB not found at {db_path}", file=sys.stderr)
        sys.exit(1)

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(QUERY).fetchall()
    conn.close()

    TRAIN_OUT.parent.mkdir(parents=True, exist_ok=True)

    train_count = 0
    holdout_count = 0
    canon_count = 0

    # We write ONLY the TRAIN side here. This file is the MM-history *training
    # breadth* (hand-typed notes → category) that feeds the merchant-token
    # memory + kNN. The EVAL no longer runs on an MM-note holdout — it runs on the
    # production-faithful statement holdout (eval/statement_holdout.jsonl, built by
    # core/statement_golden). Holdout-side ZUIDs (sha1 mod 100 < 20) are deliberately
    # excluded from this train file so they can never leak into training: the same
    # ZUIDs are the statement holdout's eval rows.
    with open(TRAIN_OUT, "w", encoding="utf-8") as f_train:
        for r in rows:
            Zuid = r["ZUID"] or ""
            if not Zuid:
                # Rows without a ZUID cannot be deduped — skip
                continue

            if _is_holdout(Zuid):
                holdout_count += 1   # excluded from train (now the statement-holdout side)
                continue

            record = {
                "zuid": Zuid,
                "descriptor": (r["ZCONTENT"] or "").strip(),
                "memo": (r["ZMEMO"] or "").strip(),
                "amount": r["ZAMOUNT"] or 0.0,
                "currency": (r["ZCURRENCY"] or "INR").strip(),
                "date_iso": _ts_to_iso(r["ZDATE"]) if r["ZDATE"] else "",
                "account_uid": (r["ZASSETUID"] or "").strip(),
                "account_name": (r["ZASSET_NAME"] or "").strip(),
                "type": (r["ZDO_TYPE"] or "").strip(),
                "type_name": ZDO_TYPE_MAP.get((r["ZDO_TYPE"] or "").strip(), "unknown"),
                "category_uid": (r["ZCATEGORYUID"] or "").strip() or None,
                "category": (r["category_name"] or "").strip() or None,
                "category_parent": (r["category_parent_name"] or "").strip() or None,
            }

            # Apply the owner's label conventions, if any (see _canonicalize).
            if _canonicalize(record):
                canon_count += 1

            f_train.write(json.dumps(record, ensure_ascii=False) + "\n")
            train_count += 1

    if canon_count:
        print(f"  Canonicalized: {canon_count} rows relabelled by config/label_canonicalization.yaml")
    return train_count, holdout_count


if __name__ == "__main__":
    print(f"Reading {DB_PATH} ...")
    train_n, holdout_n = build_golden()
    total = train_n + holdout_n
    print(f"Done.")
    print(f"  Total rows     : {total}")
    print(f"  Train (written): {train_n}  ({train_n/total*100:.1f}%)")
    print(f"  Holdout (excl.): {holdout_n}  ({holdout_n/total*100:.1f}%)  → eval on eval/statement_holdout.jsonl")
    print(f"  Written to     : {TRAIN_OUT}")
