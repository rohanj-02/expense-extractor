"""
tests/test_statement_golden.py — Statement-track golden builder (Task #2).

Covers the deterministic matcher + split that build the production-faithful golden
of (bank_descriptor, MM_category) pairs from parsed statements ↔ MM rows:

  (a) whole-rupee match equality (12345.00 vs 12344.80 → match; off-by-1-rupee → no)
  (b) ambiguous match (2 MM candidates) is SKIPPED (no corrupt label)
  (c) the split reuses core.golden._is_holdout (a fixed ZUID lands deterministically)
  (d) _canonicalize is applied (a label rule relabels a parent-filed row to its leaf)
  (e) determinism: building the golden twice on the same inputs → identical output
  (f) MM ZUID used at most once; same-key contention keeps the deterministic first
  (g) account-uid constraint excludes a same-amount row on a different account

Unit tests use small in-memory fixtures (synthetic statement txns + synthetic MM
rows); the end-to-end check runs on the synthetic Money Manager backup.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from core.golden import _is_holdout
from core.statement_golden import (
    _whole_rupee_equal,
    match_statement_to_mm,
    split_golden,
)

# Synthetic parent/leaf categories for the label-canonicalization test.
GROCERIES_PARENT_UID = "PARENT-GROCERIES"
GROCERIES_PARENT_NAME = "Groceries"
LEAF_UID = "LEAF-QUICK-COMMERCE"


def _stmt(zuidkey, date, amount, descriptor, account_uid, type_="expense"):
    return {
        "zuidkey": zuidkey,
        "account": "test",
        "account_uid": account_uid,
        "post_date_iso": date,
        "amount": amount,
        "currency": "INR",
        "type": type_,
        "raw_descriptor": descriptor,
        "source_ref": "test",
    }


def _mm(zuid, date, amount, account_uid, category, cat_uid="C1",
        parent="P", type_="1"):
    return {
        "zuid": zuid,
        "account_uid": account_uid,
        "amount": amount,
        "date_iso": date,
        "type": type_,
        "type_name": "expense",
        "content": "",
        "currency": "INR",
        "category_uid": cat_uid,
        "category": category,
        "category_parent": parent,
    }


# ---------------------------------------------------------------------------
# (a) whole-rupee match equality
# ---------------------------------------------------------------------------

def test_whole_rupee_equal_ignores_paise():
    # Same as core.transfer_link._inr_equal: round each side to nearest rupee
    # (banker's rounding, like Python's round()) and compare.
    assert _whole_rupee_equal(12345.00, 12344.80) is True
    assert _whole_rupee_equal(100.49, 100.00) is True   # rounds to 100 each
    assert _whole_rupee_equal(101.00, 100.00) is False  # a clean 1-rupee gap


def test_off_by_one_rupee_does_not_match():
    txs = [_stmt("s1", "2025-03-01", 100.00, "RAZ*CAFE MERIDIAN", "A1")]
    mm = [_mm("Z1", "2025-03-01", 101.00, "A1", "Food")]
    golden, stats = match_statement_to_mm(txs, mm)
    assert stats["matched"] == 0
    assert stats["unmatched"] == 1
    assert golden == []


def test_whole_rupee_match_within_paise_succeeds():
    txs = [_stmt("s1", "2025-03-01", 12345.00, "RAZ*CAFE MERIDIAN", "A1")]
    mm = [_mm("Z1", "2025-03-02", 12344.80, "A1", "Eating out")]
    golden, stats = match_statement_to_mm(txs, mm)
    assert stats["matched"] == 1
    assert golden[0]["descriptor"] == "RAZ*CAFE MERIDIAN"     # BANK descriptor, not MM content
    assert golden[0]["category"] == "Eating out"     # MM category is the LABEL
    assert golden[0]["zuid"] == "Z1"


# ---------------------------------------------------------------------------
# (b) ambiguous match → skipped
# ---------------------------------------------------------------------------

def test_ambiguous_two_candidates_is_skipped():
    txs = [_stmt("s1", "2025-03-01", 500.00, "SOMEMERCHANT", "A1")]
    mm = [
        _mm("Z1", "2025-03-01", 500.00, "A1", "Food"),
        _mm("Z2", "2025-03-02", 500.00, "A1", "Shopping"),
    ]
    golden, stats = match_statement_to_mm(txs, mm)
    assert stats["ambiguous_skipped"] == 1
    assert stats["matched"] == 0
    assert golden == []


# ---------------------------------------------------------------------------
# (c) split reuses core.golden._is_holdout deterministically
# ---------------------------------------------------------------------------

def test_split_uses_golden_is_holdout():
    # Craft two MM zuids: one that hashes to holdout, one to train.
    holdout_zuid = next(z for z in ("Z1", "Z2", "Z3", "Z4", "Z5", "Z6", "Z7", "Z8")
                        if _is_holdout(z))
    train_zuid = next(z for z in ("Z1", "Z2", "Z3", "Z4", "Z5", "Z6", "Z7", "Z8")
                      if not _is_holdout(z))
    recs = [
        {"zuid": holdout_zuid, "descriptor": "a", "category": "X"},
        {"zuid": train_zuid, "descriptor": "b", "category": "Y"},
    ]
    train, holdout = split_golden(recs)
    assert [r["zuid"] for r in holdout] == [holdout_zuid]
    assert [r["zuid"] for r in train] == [train_zuid]
    # The split function delegates to the exact existing rule.
    assert _is_holdout(holdout_zuid) is True
    assert _is_holdout(train_zuid) is False


# ---------------------------------------------------------------------------
# (d) _canonicalize applied (a parent-filed row → its leaf, per a label rule)
# ---------------------------------------------------------------------------

def test_canonicalize_parent_filed_row_to_leaf(monkeypatch):
    import re as _re
    import core.golden as golden_mod
    monkeypatch.setattr(golden_mod, "_CANON_RULES", [{
        "match": r"\bfreshkart\b", "_rx": _re.compile(r"\bfreshkart\b", _re.I),
        "from_category": GROCERIES_PARENT_NAME, "to_category": "Quick commerce",
        "to_category_uid": LEAF_UID, "to_parent": GROCERIES_PARENT_NAME}])
    txs = [_stmt("s1", "2025-03-01", 250.00, "UPI FRESHKART LAKEVIEW 3310", "A1")]
    mm = [_mm("Z1", "2025-03-01", 250.00, "A1",
              GROCERIES_PARENT_NAME, cat_uid=GROCERIES_PARENT_UID, parent=None)]
    golden, stats = match_statement_to_mm(txs, mm)
    assert stats["matched"] == 1
    assert golden[0]["category"] == "Quick commerce"
    assert golden[0]["category_uid"] == LEAF_UID
    assert golden[0]["category_parent"] == GROCERIES_PARENT_NAME


def test_canonicalize_without_rules_is_a_no_op(monkeypatch):
    import core.golden as golden_mod
    monkeypatch.setattr(golden_mod, "_CANON_RULES", [])
    rec = {"descriptor": "UPI FRESHKART", "category": GROCERIES_PARENT_NAME}
    assert golden_mod._canonicalize(rec) is False and rec["category"] == GROCERIES_PARENT_NAME


# ---------------------------------------------------------------------------
# (e) determinism: build twice → identical output
# ---------------------------------------------------------------------------

def test_match_is_deterministic():
    txs = [
        _stmt("s1", "2025-03-01", 100.00, "A", "A1"),
        _stmt("s2", "2025-03-05", 200.00, "B", "A1"),
        _stmt("s3", "2025-03-10", 300.00, "C", "A2"),
    ]
    mm = [
        _mm("Z1", "2025-03-01", 100.00, "A1", "Food"),
        _mm("Z2", "2025-03-05", 200.00, "A1", "Shopping"),
        _mm("Z3", "2025-03-10", 300.00, "A2", "Transport"),
    ]
    g1, s1 = match_statement_to_mm(txs, mm)
    g2, s2 = match_statement_to_mm(txs, mm)
    assert g1 == g2
    assert s1 == s2


# ---------------------------------------------------------------------------
# (f) each MM ZUID used at most once
# ---------------------------------------------------------------------------

def test_mm_zuid_used_at_most_once():
    # Two statement txns with the same amount/date; only one MM row → one match.
    txs = [
        _stmt("s1", "2025-03-01", 100.00, "FIRST", "A1"),
        _stmt("s2", "2025-03-01", 100.00, "SECOND", "A1"),
    ]
    mm = [_mm("Z1", "2025-03-01", 100.00, "A1", "Food")]
    golden, stats = match_statement_to_mm(txs, mm)
    assert stats["matched"] == 1
    # Deterministic first (by date, amount, descriptor) keeps the MM row: "FIRST" < "SECOND".
    assert golden[0]["descriptor"] == "FIRST"
    # The other statement txn finds 0 remaining MM rows → unmatched.
    assert stats["unmatched"] == 1


# ---------------------------------------------------------------------------
# (g) account-uid constraint
# ---------------------------------------------------------------------------

def test_account_uid_mismatch_excludes_candidate():
    txs = [_stmt("s1", "2025-03-01", 100.00, "X", "A1")]
    mm = [_mm("Z1", "2025-03-01", 100.00, "A2", "Food")]  # different account
    golden, stats = match_statement_to_mm(txs, mm)
    assert stats["matched"] == 0
    assert stats["unmatched"] == 1


def test_date_window_excludes_far_dates():
    txs = [_stmt("s1", "2025-03-01", 100.00, "X", "A1")]
    mm = [_mm("Z1", "2025-03-10", 100.00, "A1", "Food")]  # 9 days away
    golden, stats = match_statement_to_mm(txs, mm)
    assert stats["matched"] == 0


# ---------------------------------------------------------------------------
# End to end on the synthetic Money Manager backup
# ---------------------------------------------------------------------------

def test_matcher_on_synthetic_backup_is_deterministic(tmp_path):
    """Synthetic MM rows (read-only) + statement txns crafted from them, perturbed by
    sub-rupee paise: the matcher is deterministic and uses each MM row at most once."""
    import random
    from demo.synth import _create_mm_db
    from core.statement_golden import load_mm_rows

    db = tmp_path / "synthetic.mmbak"
    _create_mm_db(db, random.Random(7))
    mm = load_mm_rows(db_path=db, year="")
    assert len(mm) > 0
    sample = [m for m in mm if m["type"] == "1" and m["category"]][:30]
    txs = [_stmt(f"s{i}", m["date_iso"], round(m["amount"]) + 0.49, f"BANKDESC {i}", m["account_uid"])
           for i, m in enumerate(sample)]
    g1, st1 = match_statement_to_mm(txs, mm)
    g2, st2 = match_statement_to_mm(txs, mm)
    assert g1 == g2 and st1 == st2
    assert st1["matched"] > 0
    zuids = [r["zuid"] for r in g1]
    assert len(zuids) == len(set(zuids))


def test_eval_excluded_accounts_come_from_config():
    """Accounts marked `exclude_from_eval: true` are kept out of the golden split."""
    from core.statement_golden import eval_excluded_accounts
    accounts = [{"uid": "A1", "name": "Card"},
                {"uid": "A2", "name": "P2P wallet", "exclude_from_eval": True}]
    excluded = eval_excluded_accounts(accounts)
    assert excluded == {"A2": "P2P wallet"}
    txs = [{"account_uid": "A2", "raw_descriptor": "UPI PAYEE 2234"},
           {"account_uid": "A1", "raw_descriptor": "STREAMFLIX"}]
    kept = [tx for tx in txs if tx["account_uid"] not in excluded]
    assert [tx["account_uid"] for tx in kept] == ["A1"]
