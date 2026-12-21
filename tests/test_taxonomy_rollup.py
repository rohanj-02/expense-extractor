"""
tests/test_taxonomy_rollup.py — parent-category rollup (core/taxonomy.py) and the
low-confidence → parent staging default (core/stage.py).
"""

from __future__ import annotations

import glob
from pathlib import Path

import pytest

from core.taxonomy import load_parent_uid_map, load_rollup_map, rollup
from core.stage import _to_staged_record

PROJECT_ROOT = Path(__file__).parent.parent


# ---------------------------------------------------------------------------
# rollup()
# ---------------------------------------------------------------------------

def test_rollup_unknown_is_self():
    assert rollup("Foo", {}) == "Foo"


def test_rollup_none_is_uncategorized():
    assert rollup(None, {}) == "Uncategorized"
    assert rollup("", {}) == "Uncategorized"


def test_rollup_leaf_to_parent_family():
    m = {"Uber": "🚖 Transport", "Rapido": "🚖 Transport",
         "Eating out": "🍜 Food", "Ordering In": "🍜 Food"}
    # Same parent family → same rollup (this is what parent-level accuracy rewards).
    assert rollup("Uber", m) == rollup("Rapido", m) == "🚖 Transport"
    assert rollup("Eating out", m) == rollup("Ordering In", m) == "🍜 Food"
    # A parent (not a key) rolls up to itself.
    assert rollup("🚖 Transport", m) == "🚖 Transport"


# ---------------------------------------------------------------------------
# stage low-confidence → parent default
# ---------------------------------------------------------------------------

def _proposal(tier_abc, conf=0.4):
    return {
        "zuidkey": "z1", "post_date_iso": "2025-01-01", "amount": 100.0,
        "raw_descriptor": "SOME CRYPTIC LINE", "type": "expense",
        "predicted_category": "Uber", "predicted_category_uid": "uber-uid",
        "prediction_tier_abc": tier_abc, "prediction_confidence": conf,
        "prediction_tier": "knn",
    }


_PARENT_MAP = {"uber-uid": {"parent_uid": "transport-uid", "parent_name": "🚖 Transport"}}


def test_low_confidence_rolls_up_to_parent():
    rec = _to_staged_record(_proposal("C"), _PARENT_MAP)
    # Default (what commits if the human doesn't narrow) = the PARENT, with a real uid.
    assert rec["final_category"] == "🚖 Transport"
    assert rec["final_category_uid"] == "transport-uid"
    assert rec["rolled_up_from"] == "Uber"
    # The leaf prediction is still recorded for the reviewer.
    assert rec["predicted_category"] == "Uber"
    assert rec["predicted_category_uid"] == "uber-uid"


def test_high_confidence_keeps_leaf():
    rec = _to_staged_record(_proposal("A", conf=1.0), _PARENT_MAP)
    assert rec["final_category"] == "Uber"
    assert rec["final_category_uid"] == "uber-uid"
    assert rec["rolled_up_from"] is None


def test_low_confidence_no_parent_keeps_leaf():
    # Predicted leaf has no parent in the map → nothing to roll up to.
    rec = _to_staged_record(_proposal("C"), parent_map={})
    assert rec["final_category"] == "Uber"
    assert rec["rolled_up_from"] is None


def test_uncategorized_never_rolls_up():
    p = _proposal("C")
    p["predicted_category"] = "Uncategorized"
    p["predicted_category_uid"] = None
    rec = _to_staged_record(p, _PARENT_MAP)
    assert rec["final_category"] == "Uncategorized"
    assert rec["rolled_up_from"] is None


# ---------------------------------------------------------------------------
# smoke tests on the synthetic backup and train file
# ---------------------------------------------------------------------------

def _synthetic_db(tmp_path):
    import random
    from demo.synth import _create_mm_db
    db = tmp_path / "synthetic.mmbak"
    _create_mm_db(db, random.Random(7))
    return db


def test_load_rollup_map_synthetic(tmp_path):
    import json as _json
    train = tmp_path / "train.jsonl"
    train.write_text("".join(_json.dumps(r) + "\n" for r in [
        {"category": "Cab", "category_parent": "Transport"},
        {"category": "Metro", "category_parent": "Transport"},
        {"category": "Transport", "category_parent": None},
    ]))
    m = load_rollup_map([train])
    assert m.get("Cab") == "Transport" and m.get("Metro") == "Transport"
    for leaf, parent in m.items():
        assert parent and parent != leaf


def test_load_parent_uid_map_synthetic(tmp_path):
    m = load_parent_uid_map(_synthetic_db(tmp_path))
    assert isinstance(m, dict) and m, "expected a non-empty leaf→parent uid map"
    for v in list(m.values())[:10]:
        assert v.get("parent_uid") and "parent_name" in v
