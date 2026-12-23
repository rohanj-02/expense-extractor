"""
tests/test_benchmark.py — the synthetic agent benchmark (demo/benchmark.py): the committed files are
what the generator writes, the test labels stay out of reach, and the recorded score reproduces.
"""
from __future__ import annotations

import json

from demo.benchmark import DATA, KEYWORD_RULES, build, score


def _rows(name):
    return [json.loads(x) for x in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


def test_committed_files_match_the_generator():
    for name, rows in build().items():
        assert _rows(name) == rows


def test_train_and_test_do_not_overlap():
    train, test = _rows("train"), _rows("test")
    assert not {r["zuid"] for r in train} & {r["zuid"] for r in test}
    assert not {r["descriptor"] for r in test if r["kind"] != "renamed"} & {r["descriptor"] for r in train}
    assert max(r["date_iso"] for r in train) < min(r["date_iso"] for r in test)
    assert len({r["descriptor"] for r in test}) == len(test) == 100      # the recording is keyed by line
    assert {r["category"] for r in test} <= {r["category"] for r in train}


def test_receipts_do_not_name_the_answer():
    by_line = {r["descriptor"]: r for r in _rows("test")}
    mails = _rows("emails")
    for r in by_line.values():
        if r["kind"] in ("receipt", "mixed"):
            text = " ".join(m["subject"] + m["body_text"] for m in mails if f'{r["amount"]:,.2f}' in m["body_text"])
            assert text and r["category"].lower() not in text.lower(), r["descriptor"]


def test_recorded_score_reproduces_and_says_it_is_synthetic():
    s = score()
    assert s["synthetic"] is True and s["rows"] == 100
    assert s["accuracy_after"] > s["accuracy_before"]
    assert s["by_kind"]["no evidence"]["right_after"] == 0 and s["errors"] == 0


def test_agent_first_starts_from_a_few_keyword_rules():
    assert set(KEYWORD_RULES) <= {r["category"] for r in _rows("train")}
    first, full = score(first=True), score()
    assert first["accuracy_before"] < full["accuracy_before"] < first["accuracy_after"]
    assert first["synthetic"] is True and first["errors"] == 0
