"""
tests/test_demo_smoke.py — `make demo` end to end, on synthetic data only.

Builds the demo workspace in a temp dir, runs every stage (history → memory → ingest →
extract → match → eval → stage each mock PDF through core.pipeline), then commits the
card statement after a scripted sign-off and renders the sign-off UI pages.
"""
from __future__ import annotations

import json

import pytest

from demo.run_demo import _sh, approve_all, run_demo


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    wd = tmp_path_factory.mktemp("demo")
    return wd, run_demo(wd)


def _by_run(summary, run):
    return next(s for s in summary["statements"] if s["run"] == run)


def test_statements_are_the_source_of_truth(demo):
    _, s = demo
    assert s["world"]["statements"] == 2
    assert s["statement_rows"] == 25              # 18 card + 7 savings rows, both PDFs parsed
    assert s["emails"] == 9
    assert s["expenses_created_by_email"] == 0
    assert 0 < s["emails_linked"] < s["emails"]   # resend, extra alert copy and newsletter add nothing


def test_card_statement_outcomes(demo):
    _, s = demo
    card = _by_run(s, "demo_card_2026-06")
    assert card["rows"] == 18
    assert card["already_in_mm"] == 1             # the hand-logged StreamFlix charge
    assert card["transfers"] == 1                 # the bill payment received
    assert card["unknown_to_tag"] == 2            # LLM reply off-enum + cryptic P2P payment
    assert card["correct"] == card["scored"] == 17
    for tier in ("memory", "rules", "merchant_alias", "merchant", "llm", "transfer"):
        assert any(t.endswith(tier) for t in card["tiers"]), (tier, card["tiers"])


def test_savings_statement_outcomes(demo):
    _, s = demo
    sav = _by_run(s, "demo_savings_2026-06")
    assert sav["rows"] == 7
    assert sav["transfers"] == 2                  # card autopay + ATM withdrawal to cash
    assert sav["unknown_to_tag"] == 1             # cryptic P2P payment
    assert sav["correct"] == sav["scored"] == 7


def test_agent_explains_the_payment_the_matcher_cannot_and_decides_nothing(demo):
    wd, s = demo
    # The 3 unknowns and the low-confidence LLM placement. Recorded model output, kept as it came.
    assert (s["agent"]["investigated"], s["agent"]["suggested"], s["agent"]["suggested_right"]) == (4, 3, 3)
    rows = [json.loads(x) for x in
            (wd / "data" / "runs" / "demo_card_2026-06" / "staged.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["descriptor"] == "UPI PAYEE 1187 TRANSFER")
    assert not row["email_matched"]               # the email is 4 days older: outside the matcher's window
    assert row["agent"]["category"] == "Movies"
    assert any("group booking" in e["text"] for e in row["agent"]["evidence"])
    assert row["needs_review"] and row["final_category_uid"] is None and row["decision"] == "pending"
    mystery = next(r for r in rows if r["descriptor"] == "POS MYSTERY STORE 9")
    assert mystery["agent"]["status"] == "no_suggestion"      # nothing explains it, so it says so
    assert all("agent" not in r for r in rows if r["tier_abc"] in ("A", "B"))


def test_eval_gates_on_synthetic_holdout(demo):
    _, s = demo
    m = s["metrics"]
    assert m["evaluated"] == 30
    assert m["category_accuracy"] >= 0.95 and m["tier_a_precision"] >= 0.99
    assert m["match_precision"] == 1.0


def test_commit_after_signoff_writes_a_copy(demo):
    wd, _ = demo
    run_dir = wd / "data" / "runs" / "demo_card_2026-06"
    approved = approve_all(run_dir)
    assert approved == 14     # 18 rows − 1 transfer − 2 unknowns − 1 already logged by hand
    out = _sh(wd, "-m", "core.commit", "--run", "demo_card_2026-06")
    assert f"db inserted   : {approved}" in out
    assert (run_dir / "staged.mmbak").exists()
    assert list(run_dir.glob("mm_import_*.csv"))


def test_signoff_ui_pages_render(demo):
    wd, _ = demo
    code = ("import json, web.signoff_app as S; S._STATE['categories'] = S._load_categories(); "
            "print(json.dumps({'home': S._render_home(), 'results': S._render_results(), 'statements': S._render_statements()}))")
    pages = json.loads(_sh(wd, "-c", code).strip().splitlines()[-1])
    june = json.loads(pages["home"].split('id="data">')[1].split("</script>")[0])
    assert june["title"] == "June statements" and june["demo"] and len(june["payments"]) == 25
    asks = [p for p in june["payments"] if p["state"] == "ask"]
    assert {"".join(p["line"]) for p in asks} == {"UPI PAYEE 1187 TRANSFER", "UPI PAYEE 2234 SPLIT DINNER",
                                                  "POS NOODLE NEST 42", "POS MYSTERY STORE 9"}
    star = next(p for p in asks if "1187" in "".join(p["line"]))
    assert star["category"]["name"] == "Movies" and star["mail"]["from"] == "CineMax Plaza"
    assert [t for t, marked in star["mail"]["body"] if marked] == ["₹1,500.00", "PAYEE 1187"]
    assert ">22<" in pages["results"] and ">95<" in pages["results"] and "Synthetic demo data" in pages["results"]
    assert "uncertain payments the agent suggested a category for" in pages["results"]
    assert "Demo Savings" in pages["statements"] and "Add a statement" in pages["statements"]
