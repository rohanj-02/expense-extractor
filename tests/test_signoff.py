"""
tests/test_signoff.py — statement sign-off backend + web UI.

Covers the upload→parse→reveal→review path:
  - multipart file extraction (stdlib parser)
  - parse_single_statement on a real sample PDF
  - stage_statement_file reveals every txn with its statement line + category + flags
  - the review page renders (statement line, category picker, enriched email)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
SAMPLES = PROJECT_ROOT / "demo" / "sample_data" / "statements"
ACCOUNTS = [  # mirrors the accounts demo/synth.py writes for the demo workspace
    {"uid": "CARD-UID", "name": "Demo Card", "statement_match": ["demo bank platinum credit card"]},
    {"uid": "SAVINGS-UID", "name": "Demo Savings", "statement_match": ["demo bank savings account"]},
]


def test_parse_multipart_file_extracts_bytes():
    from web.signoff_app import _parse_multipart_file
    boundary = "----TESTBOUND"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="statement"; filename="april.pdf"\r\n'
        "Content-Type: application/pdf\r\n\r\n"
    ).encode() + b"%PDF-1.4\x00bytes\x01" + f"\r\n--{boundary}--\r\n".encode()
    res = _parse_multipart_file(body, f"multipart/form-data; boundary={boundary}")
    assert res is not None
    filename, data = res
    assert filename == "april.pdf"
    assert data == b"%PDF-1.4\x00bytes\x01"


def test_parse_multipart_no_file_returns_none():
    from web.signoff_app import _parse_multipart_file
    assert _parse_multipart_file(b"nothing here", "text/plain") is None


def test_parse_single_statement_card_pdf():
    from core.pipeline import parse_single_statement
    txs, acct = parse_single_statement(SAMPLES / "demo_card_2026-06.pdf", ACCOUNTS, passwords=[""])
    assert acct["uid"] == "CARD-UID", "account resolves from the statement text"
    assert len(txs) == 18
    assert all(t["account_uid"] == "CARD-UID" and t["raw_descriptor"] for t in txs)
    assert [t["raw_descriptor"] for t in txs if t["type"] == "income"] == ["PAYMENT RECEIVED - THANK YOU"]


def test_parse_single_statement_encrypted_savings_pdf():
    from core.pipeline import parse_single_statement
    with pytest.raises(ValueError, match="password"):
        parse_single_statement(SAMPLES / "demo_savings_2026-06.pdf", ACCOUNTS, passwords=[""])
    txs, acct = parse_single_statement(SAMPLES / "demo_savings_2026-06.pdf", ACCOUNTS,
                                       passwords=["", "wrong", "demo1234"])
    assert acct["uid"] == "SAVINGS-UID"
    assert len(txs) == 7


def test_render_review_shows_line_category_and_email(tmp_path):
    import web.signoff_app as S
    S._STATE["categories"] = [{"uid": "C1", "name": "Streaming", "parent": "Bills"}]
    (tmp_path / "report.json").write_text(json.dumps({"file": "april.pdf", "account": "Test Card"}))
    staged = [{
        "zuid": "Z1", "date_iso": "2025-01-02", "amount": 499.0, "type": "expense",
        "account": "Test Card", "descriptor": "CARD STREAMFLIX OLDTOWN 8801", "predicted_category": "Streaming",
        "final_category_uid": "C1", "tier": "rules", "tier_abc": "A", "confidence": 0.95,
        "rationale": "rule", "decision": "pending", "needs_review": False, "already_in_mm": False,
        "email_matched": True, "email_from": "billing@streamflix.example", "email_subject": "Your receipt",
        "email_snippet": "Thanks for being a member", "email_date": "2025-01-02", "email_days_apart": 0,
    }]
    (tmp_path / "staged.jsonl").write_text("\n".join(json.dumps(r) for r in staged), encoding="utf-8")
    out = S._render_review(tmp_path)
    assert "CARD STREAMFLIX OLDTOWN 8801" in out             # the statement line
    assert "catsel" in out                  # an editable category picker
    assert "streamflix.example" in out.lower()     # the enriched email sender
    assert "Your receipt" in out            # the enriched email subject


def test_render_review_unknown_gets_blank_picker(tmp_path):
    import web.signoff_app as S
    S._STATE["categories"] = [{"uid": "C1", "name": "Groceries", "parent": ""}]
    (tmp_path / "report.json").write_text(json.dumps({"file": "x.pdf", "account": "Demo Savings"}))
    staged = [{
        "zuid": "U1", "date_iso": "2025-03-01", "amount": 70.0, "type": "expense", "account": "Demo Savings",
        "descriptor": "UPIOUT/1/9000000000-2@axl/Sent", "predicted_category": "Uncategorized",
        "final_category_uid": None, "tier": "uncategorized", "tier_abc": "C", "confidence": 0.0,
        "rationale": "no match", "decision": "pending", "needs_review": True, "already_in_mm": False,
        "email_matched": False,
    }]
    (tmp_path / "staged.jsonl").write_text("\n".join(json.dumps(r) for r in staged), encoding="utf-8")
    out = S._render_review(tmp_path)
    assert "unknown — tag me" in out
    assert 'value="" selected' in out       # blank picker default for the unknown


def test_render_review_shows_feedback_flags(tmp_path):
    """Each row should render clickable feedback flag chips."""
    import web.signoff_app as S
    S._STATE["categories"] = [{"uid": "C1", "name": "Food", "parent": ""}]
    (tmp_path / "report.json").write_text(json.dumps({"file": "may.pdf", "account": "Demo Card"}))
    staged = [{
        "zuid": "F1", "date_iso": "2025-05-10", "amount": 150.0, "type": "expense", "account": "Demo Card",
        "descriptor": "UPI QUICKBITE NORTHGATE 5521", "predicted_category": "Food",
        "final_category_uid": "C1", "tier": "rules", "tier_abc": "A", "confidence": 0.99,
        "rationale": "rule", "decision": "pending", "needs_review": False, "already_in_mm": False,
        "email_matched": False,
    }]
    (tmp_path / "staged.jsonl").write_text("\n".join(json.dumps(r) for r in staged), encoding="utf-8")
    out = S._render_review(tmp_path)
    # Flag chips are present
    assert 'data-flag="wrong_category"' in out
    assert 'data-flag="wrong_email"' in out
    assert 'data-flag="add_rule"' in out
    assert 'data-flag="add_alias"' in out
    assert 'toggleFlag' in out               # JS handler wired
    assert 'placeholder="Note' in out        # free-text note box


def test_feedback_flags_restored_from_decisions(tmp_path):
    """Saved flags should render as pre-selected (class='on') on reload."""
    import web.signoff_app as S
    S._STATE["categories"] = [{"uid": "C1", "name": "Food", "parent": ""}]
    (tmp_path / "report.json").write_text(json.dumps({"file": "may.pdf", "account": "Demo Card"}))
    staged = [{
        "zuid": "F2", "date_iso": "2025-05-11", "amount": 200.0, "type": "expense", "account": "Demo Card",
        "descriptor": "ZOMATO", "predicted_category": "Food",
        "final_category_uid": "C1", "tier": "rules", "tier_abc": "A", "confidence": 0.95,
        "rationale": "rule", "decision": "pending", "needs_review": False, "already_in_mm": False,
        "email_matched": False,
    }]
    decisions = {"F2": {
        "decision": "approved", "category_uid": "C1", "category": "Food",
        "feedback_flags": ["wrong_email", "add_alias"],
        "comment": "this email was for a different order",
    }}
    (tmp_path / "staged.jsonl").write_text(json.dumps(staged[0]), encoding="utf-8")
    (tmp_path / "decisions.json").write_text(json.dumps(decisions), encoding="utf-8")
    out = S._render_review(tmp_path)
    # The two flagged items should have class "on", the rest should not
    assert 'data-flag="wrong_email"' in out
    # Check the saved flags come back as pre-selected
    assert 'flag on" data-flag="wrong_email"' in out
    assert 'flag on" data-flag="add_alias"' in out
    # Un-flagged items should NOT have 'on'
    assert 'flag on" data-flag="wrong_category"' not in out
    # Free-text note should be restored
    assert "this email was for a different order" in out


def test_two_statements_open_at_once_save_and_commit_to_their_own_run(tmp_path, monkeypatch):
    """Each page names its run: opening a second statement must not redirect the first one's Save or Commit."""
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    import core.agent
    import core.commit
    import web.signoff_app as S
    monkeypatch.setattr(S, "RUNS_DIR", tmp_path)
    monkeypatch.setitem(S._STATE, "categories", [{"uid": "C1", "name": "Food", "parent": ""}])
    used = []
    monkeypatch.setattr(core.commit, "run_commit", lambda d: used.append(("commit", d.name)) or {"db_inserted": 1})
    monkeypatch.setattr(core.agent, "run_agent", lambda d: used.append(("agent", d.name)) or {"status": "ok"})
    for run in ("card", "savings"):
        (tmp_path / run).mkdir()
        (tmp_path / run / "report.json").write_text(json.dumps({"file": f"{run}.pdf", "account": f"My {run}"}))
        (tmp_path / run / "staged.jsonl").write_text(json.dumps({
            "zuid": f"Z-{run}", "date_iso": "2025-05-11", "amount": 200.0, "type": "expense",
            "descriptor": run.upper(), "final_category_uid": "C1", "tier": "rules", "tier_abc": "A"}))
    server = ThreadingHTTPServer(("127.0.0.1", 0), S.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"

    def get(path):
        return urllib.request.urlopen(base + path, timeout=5).read().decode()

    def post(path, body):
        return json.loads(urllib.request.urlopen(base + path, json.dumps(body).encode(), timeout=5).read())

    try:
        card = get("/run/card")
        savings = get("/run/savings")                        # the second tab, opened last
        assert "<h1>My card</h1>" in card and 'const RUN="card";' in card
        assert "<h1>My savings</h1>" in savings and 'const RUN="savings";' in savings
        body = {"run": "card", "decisions": {"Z-card": {"decision": "approved", "category_uid": "C1"}}}
        assert post("/save", body) == {"saved": 1}
        post("/commit", body)
        post("/agent", body)
        assert used == [("commit", "card"), ("agent", "card")]
        assert list(json.loads((tmp_path / "card" / "decisions.json").read_text())) == ["Z-card"]
        assert not (tmp_path / "savings" / "decisions.json").exists()
        for bad in ({"decisions": {}}, {"run": "gone", "decisions": {}}, {"run": "..", "decisions": {}}):
            assert "error" in post("/save", bad) and "error" in post("/commit", bad)
        assert len(used) == 2                                # a request that names no known run does nothing
    finally:
        server.shutdown()
        server.server_close()
