"""
tests/test_signoff.py — statement sign-off backend + web UI.

Covers the upload→parse→reveal→review path:
  - multipart file extraction (stdlib parser)
  - parse_single_statement on a real sample PDF
  - stage_statement_file reveals every txn with its statement line + category + flags
  - the pages: which statements they show, and what a save, a note or a commit may change
    (what the screen says about one payment is in test_spotlight.py)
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


def _run(root: Path, name: str, rows: list[dict], account: str = "Demo Card", decisions: dict | None = None) -> Path:
    base = {"date_iso": "2026-06-11", "amount": 499.0, "type": "expense", "account": account, "descriptor": "POS X",
            "final_category_uid": "C1", "final_category": "Streaming", "tier": "rules", "tier_abc": "B",
            "rationale": "rule:tv", "decision": "pending", "needs_review": False, "already_in_mm": False}
    d = root / name
    d.mkdir()
    (d / "report.json").write_text(json.dumps({"file": f"{name}.pdf", "account": account}))
    (d / "staged.jsonl").write_text("".join(json.dumps({**base, **r}) + "\n" for r in rows), encoding="utf-8")
    if decisions:
        (d / "decisions.json").write_text(json.dumps(decisions), encoding="utf-8")
    return d


def _data(page: str) -> dict:
    return json.loads(page.split('id="data">')[1].split("</script>")[0])


@pytest.fixture
def app(tmp_path, monkeypatch):
    """The real server on a free port, over an empty runs folder."""
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    import web.signoff_app as S
    monkeypatch.setattr(S, "RUNS_DIR", tmp_path)
    monkeypatch.setitem(S._STATE, "categories", [{"uid": "C1", "name": "Streaming", "parent": "Fun"},
                                                 {"uid": "C2", "name": "Gifts", "parent": ""}])
    server = ThreadingHTTPServer(("127.0.0.1", 0), S.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    class App:
        runs, module = tmp_path, S

        def get(self, path):
            return urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}{path}", timeout=5).read().decode()

        def head(self, path):
            return urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}{path}", timeout=5).headers

        def post(self, path, body):
            url = f"http://127.0.0.1:{server.server_port}{path}"
            return json.loads(urllib.request.urlopen(url, json.dumps(body).encode(), timeout=5).read())

        def saved(self, run):
            f = tmp_path / run / "decisions.json"
            return json.loads(f.read_text()) if f.exists() else None
    yield App()
    server.shutdown()
    server.server_close()


def test_home_gathers_every_open_statement_of_the_newest_month(app):
    _run(app.runs, "card", [{"zuid": "A"}, {"zuid": "B", "date_iso": "2026-06-02"}])
    _run(app.runs, "savings", [{"zuid": "S", "date_iso": "2026-06-05"}], account="Demo Savings")
    _run(app.runs, "old", [{"zuid": "O", "date_iso": "2026-05-05"}])
    page = _data(app.get("/"))
    assert page["title"] == "June statements"
    assert [p["id"] for p in page["payments"]] == ["B", "S", "A"]          # oldest first, whatever the statement
    assert {p["id"]: p["run"] for p in page["payments"]} == {"A": "card", "B": "card", "S": "savings"}
    assert [c["name"] for c in page["categories"]] == ["Streaming", "Gifts"]
    assert [p["id"] for p in _data(app.get("/run/old"))["payments"]] == ["O"]


def test_home_moves_on_once_a_month_is_signed_off(app):
    yes = {"decision": "approved", "category_uid": "C1"}
    june = _run(app.runs, "june", [{"zuid": "A"}, {"zuid": "L", "already_in_mm": True}], decisions={"A": yes})
    _run(app.runs, "may", [{"zuid": "O", "date_iso": "2026-05-05"}])
    assert _data(app.get("/"))["title"] == "June statements"               # decided, but not signed off yet
    (june / "mm_import_x.csv").write_text("")
    assert _data(app.get("/"))["title"] == "May statements"
    assert "Signed off" in app.get("/statements")


def test_a_statement_added_twice_is_shown_once(app):
    import os
    old, new = _run(app.runs, "old", [{"zuid": "A"}, {"zuid": "B"}]), _run(app.runs, "again", [{"zuid": "A"}, {"zuid": "B"}, {"zuid": "C"}])
    os.utime(old, (1, 1))
    assert [(p["id"], p["run"]) for p in _data(app.get("/"))["payments"]] == [("A", "again"), ("B", "again"), ("C", "again")]
    yes = {"decision": "approved", "category_uid": "C1"}
    app.post("/save", {"run": "again", "decisions": {"A": yes, "B": yes, "C": yes}})
    (new / "mm_import_x.csv").write_text("")
    assert "Every statement is signed off" in app.get("/")                 # the first copy does not come back


def test_opening_pages_decides_nothing(app):
    _run(app.runs, "card", [{"zuid": "A"}])
    for path in ("/", "/run/card", "/statements"):
        app.get(path)
    assert app.saved("card") is None


def test_with_nothing_to_review_home_asks_for_a_statement(app):
    assert "Add a statement" in app.get("/") and 'action="/upload"' in app.get("/")


def test_saving_one_payment_keeps_the_others(app):
    """Two tabs can show the same statement, so a save adds to the file and never replaces it."""
    _run(app.runs, "card", [{"zuid": "A"}, {"zuid": "B"}])
    yes = {"decision": "approved", "category_uid": "C1", "category": "Streaming"}
    assert app.post("/save", {"run": "card", "decisions": {"A": yes}}) == {"saved": 1}
    app.post("/save", {"run": "card", "decisions": {"B": {**yes, "decision": "rejected"}}})
    assert {k: v["decision"] for k, v in app.saved("card").items()} == {"A": "approved", "B": "rejected"}
    app.post("/save", {"run": "card", "decisions": {"A": {"decision": "pending"}}})        # undo
    assert list(app.saved("card")) == ["B"]


def test_a_note_on_an_undecided_payment_is_kept_but_never_committed(app):
    from core.commit import _load_decisions
    run = _run(app.runs, "card", [{"zuid": "A"}])
    app.post("/save", {"run": "card", "decisions": {"A": {"decision": "pending", "comment": "ask Sam", "feedback_flags": ["add_rule"]}}})
    p = _data(app.get("/run/card"))["payments"][0]
    assert (p["note"], p["flags"], p["decision"]) == ("ask Sam", ["add_rule"], "pending")
    assert [d["decision"] for d in _load_decisions(run).values()] == ["pending"]


def test_a_save_ignores_payments_that_are_not_on_the_statement_and_odd_values(app):
    _run(app.runs, "card", [{"zuid": "A"}])
    app.post("/save", {"run": "card", "decisions": {"ZZ": {"decision": "approved"}, "A": {"decision": "yes please"}}})
    assert not app.saved("card")


def test_only_the_apps_own_files_are_served(app):
    import urllib.error
    assert app.head("/static/anek-latin.woff2")["Content-Type"] == "font/woff2"
    assert app.head("/static/spotlight.css")["Content-Type"].startswith("text/css")
    for path in ("/static/../signoff_app.py", "/static/%2e%2e/signoff_app.py", "/static/nope.js"):
        with pytest.raises(urllib.error.HTTPError):
            app.get(path)


def test_results_page_only_when_there_is_a_demo(app):
    _run(app.runs, "card", [{"zuid": "A"}])
    assert not _data(app.get("/"))["demo"]
    assert "Synthetic" not in app.get("/statements")


def test_two_statements_open_at_once_save_and_commit_to_their_own_run(app, monkeypatch):
    """Each payment names its statement: a second open one must not receive the first one's Save or Commit."""
    import core.agent
    import core.commit
    used = []
    monkeypatch.setattr(core.commit, "run_commit", lambda d: used.append(("commit", d.name)) or {"db_inserted": 1})
    monkeypatch.setattr(core.agent, "run_agent", lambda d: used.append(("agent", d.name)) or {"status": "ok"})
    for run in ("card", "savings"):
        _run(app.runs, run, [{"zuid": f"Z-{run}"}], account=f"My {run}")
    app.get("/run/card")
    app.get("/run/savings")                                  # the second tab, opened last
    body = {"run": "card", "decisions": {"Z-card": {"decision": "approved", "category_uid": "C1"}}}
    assert app.post("/save", body) == {"saved": 1}
    app.post("/commit", body)
    app.post("/agent", body)
    assert used == [("commit", "card"), ("agent", "card")]
    assert list(app.saved("card")) == ["Z-card"] and app.saved("savings") is None
    for bad in ({"decisions": {}}, {"run": "gone", "decisions": {}}, {"run": "..", "decisions": {}}):
        assert "error" in app.post("/save", bad) and "error" in app.post("/commit", bad)
    assert len(used) == 2                                    # a request that names no known run does nothing
