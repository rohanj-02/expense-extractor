"""
web/signoff_app.py — Statement sign-off frontend (stdlib only, 100% offline, local).

A single local web app for the HUMAN sign-off half of Expense Extractor:

  1. ADD a bank statement (PDF / CSV / Excel) in the browser. It is parsed → account resolved →
     matched against Money Manager (read-only) → email-enriched → categorized.
  2. The payments that need a person fill the screen one at a time (web/spotlight.py): the statement line,
     the suggested category, and the proof for it. The local agent (core/agent.py) can look into the rows
     that are still uncertain. It suggests; the person files, changes, skips or leaves out each one.
     Every other payment can be opened the same way from the strip at the bottom, or from the full list.
  3. SIGN OFF once nothing is left to decide. The full list is on screen at that point. Approved rows are
     written into a COPY of the MM DB + a CSV import file. NOTHING auto-commits (docs/design.md, Locked
     decisions); the original .mmbak is never touched; rows already in MM are shown but not added again.

(Email *ingestion* + automatic classification is the other half — handled by the
ingest/autopilot pipeline, not this UI.)

Pages:
    /               the newest month that is not signed off yet, over all its statements
    /run/<id>       one statement
    /statements     every statement, and the form to add one
    /results        the synthetic benchmark (only in the demo)
    /file/<id>      the original statement file of a run

Run:
    python -m web.signoff_app            # http://127.0.0.1:5001/
    python -m web.signoff_app --port 5001
The server binds to 127.0.0.1 only — no data leaves the machine.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import threading
from collections import Counter
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
RUNS_DIR = PROJECT_ROOT / "data" / "runs"

from web import spotlight  # noqa: E402  (after sys.path, like the other late imports here)

_STATE: dict = {"categories": []}     # shared by every request, so never "the open statement": pages name theirs
_SAVING = threading.Lock()            # two tabs may save to one statement at the same moment


# ---------------------------------------------------------------------------
# Data loading (read-only MM categories, staged rows)
# ---------------------------------------------------------------------------

def _load_categories() -> list[dict]:
    """All MM leaf categories (name, uid, parent) from the original DB, read-only."""
    import glob
    files = sorted(glob.glob(str(PROJECT_ROOT / "data" / "*.mmbak")))
    if not files:
        return []
    con = sqlite3.connect(f"file:{files[0]}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT c.ZUID, c.ZNAME, COALESCE(p.ZNAME,'') "
        "FROM ZCATEGORY c LEFT JOIN ZCATEGORY p ON c.ZPUID=p.ZUID "
        "WHERE c.ZISDEL=0 AND c.ZNAME IS NOT NULL AND c.ZNAME<>'' "
        "ORDER BY COALESCE(p.ZNAME, c.ZNAME), c.ZNAME"
    ).fetchall()
    con.close()
    return [{"uid": u, "name": n, "parent": p} for u, n, p in rows]


def _load_staged(run_dir: Path) -> list[dict]:
    path = run_dir / "staged.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    dpath = run_dir / "decisions.json"
    decisions = json.loads(dpath.read_text(encoding="utf-8")) if dpath.exists() else {}
    for r in rows:
        d = decisions.get(r["zuid"])
        if d:
            r["decision"] = d.get("decision", r.get("decision", "pending"))
            if d.get("category_uid"):
                r["final_category_uid"] = d["category_uid"]
                r["final_category"] = d.get("category", r.get("final_category"))
            if d.get("comment"):
                r["signoff_comment"] = d["comment"]
            if d.get("feedback_flags"):
                r["feedback_flags"] = d["feedback_flags"]
    # Show date/time descending then amount — most recent first.
    rows.sort(key=lambda r: (r.get("date_iso", ""), r.get("amount", 0)), reverse=True)
    return rows


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _run_dirs() -> list[Path]:
    """Runs that have something to review, newest first."""
    if not RUNS_DIR.exists():
        return []
    runs = [d for d in RUNS_DIR.iterdir() if (d / "staged.jsonl").exists()]
    return sorted(runs, key=lambda d: (d.stat().st_mtime, d.name), reverse=True)


def _run_report(run_dir: Path) -> dict:
    path = run_dir / "report.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"file": run_dir.name}


def _find_run(run_id) -> Optional[Path]:
    run_dir = RUNS_DIR / Path(str(run_id or "")).name          # no path traversal
    return run_dir if (run_dir / "staged.jsonl").exists() else None


def _month(rows: list[dict]) -> str:
    """The month most of a statement's payments fall in, as YYYY-MM. Card cycles often straddle two."""
    months = Counter(str(r.get("date_iso") or "")[:7] for r in rows)
    return max(months, key=lambda m: (months[m], m)) if months else ""


def _month_name(month: str, year: bool = False) -> str:
    try:
        return f"{date.fromisoformat(month + '-01'):{'%B %Y' if year else '%B'}}"
    except ValueError:
        return "No date"


def _is_signed(run_dir: Path, rows: list[dict]) -> bool:
    """Committed (which always writes the CSV), with no payment left undecided."""
    return (any(run_dir.glob("mm_import_*.csv"))
            and all(r.get("already_in_mm") or r.get("decision") in ("approved", "rejected") for r in rows))


def _current(runs: list[tuple[Path, list[dict]]]) -> list[tuple[Path, list[dict]]]:
    """Without the statements that were added again later. A payment keeps its ID, so a copy is easy to tell."""
    seen, out = set(), []
    for d, rows in runs:                                   # newest first
        ids = {r["zuid"] for r in rows}
        if not ids <= seen:
            out.append((d, rows))
        seen |= ids
    return out


def _demo_summary() -> dict:
    """Written by `make demo`. Its presence is what marks the data on screen as synthetic."""
    path = RUNS_DIR / "demo_summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _render_spotlight(title: str, runs: list[tuple[Path, list[dict]]]) -> str:
    info = [{"id": d.name, "account": str(_run_report(d).get("account") or "?"), "signed": _is_signed(d, rows)} for d, rows in runs]
    payments = [spotlight.payment({"account": i["account"], **r}, d.name) for i, (d, rows) in zip(info, runs) for r in rows]
    return spotlight.spotlight_page(title, info, payments, _STATE["categories"], demo=bool(_demo_summary()))


def _render_home() -> str:
    """The newest month with something left to sign off, or the list of statements when there is none."""
    runs = _current([(d, _load_staged(d)) for d in _run_dirs()])
    unsigned = [(d, rows) for d, rows in runs if not _is_signed(d, rows)]
    if not unsigned:
        return _render_statements("Every statement is signed off." if runs else "")
    month = max(_month(rows) for _, rows in unsigned)
    return _render_spotlight(f"{_month_name(month)} statements", [(d, r) for d, r in unsigned if _month(r) == month])


def _render_run(run_dir: Path) -> str:
    rows = _load_staged(run_dir)
    return _render_spotlight(f"{_run_report(run_dir).get('account') or '?'}, {_month_name(_month(rows))}", [(run_dir, rows)])


def _render_statements(msg: str = "") -> str:
    from core.agent import is_uncertain
    runs = []
    for d in _run_dirs():
        rows, rep = _load_staged(d), _run_report(d)
        runs.append({"id": d.name, "account": str(rep.get("account") or "?"), "period": _month_name(_month(rows), year=True),
                     "payments": len(rows), "signed": _is_signed(d, rows),
                     "left": sum(is_uncertain(r) and r.get("decision") not in ("approved", "rejected") for r in rows)})
    return spotlight.statements_page(runs, msg, demo=bool(_demo_summary()))


def _render_results() -> Optional[str]:
    summary = _demo_summary()
    return spotlight.results_page(summary) if summary.get("agent_benchmark") else None


# ---------------------------------------------------------------------------
# Multipart upload parsing (stdlib only)
# ---------------------------------------------------------------------------

def _parse_multipart_file(body: bytes, content_type: str) -> Optional[tuple[str, bytes]]:
    """Return (filename, bytes) for the first file field, or None."""
    m = re.search(r"boundary=([^;]+)", content_type or "")
    if not m:
        return None
    boundary = m.group(1).strip().strip('"')
    delim = ("--" + boundary).encode()
    for part in body.split(delim):
        part = part.strip(b"\r\n")
        if not part or part == b"--" or b"\r\n\r\n" not in part:
            continue
        head, data = part.split(b"\r\n\r\n", 1)
        head_text = head.decode("utf-8", "replace")
        fnm = re.search(r'filename="([^"]*)"', head_text)
        if fnm and fnm.group(1):
            return fnm.group(1), data.rstrip(b"\r\n")
    return None


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="text/html; charset=utf-8"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _redirect(self, location="/"):
        self.send_response(303)
        self.send_header("Location", location)
        self.end_headers()

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(length) if length else b""

    def _read_json(self) -> dict:
        body = self._read_body()
        return json.loads(body.decode("utf-8")) if body else {}

    def _save_decisions(self, payload: dict) -> tuple[Path, int]:
        """Save to the run the page names, and return that run. No fallback: a guess could hit another statement.

        Only the payments named here change. The rest of the file stays, because another tab may have written it."""
        run_dir = _find_run(payload.get("run"))
        if run_dir is None:
            raise ValueError("this page does not match a statement. Reload it and try again.")
        known = {r["zuid"] for r in _load_staged(run_dir)}
        changes = {z: d for z, d in (payload.get("decisions") or {}).items()
                   if z in known and d.get("decision") in ("approved", "rejected", "pending")}
        path = run_dir / "decisions.json"
        with _SAVING:
            saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            for z, d in changes.items():
                entry = {"decision": d["decision"]}
                if d["decision"] != "pending":
                    entry.update(category_uid=d.get("category_uid", ""), category=d.get("category", ""))
                flags = [f for f in d.get("feedback_flags") or [] if f in spotlight.FLAGS]
                entry.update({k: v for k, v in (("feedback_flags", flags), ("comment", d.get("comment"))) if v})
                if entry == {"decision": "pending"}:
                    saved.pop(z, None)              # undone, and nothing said about it
                else:
                    saved[z] = entry
            if changes:
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
                tmp.replace(path)
        return run_dir, len(changes)

    # ---- GET ----
    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/new"):
            self._send(200, _render_home())
        elif path.startswith("/run/"):
            run_dir = _find_run(path[len("/run/"):])
            if run_dir:
                self._send(200, _render_run(run_dir))
            else:
                self._redirect("/statements")
        elif path == "/statements":
            self._send(200, _render_statements())
        elif path == "/results":
            page = _render_results()
            self._send(200, page) if page else self._redirect("/")
        elif path.startswith("/static/") and path[len("/static/"):] in spotlight.FILES:
            name = path[len("/static/"):]
            self._send(200, (spotlight.STATIC / name).read_bytes(), spotlight.FILES[name])
        elif path.startswith("/file/"):
            self._send_source_file(path[len("/file/"):])
        else:
            self._send(404, "not found")

    def _send_source_file(self, run_id: str):
        """The original statement of a run (uploaded copy, else the drop folder)."""
        run_dir = RUNS_DIR / Path(run_id).name
        name = Path(str(_run_report(run_dir).get("file", ""))).name
        for cand in (run_dir / name, PROJECT_ROOT / "data" / "raw" / "statements_in" / name):
            if name and cand.is_file():
                ctype = "application/pdf" if cand.suffix.lower() == ".pdf" else "text/plain; charset=utf-8"
                self._send(200, cand.read_bytes(), ctype)
                return
        self._send(404, "statement file not found")

    # ---- POST ----
    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            if path == "/upload":
                self._handle_upload()
            elif path == "/save":
                _, n = self._save_decisions(self._read_json())
                self._send(200, json.dumps({"saved": n}), "application/json")
            elif path == "/agent":
                run_dir, _ = self._save_decisions(self._read_json())
                from core.agent import run_agent
                rep = run_agent(run_dir)
                if rep["status"] == "unavailable":
                    rep["error"] = "no local model. Start Ollama and check AGENT_MODEL (see README)."
                self._send(200, json.dumps(rep), "application/json")
            elif path == "/commit":
                run_dir, _ = self._save_decisions(self._read_json())
                from core.commit import run_commit
                summary = run_commit(run_dir)
                self._send(200, json.dumps(summary), "application/json")
            else:
                self._send(404, json.dumps({"error": "not found"}), "application/json")
        except Exception as exc:
            if path in ("/save", "/commit", "/agent"):
                self._send(200, json.dumps({"error": str(exc)}), "application/json")
            else:
                self._send(200, _render_statements(f"Error: {exc}"))

    def _handle_upload(self):
        body = self._read_body()
        parsed = _parse_multipart_file(body, self.headers.get("Content-Type", ""))
        if not parsed:
            self._send(200, _render_statements("No file arrived. Choose a statement and try again."))
            return
        filename, data = parsed
        safe = re.sub(r"[^\w.\-]", "_", filename) or "statement.pdf"

        run_id = "upload_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + Path(safe).stem[:40]
        run_dir = RUNS_DIR / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        fpath = run_dir / safe
        fpath.write_bytes(data)

        from core.pipeline import stage_statement_file
        report = stage_statement_file(fpath, run_dir)
        if report.get("error"):
            self._send(200, _render_statements(f"“{filename}” could not be read: {report['error']}"))
            return
        self._redirect(f"/run/{run_id}")

    def log_message(self, *args):
        pass  # quiet


def main():
    ap = argparse.ArgumentParser(description="Statement sign-off UI")
    ap.add_argument("--port", type=int, default=5001)
    ap.add_argument("--run", default=None, help="Open an existing run dir instead of the upload page")
    args = ap.parse_args()

    _STATE["categories"] = _load_categories()
    url = f"http://127.0.0.1:{args.port}/" + (f"run/{args.run}" if args.run else "")
    print(f"==> Statement sign-off UI — {url}   (Ctrl-C to stop)")
    print(f"    {len(_STATE['categories'])} categories loaded · {len(_run_dirs())} statement(s) ready to review")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
