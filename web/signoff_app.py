"""
web/signoff_app.py — Statement sign-off frontend (stdlib only, 100% offline, local).

A single local web app for the HUMAN sign-off half of Expense Extractor:

  1. UPLOAD a bank statement (PDF / CSV / Excel) in the browser.
  2. It is parsed → account resolved → matched against Money Manager (read-only) →
     email-enriched (from the cached emails) → categorized.
  3. Every transaction is shown for REVIEW: parsed date/amount/account, the raw
     STATEMENT LINE it came from, the predicted category (a full editable picker), the
     tier/confidence, and the ENRICHED EMAIL it matched (subject/sender/snippet) if any.
     Rows that are still uncertain can be investigated by the local agent (core/agent.py),
     which searches past expenses and emails and suggests a category with its evidence.
  4. Approve / reject / re-tag each one, then COMMIT — approved rows are written into a
     COPY of the MM DB + a CSV import file. NOTHING auto-commits (docs/design.md, Locked decisions); the
     original .mmbak is never touched; rows already in MM are revealed but de-duplicated.

(Email *ingestion* + automatic classification is the other half — handled by the
ingest/autopilot pipeline, not this UI.)

Pages:
    /               processed statements (every run with staged rows), the demo summary
                    when present, and the upload form
    /run/<id>       one statement's review: approve / reject / re-tag, save, commit
    /file/<id>      the original statement file of a run

Run:
    python -m web.signoff_app            # http://127.0.0.1:5001/
    python -m web.signoff_app --port 5001
The server binds to 127.0.0.1 only — no data leaves the machine.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sqlite3
import sys
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
RUNS_DIR = PROJECT_ROOT / "data" / "runs"

_STATE: dict = {"categories": []}     # shared by every request, so never "the open statement": pages name theirs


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


_TIER_BADGE = {"A": "#1a7f37", "B": "#9a6700", "C": "#cf222e"}


def _category_options(selected_uid: Optional[str]) -> str:
    # Blank placeholder, SELECTED when the row has no commit-able category (an "unknown"),
    # so the picker never silently defaults to the first category.
    blank_sel = " selected" if not selected_uid else ""
    out = [f'<option value=""{blank_sel}>— pick a category —</option>']
    for c in _STATE["categories"]:
        label = f'{c["parent"]} › {c["name"]}' if c["parent"] else c["name"]
        sel = " selected" if c["uid"] == selected_uid else ""
        out.append(f'<option value="{html.escape(c["uid"])}"{sel}>{html.escape(label)}</option>')
    return "".join(out)


# Feedback flag definitions: id → (emoji, short label).
# The agent reads these from decisions.json to understand what the human flagged.
_FEEDBACK_FLAGS = [
    ("wrong_category",  "🏷", "Wrong category"),
    ("wrong_email",     "✉", "Wrong email match"),
    ("wrong_amount",    "💰", "Wrong amount/type"),
    ("add_rule",        "📏", "Needs a rule"),
    ("add_alias",       "🔗", "Needs merchant alias"),
]


def _render_feedback_flags(r: dict) -> str:
    """Render clickable flag chips for one row. Pre-select any flags saved earlier."""
    active = set(r.get("feedback_flags") or [])
    parts = []
    for fid, emoji, label in _FEEDBACK_FLAGS:
        on = " on" if fid in active else ""
        parts.append(
            f'<span class="flag{on}" data-flag="{fid}" title="{html.escape(label)}" '
            f'onclick="toggleFlag(this)">{emoji}</span>'
        )
    return "".join(parts)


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


def _pct(x) -> str:
    return "—" if x is None else f"{x * 100:.0f}%"


def _render_summary() -> str:
    """KPI tiles from data/runs/demo_summary.json (written by `make demo`), if present."""
    path = RUNS_DIR / "demo_summary.json"
    if not path.exists():
        return ""
    s = json.loads(path.read_text(encoding="utf-8"))
    m, ag = s.get("metrics", {}), s.get("agent", {})
    correct = sum(x.get("correct", 0) for x in s.get("statements", []))
    scored = sum(x.get("scored", 0) for x in s.get("statements", []))
    tiles = [
        (str(s.get("statement_rows", "—")), "statement rows parsed",
         f'from {s.get("world", {}).get("statements", "?")} PDFs; the card one is reconciled to its totals'),
        (f'{s.get("emails_linked", "—")} / {s.get("emails", "—")}', "emails linked to a row",
         f'{s.get("expenses_created_by_email", 0)} expenses created by email: statements are the truth'),
        (f"{correct} / {scored}", "rows right before review", "unknowns are flagged, never guessed"),
        (f'{ag.get("suggested", 0)} / {ag.get("investigated", 0)}', "uncertain rows with an agent suggestion",
         f'{ag.get("suggested_right", 0)} right; it only suggests, you decide'),
        (_pct(m.get("category_accuracy")), "category accuracy", f'sealed holdout, n={m.get("evaluated", "?")}'),
        (_pct(m.get("tier_a_precision")), "tier-A precision", "the rows a reviewer may wave through"),
        (_pct(m.get("match_f1")), "email match F1",
         f'precision {_pct(m.get("match_precision"))}, recall {_pct(m.get("match_recall"))}'),
    ]
    cells = "".join(f'<div class="kpi"><div class="kv">{html.escape(v)}</div>'
                    f'<div class="kl">{html.escape(l)}</div><div class="ks">{html.escape(sub)}</div></div>'
                    for v, l, sub in tiles)
    bench = _render_benchmark(s["agent_benchmark"], s.get("agent_first_benchmark")) if s.get("agent_benchmark") else ""
    return ('<section class="card"><h2>Demo run: synthetic data</h2>'
            f'<p class="sub">Two mock statements and {s.get("emails", "some")} emails went through the real pipeline. '
            'Open a statement below to review it row by row.</p>'
            f'<div class="kpis">{cells}</div></section>' + bench)


def _render_runs() -> str:
    rows = []
    for d in _run_dirs():
        rep = _run_report(d)
        staged = _load_staged(d)
        n_unknown = sum(1 for r in staged if r.get("needs_review") and not r.get("final_category_uid"))
        n_xfer = sum(1 for r in staged if r.get("is_transfer"))
        n_mm = sum(1 for r in staged if r.get("already_in_mm"))
        n_email = sum(1 for r in staged if r.get("email_matched"))
        n_done = sum(1 for r in staged if r.get("decision") in ("approved", "rejected"))
        rows.append(
            f'<tr><td><a href="/run/{html.escape(d.name)}"><b>{html.escape(str(rep.get("account") or "?"))}</b></a>'
            f'<div class="sub">{html.escape(str(rep.get("file", d.name)))}</div></td>'
            f'<td class="amt">{len(staged)}</td><td class="amt">{n_email}</td><td class="amt">{n_xfer}</td>'
            f'<td class="amt">{n_mm}</td><td class="amt">{n_unknown}</td><td class="amt">{n_done}</td>'
            f'<td><a class="btn" href="/run/{html.escape(d.name)}">Review →</a></td></tr>')
    if not rows:
        return ""
    return ('<section class="card"><h2>Statements</h2><table class="runs"><thead><tr>'
            '<th>Account / file</th><th class="amt">rows</th><th class="amt">with email</th>'
            '<th class="amt">transfers</th><th class="amt">already in MM</th><th class="amt">to tag</th>'
            '<th class="amt">signed off</th><th></th></tr></thead><tbody>' + "".join(rows) +
            '</tbody></table></section>')


def _render_home(msg: str = "") -> str:
    banner = f'<div class="err">{html.escape(msg)}</div>' if msg else ""
    return (_HOME_PAGE.replace("{{MSG}}", banner).replace("{{SUMMARY}}", _render_summary())
            .replace("{{RUNS}}", _render_runs()))


def _render_upload(msg: str = "") -> str:
    return _render_home(msg)


def _render_email_cell(r: dict) -> str:
    if not r.get("email_matched"):
        return '<span class="noemail">— no email —</span>'
    frm = html.escape(str(r.get("email_from") or "")[:48])
    subj = html.escape(str(r.get("email_subject") or "")[:90])
    snip = html.escape(str(r.get("email_snippet") or "")[:160])
    days = r.get("email_days_apart")
    when = f' · ±{days}d' if days is not None else ""
    edate = html.escape(str(r.get("email_date") or ""))
    return (f'<div class="email"><div class="efrom">✉ {frm}{when}</div>'
            f'<div class="esubj">{subj}</div>'
            f'<div class="esnip">{snip}</div>'
            f'<div class="edate">{edate}</div></div>')


def _render_benchmark(b: dict, first: dict | None = None) -> str:
    """The agent benchmark (demo/benchmark.py). Always labelled as synthetic: it is not a real-world score.
    `first`: the same test set when only a few keyword rules run before the agent."""
    def bar(label: str, share: float, right: int, cls: str) -> str:
        return (f'<div class="bar"><span class="bl">{label}</span><span class="track"><span class="fill {cls}" '
                f'style="width:{share * 100:.0f}%"></span></span><b>{_pct(share)}</b>'
                f'<span class="sub">{right} of {b["rows"]}</span></div>')
    words = {"familiar": "A merchant from the history", "receipt": "New merchant; an email shows what was bought",
             "mixed": "Marketplace filed in different ways; the receipt decides",
             "renamed": "Known payee under another name; past expenses explain it",
             "no evidence": "Nothing explains it: the agent should say so"}
    rows = "".join(f'<tr><td>{html.escape(words.get(k, k))}</td><td class="amt">{v["rows"]}</td>'
                   f'<td class="amt">{v["right_before"]}</td><td class="amt"><b>{v["right_after"]}</b></td></tr>'
                   for k, v in (b.get("by_kind") or {}).items())
    return ('<section class="card"><h2>What the agent adds <span class="synth">synthetic demo data</span></h2>'
            f'<p class="sub">Test accuracy on {b["rows"]} invented June expenses, after learning from {b["train_rows"]} invented '
            'ones from January to May. The data was written to show what the agent can do, so this is '
            '<b>not a real-world score</b>; the README reports real-data results separately.</p>'
            + (bar("Keyword rules alone", first["accuracy_before"], first["correct_before"], "off")
               + bar("Keyword rules, then agent", first["accuracy_after"], first["correct_after"], "on") if first else "")
            + bar("Categorizer alone" + (" (learns, no LLM)" if first else ""), b["accuracy_before"], b["correct_before"], "off")
            + bar("Categorizer, then agent" if first else "With the agent's suggestions", b["accuracy_after"], b["correct_after"], "on") +
            '<table class="runs bench"><thead><tr><th>Kind of test row</th><th class="amt">rows</th>'
            f'<th class="amt">right alone</th><th class="amt">right with agent</th></tr></thead><tbody>{rows}</tbody></table>'
            f'<p class="sub">Model: {html.escape(str(b.get("model")))}, replayed from a recording; its searches run for real. '
            'Data: <code>demo/benchmark/</code></p></section>')


_TOOL_WORDS = {"first_look": "first look", "search_past_expenses": "past expenses", "search_emails": "emails",
               "nearby_transactions": "nearby transactions", "suggest_category": "suggestion"}


def _render_agent(r: dict) -> str:
    """What the agent (core/agent.py) found for this row: a suggestion to accept, or why there is none.
    Everything it says is escaped: it can quote email text."""
    a = r.get("agent")
    if not a:
        return ""
    def step(s: dict) -> str:
        if s.get("tool") == "first_look":
            return f'<li>first look: {s.get("matches", 0)} receipts and past expenses</li>'
        what = ", ".join(str(v) for v in (s.get("args") or {}).values() if v not in ("", None))
        found = s.get("error") or f'{s.get("matches", 0)} found'
        return f'<li>{_TOOL_WORDS.get(s.get("tool"), "?")}: {html.escape(what or "all")} → {html.escape(str(found))}</li>'
    steps = a.get("steps") or []
    trail = (f'<details><summary>{len(steps)} step{"" if len(steps) == 1 else "s"} · '
             f'{html.escape(str(a.get("model") or ""))}</summary><ol>{"".join(map(step, steps))}</ol></details>')
    reason = f'<div class="areason">{html.escape(str(a.get("reason") or ""))}</div>'
    second = a.get("second") or {}
    if second and not any(e.get("id") == "D1" for e in a.get("evidence") or []):
        same = second.get("category") == a.get("category")
        reason += (f'<div class="areason">Second model: {"the same" if same else html.escape(str(second.get("category")))}, '
                   f'{float(second.get("p") or 0):.0%} sure</div>')
    if a.get("status") != "suggested":
        head = "Agent failed" if a.get("status") == "error" else "Agent: no suggestion"
        return f'<div class="agent none"><b>{head}</b>{reason}{trail}</div>'
    cited = "".join(f'<li><b>{html.escape(e["kind"])}</b> {html.escape(e["text"][:140])}</li>'
                    for e in a.get("evidence") or [])
    says = "agrees with" if a.get("category_uid") and a["category_uid"] == r.get("final_category_uid") else "suggests"
    return (f'<div class="agent"><div>Agent {says} <b>{html.escape(str(a["category"]))}</b> '
            f'<span class="conf {html.escape(str(a["confidence"]))}">{html.escape(str(a["confidence"]))}</span> '
            f'<button class="use" data-uid="{html.escape(str(a.get("category_uid") or ""))}" '
            f'onclick="useSuggestion(this)">Use</button></div>'
            f'{reason}<ul>{cited}</ul>{trail}</div>')


def _render_review(run_dir: Path) -> str:
    from core.agent import needs_agent
    staged = _load_staged(run_dir)
    rep = _run_report(run_dir)
    n = len(staged)
    n_new = sum(1 for r in staged if not r.get("already_in_mm"))
    n_mm = sum(1 for r in staged if r.get("already_in_mm"))
    n_unknown = sum(1 for r in staged if r.get("needs_review") and not r.get("final_category_uid"))
    n_email = sum(1 for r in staged if r.get("email_matched"))
    # A merchant filed in different ways before is never waved through in bulk, even on an exact match.
    n_a = sum(1 for r in staged if r["tier_abc"] == "A" and not r.get("already_in_mm") and not r.get("contested"))

    rows_html = []
    for r in staged:
        badge = _TIER_BADGE.get(r["tier_abc"], "#57606a")
        in_mm = bool(r.get("already_in_mm"))
        needs_tag = bool(r.get("needs_review")) and not r.get("final_category_uid")
        transfer = ' <span class="xfer">⇄ transfer</span>' if r.get("is_transfer") else ""
        unkflag = ' <span class="needtag">⚠ unknown — tag me</span>' if needs_tag else ""
        mmflag = ' <span class="mmpill">✓ already in MM</span>' if in_mm else ""
        mixed = ' <span class="roll">filed in different ways before</span>' if r.get("contested") else ""
        rolled = (f' <span class="roll">↑ from {html.escape(str(r.get("rolled_up_from")))}</span>'
                  if r.get("rolled_up_from") else "")
        decision = r.get("decision", "pending")
        cls = "row " + decision + (" needtag" if needs_tag else "") + (" inmm" if in_mm else "")
        amt = r.get("amount", 0)
        rows_html.append(f"""
        <tr data-zuid="{html.escape(r['zuid'])}" data-tier="{r['tier_abc']}" data-contested="{'1' if r.get('contested') else '0'}"
            data-needtag="{'1' if needs_tag else '0'}" data-inmm="{'1' if in_mm else '0'}" class="{cls}">
          <td class="dt">{html.escape(r.get('date_iso',''))}<br>
              <span class="acct">{html.escape(r.get('account',''))}</span></td>
          <td class="amt">₹{amt:,.2f}<br><span class="ty">{html.escape(r.get('type',''))}</span></td>
          <td class="desc"><div class="line">{html.escape(r.get('descriptor',''))}</div>
              {mmflag}{transfer}{unkflag}{mixed}{rolled}
              <div class="rat">{html.escape(r.get('rationale',''))}</div></td>
          <td class="cat">
            <select class="catsel">{_category_options(r.get('final_category_uid'))}</select>
            <span class="badge" style="background:{badge}">{html.escape(r['tier'])}·{r['tier_abc']} {r.get('confidence',0):.2f}</span>
            {_render_agent(r)}
          </td>
          <td class="em">{_render_email_cell(r)}</td>
          <td class="fb">
            <div class="flags">{_render_feedback_flags(r)}</div>
            <textarea class="cmtbox" placeholder="Note…" rows="1">{html.escape(r.get('signoff_comment', ''))}</textarea>
          </td>
          <td class="act">
            <button class="appr" onclick="setDecision(this,'approved')">✓</button>
            <button class="rej"  onclick="setDecision(this,'rejected')">✕</button>
            <div class="state">{decision}</div>
          </td>
        </tr>""")
    table = "\n".join(rows_html) or '<tr><td colspan="7">Nothing parsed.</td></tr>'
    return (_REVIEW_PAGE
            .replace("{{FILE}}", html.escape(str(rep.get("file", run_dir.name))))
            .replace("{{ACCOUNT}}", html.escape(str(rep.get("account") or "?")))
            .replace("{{N}}", str(n)).replace("{{NNEW}}", str(n_new))
            .replace("{{NMM}}", str(n_mm)).replace("{{NUNK}}", str(n_unknown))
            .replace("{{NEMAIL}}", str(n_email)).replace("{{NA}}", str(n_a))
            .replace("{{NAGENT}}", str(sum((r.get("agent") or {}).get("status") == "suggested" for r in staged)))
            .replace("{{INVESTIGATE}}", _investigate_button(sum(map(needs_agent, staged))))
            .replace("{{RUN_JS}}", json.dumps(run_dir.name).replace("<", "\\u003c"))
            .replace("{{RUN}}", html.escape(run_dir.name))
            .replace("{{ROWS}}", table))


def _investigate_button(n: int) -> str:
    return (f'<button class="ghost" id="investigate" onclick="investigate({n})">Investigate uncertain ({n})</button>'
            if n else "")


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

_STYLE = """
 body{font:14px -apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f6f8fa;color:#1f2328}
 header{position:sticky;top:0;background:#fff;border-bottom:1px solid #d0d7de;padding:10px 18px;
   display:flex;gap:10px;align-items:center;z-index:5;flex-wrap:wrap}
 header h1{font-size:15px;margin:0}
 .sub{color:#57606a;font-size:12px}
 .pill{border-radius:11px;padding:2px 9px;font-size:12px;white-space:nowrap}
 .pnew{background:#dafbe1;color:#116329}.pmm{background:#eaeef2;color:#57606a}
 .punk{background:#fff1c2;color:#7a5c00}.pem{background:#ddf4ff;color:#0550ae}
 button{cursor:pointer;border:1px solid #d0d7de;border-radius:6px;background:#fff;padding:5px 10px;font-size:13px}
 .primary{background:#1f883d;color:#fff;border-color:#1a7f37}.ghost{background:#f6f8fa}
 a.btn{text-decoration:none;color:#1f2328}
 table{border-collapse:collapse;width:100%;background:#fff}
 td{border-bottom:1px solid #eaeef2;padding:9px 11px;vertical-align:top}
 th{text-align:left;padding:8px 11px;font-size:12px;color:#57606a;border-bottom:1px solid #d0d7de;position:sticky;top:49px;background:#fff}
 .amt{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
 .ty{color:#8c959f;font-size:11px}
 .dt{white-space:nowrap}.acct{color:#8c959f;font-size:12px}
 .desc{max-width:330px}.line{font-weight:600;word-break:break-word}
 .rat{color:#8c959f;font-size:11px;margin-top:3px}
 .catsel{max-width:230px;padding:3px}
 .badge{color:#fff;font-size:11px;padding:1px 6px;border-radius:10px;margin-left:6px;white-space:nowrap}
 .em{max-width:300px;font-size:12px}
 .email{background:#f6f8ff;border:1px solid #d8e0f5;border-radius:6px;padding:6px 8px}
 .efrom{color:#0550ae;font-weight:600}.esubj{margin-top:2px}.esnip{color:#57606a;margin-top:2px}
 .edate{color:#8c959f;font-size:11px;margin-top:2px}.noemail{color:#b0b6bd}
 .xfer{color:#8250df;font-size:12px}.roll{color:#9a6700;font-size:11px}
 .needtag{color:#9a6700;font-size:12px;font-weight:600}
 .mmpill{background:#eaeef2;color:#57606a;font-size:11px;border-radius:9px;padding:1px 7px}
 .fb{min-width:150px;max-width:170px}
 .flags{display:flex;flex-wrap:nowrap;gap:3px;margin-bottom:5px}
 .flag{font-size:12px;padding:1px 5px;border-radius:12px;border:1px solid #d0d7de;background:#f6f8fa;cursor:pointer;
   user-select:none;transition:all .15s;white-space:nowrap}
 .flag:hover{border-color:#0969da;background:#ddf4ff}
 .flag.on{background:#0969da;color:#fff;border-color:#0550ae}
 .cmtbox{width:100%;font:12px -apple-system,Segoe UI,Roboto,sans-serif;border:1px solid #d0d7de;border-radius:6px;padding:5px 7px;resize:vertical;color:#1f2328;background:#f6f8fa}
 .cmtbox:focus{outline:none;border-color:#0969da;background:#fff;box-shadow:0 0 0 3px rgba(9,105,218,.15)}
 .cmtbox::placeholder{color:#8c959f}
 .act{white-space:nowrap}.appr{color:#1a7f37}.rej{color:#cf222e}
 .state{font-size:11px;color:#8c959f;margin-top:4px}
 tr.approved{background:#e9f6ec}tr.rejected{background:#fbe9e9;opacity:.6}
 tr.needtag{background:#fff8e6}tr.needtag.approved{background:#e9f6ec}
 tr.inmm{opacity:.62}
 .agent{margin-top:8px;max-width:330px;font-size:12px;font-weight:400;color:#1f2328;background:#fbf7ff;border:1px solid #dcc9f7;border-radius:6px;padding:7px 9px}
 .agent.none{background:#f6f8fa;border-color:#d8dee4;color:#57606a}
 .agent ul,.agent ol{margin:4px 0 0;padding-left:16px;color:#57606a}.areason{margin-top:3px}
 .agent details{margin-top:4px;color:#57606a}.agent summary{cursor:pointer}
 .conf{border-radius:9px;padding:0 7px;font-size:11px;background:#eaeef2;color:#57606a}
 .conf.high{background:#dafbe1;color:#116329}.conf.medium{background:#fff1c2;color:#7a5c00}
 .use{padding:1px 9px;font-size:12px;border-color:#8250df;color:#8250df}.use.on{background:#8250df;color:#fff}
 .pag{background:#f3e8ff;color:#6639ba}
 #msg{padding:6px 12px;border-radius:6px}
 .drop{max-width:560px;margin:50px auto;background:#fff;border:1px solid #d0d7de;border-radius:12px;padding:34px;text-align:center}
 .drop h1{font-size:19px}.drop p{color:#57606a}
 .err{max-width:560px;margin:14px auto;background:#fff8c5;border:1px solid #e6c84d;border-radius:8px;padding:10px 14px;color:#7a5c00}
 input[type=file]{margin:18px 0}
 .home{max-width:1040px;margin:22px auto;padding:0 16px;display:flex;flex-direction:column;gap:16px}
 .card{background:#fff;border:1px solid #d0d7de;border-radius:12px;padding:18px 20px}
 .card h2{font-size:16px;margin:0 0 6px}
 .card.drop{max-width:none;margin:0;text-align:left}
 .kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(125px,1fr));gap:10px;margin-top:12px}
 .kpi{border:1px solid #eaeef2;border-radius:10px;padding:10px 12px;background:#f6f8fa}
 .kv{font-size:22px;font-weight:650;font-variant-numeric:tabular-nums}
 .kl{font-size:12px;font-weight:600;margin-top:2px}.ks{font-size:11px;color:#57606a;margin-top:3px}
 table.runs td,table.runs th{position:static}
 .synth{background:#fff1c2;color:#7a5c00;border-radius:11px;padding:2px 9px;font-size:12px;font-weight:600;margin-left:6px}
 .bar{display:flex;align-items:center;gap:10px;margin:10px 0}.bl{width:230px;font-size:13px}
 .bar b{width:48px;text-align:right;font-variant-numeric:tabular-nums}.bar .sub{width:80px}
 .track{flex:1;height:14px;background:#eaeef2;border-radius:7px;overflow:hidden}
 .fill{display:block;height:100%}.fill.off{background:#8c959f}.fill.on{background:#8250df}
 .bench{margin-top:14px}.bench td{padding:6px 11px}
 table.runs a{color:#0969da;text-decoration:none}
 .legend{font-size:12px;color:#57606a;padding:8px 18px;background:#fff;border-bottom:1px solid #eaeef2}
 .lg{color:#fff;border-radius:8px;padding:0 6px;font-size:11px}.lg.a{background:#1a7f37}
 .lg.b{background:#9a6700}.lg.c{background:#cf222e}
 code{background:#eaeef2;border-radius:4px;padding:1px 5px;font-size:12px}
"""

_HOME_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<title>Expense Extractor — Sign-off</title><style>""" + _STYLE + """</style></head><body>
<header><h1>Expense Extractor — statement sign-off</h1>
  <span class="sub">local · read-only on your data · nothing auto-commits</span></header>
{{MSG}}
<main class="home">
{{SUMMARY}}
{{RUNS}}
<section class="card drop">
  <h2>Upload a statement</h2>
  <p>PDF, CSV or Excel. It is parsed locally, matched against Money Manager, email-enriched,
     and shown transaction by transaction for your sign-off. In the demo, try the files in
     <code>demo/sample_data/statements/</code>.</p>
  <form method="POST" action="/upload" enctype="multipart/form-data">
    <input type="file" name="statement" accept=".pdf,.csv,.xlsx,.xls" required><br>
    <button class="primary" type="submit">Parse &amp; review →</button>
  </form>
</section>
</main></body></html>"""

_REVIEW_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<title>Sign-off — {{FILE}}</title><style>""" + _STYLE + """</style></head><body>
<header>
  <h1>{{ACCOUNT}}</h1>
  <span class="sub">{{FILE}}</span>
  <span class="pill pnew">{{NNEW}} new</span>
  <span class="pill pmm">{{NMM}} already in MM</span>
  <span class="pill punk">{{NUNK}} unknown → tag</span>
  <span class="pill pem">{{NEMAIL}} email-enriched</span>
  <span class="pill pag">{{NAGENT}} suggested by agent</span>
  <span id="msg"></span>
  <span style="flex:1"></span>
  <a class="btn ghost" href="/">← All statements</a>
  <a class="btn ghost" href="/file/{{RUN}}" target="_blank">View statement</a>
  <button class="ghost" onclick="filterUnknown()">Show unknown</button>
  {{INVESTIGATE}}
  <button class="ghost" onclick="approveTierA()">Approve new Tier-A ({{NA}})</button>
  <button onclick="save()">Save</button>
  <button class="primary" onclick="commit()">Save &amp; Commit</button>
</header>
<div class="legend">Confidence tiers: <b class="lg a">A</b> exact match with your history or an
 alias you confirmed · <b class="lg b">B</b> a rule, merchant token or close neighbour ·
 <b class="lg c">C</b> low confidence: the default is rolled up to the parent category for you to narrow.
 For uncertain rows an <b>agent</b> can search your past expenses and emails and suggest a category;
 "Use" only fills the picker. Nothing is committed until you approve it.</div>
<table>
 <thead><tr><th>Date / Account</th><th>Amount</th><th>Statement entry</th>
   <th>Category</th><th>Enriched email</th><th>Feedback</th><th>Sign-off</th></tr></thead>
 <tbody>{{ROWS}}</tbody>
</table>
<script>
const RUN={{RUN_JS}};
function setDecision(btn,val){let tr=btn.closest('tr');tr.dataset.decision=val;
  tr.classList.remove('approved','rejected');tr.classList.add(val);
  tr.querySelector('.state').textContent=val;}
function approveTierA(){document.querySelectorAll('tr.row').forEach(tr=>{
  if(tr.dataset.tier==='A' && tr.dataset.inmm!=='1' && tr.dataset.contested!=='1'){tr.dataset.decision='approved';
  tr.classList.add('approved');tr.querySelector('.state').textContent='approved';}});}
let _unkOnly=false;
function filterUnknown(){_unkOnly=!_unkOnly;document.querySelectorAll('tr.row').forEach(tr=>{
  tr.style.display=(_unkOnly && tr.dataset.needtag!=='1')?'none':'';});}
function untaggedApproved(){let n=0;document.querySelectorAll('tr.row').forEach(tr=>{
  let dec=tr.dataset.decision||tr.querySelector('.state').textContent;
  if(dec==='approved' && !tr.querySelector('.catsel').value)n++;});return n;}
function useSuggestion(btn){let sel=btn.closest('tr').querySelector('.catsel');
  sel.value=btn.dataset.uid;btn.classList.add('on');btn.textContent='Used';}
async function investigate(n){let b=document.getElementById('investigate');b.disabled=true;
  b.textContent='Investigating '+n+' rows…';let j=await post('/agent');
  if(j.error){flash('Agent: '+j.error,false);b.disabled=false;b.textContent='Try again ('+n+')';return;}
  location.reload();}
function toggleFlag(el){el.classList.toggle('on');}
function collect(){let d={};document.querySelectorAll('tr.row').forEach(tr=>{
  let z=tr.dataset.zuid,dec=tr.dataset.decision||tr.querySelector('.state').textContent;
  let sel=tr.querySelector('.catsel'),cmt=tr.querySelector('.cmtbox').value.trim();
  let flags=[];tr.querySelectorAll('.flag.on').forEach(f=>flags.push(f.dataset.flag));
  let o={decision:dec,category_uid:sel.value,category:sel.options[sel.selectedIndex].text};
  if(flags.length)o.feedback_flags=flags;
  if(cmt)o.comment=cmt;d[z]=o;});
  return d;}
async function post(url){let r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({run:RUN,decisions:collect()})});return r.json();}
function flash(t,ok){let m=document.getElementById('msg');m.textContent=t;
  m.style.background=ok?'#e9f6ec':'#fff8c5';}
async function save(){let j=await post('/save');
  if(j.error){flash('Error: '+j.error,false);return;}
  flash('Saved '+j.saved+' decisions',true);}
async function commit(){let u=untaggedApproved();
  let m='Commit approved rows to a COPY of the MM DB + CSV? (already-in-MM rows are auto-skipped)';
  if(u)m=u+' approved row(s) are still UNKNOWN (no category) and will be SKIPPED. Continue?';
  if(!confirm(m))return;
  let j=await post('/commit');
  if(j.error){flash('Error: '+j.error,false);return;}
  flash('Committed '+j.db_inserted+' → '+(j.csv||'').split('/').pop()+
  '  (dup '+j.skipped_duplicate+', incomplete '+j.skipped_incomplete+')',true);}
</script></body></html>"""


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
        """Save to the run the page names, and return that run. No fallback: a guess could hit another statement."""
        run_dir = _find_run(payload.get("run"))
        if run_dir is None:
            raise ValueError("this page does not match a statement. Reload it and try again.")
        decisions = payload.get("decisions", {})
        clean = {}
        for z, d in decisions.items():
            if d.get("decision") in ("approved", "rejected"):
                entry = {"decision": d["decision"],
                         "category_uid": d.get("category_uid", ""),
                         "category": d.get("category", "")}
                if d.get("feedback_flags"):
                    entry["feedback_flags"] = d["feedback_flags"]
                if d.get("comment"):
                    entry["comment"] = d["comment"]
                clean[z] = entry
        (run_dir / "decisions.json").write_text(
            json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
        return run_dir, len(clean)

    # ---- GET ----
    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/new"):
            self._send(200, _render_home())
        elif path.startswith("/run/"):
            run_dir = _find_run(path[len("/run/"):])
            if run_dir:
                self._send(200, _render_review(run_dir))
            else:
                self._redirect("/")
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
                self._send(200, _render_upload(f"Error: {exc}"))

    def _handle_upload(self):
        body = self._read_body()
        parsed = _parse_multipart_file(body, self.headers.get("Content-Type", ""))
        if not parsed:
            self._send(200, _render_upload("No file received. Pick a statement and try again."))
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
            self._send(200, _render_upload(f"Could not process “{filename}”: {report['error']}"))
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
