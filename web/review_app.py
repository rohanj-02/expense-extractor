"""
web/review_app.py — Phase 3 local human sign-off UI (stdlib only, 100% offline).

Serves a single localhost page listing every STAGED transaction with its predicted
category, tier/confidence, rationale and email enrichment, and lets you Approve /
Reject / re-categorize each one before commit. Nothing is auto-committed: a row is
only written on commit if you explicitly approve it here.

Run:
    python -m web.review_app            # latest run, http://127.0.0.1:5000/
    python -m web.review_app --run <id> --port 5000

Endpoints:
    GET  /            → review page (server-rendered from <run>/staged.jsonl)
    POST /save        → persist decisions to <run>/decisions.json
    POST /commit      → save decisions, then run core.commit, return summary

No data leaves the machine; the server binds to 127.0.0.1 only.
"""

from __future__ import annotations

import argparse
import glob
import html
import json
import sqlite3
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).parent.parent
RUNS_DIR = PROJECT_ROOT / "data" / "runs"

_STATE: dict = {"run_dir": None, "categories": []}


def _latest_run() -> Optional[Path]:
    runs = sorted(RUNS_DIR.glob("*/"), reverse=True)
    return Path(runs[0]) if runs else None


def _load_categories() -> list[dict]:
    """All MM leaf categories (name, uid, parent) from the original DB, read-only."""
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
    decisions = {}
    dpath = run_dir / "decisions.json"
    if dpath.exists():
        decisions = json.loads(dpath.read_text(encoding="utf-8"))
    for r in rows:
        d = decisions.get(r["zuid"])
        if d:
            r["decision"] = d.get("decision", r.get("decision", "pending"))
            if d.get("category_uid"):
                r["final_category_uid"] = d["category_uid"]
                r["final_category"] = d.get("category", r.get("final_category"))
    return rows


_TIER_BADGE = {"A": "#1a7f37", "B": "#9a6700", "C": "#cf222e"}


def _category_options(selected_uid: Optional[str]) -> str:
    # Leading blank placeholder. It is SELECTED whenever the row has no commit-able
    # category (an "unknown") so the picker never silently defaults to the first real
    # category — the human must actively choose, and an untagged row stays uncommittable.
    blank_sel = " selected" if not selected_uid else ""
    out = [f'<option value=""{blank_sel}>— pick a category —</option>']
    for c in _STATE["categories"]:
        label = f'{c["parent"]} › {c["name"]}' if c["parent"] else c["name"]
        sel = " selected" if c["uid"] == selected_uid else ""
        out.append(f'<option value="{html.escape(c["uid"])}"{sel}>{html.escape(label)}</option>')
    return "".join(out)


def _render(run_dir: Path) -> str:
    staged = _load_staged(run_dir)
    n = len(staged)
    n_a = sum(1 for r in staged if r["tier_abc"] == "A")
    # "unknown" rows still awaiting a human tag (needs_review and not yet tagged).
    n_unknown = sum(1 for r in staged if r.get("needs_review") and not r.get("final_category_uid"))
    rows_html = []
    for r in staged:
        badge = _TIER_BADGE.get(r["tier_abc"], "#57606a")
        enrich = ""
        if r.get("email_context"):
            enrich = f'<div class="enrich">✉ {html.escape(str(r["email_context"])[:80])}</div>'
        transfer = ' <span class="xfer">⇄ transfer</span>' if r.get("is_transfer") else ""
        needs_tag = bool(r.get("needs_review")) and not r.get("final_category_uid")
        flag = ' <span class="needtag">⚠ unknown — tag me</span>' if needs_tag else ""
        decision = r.get("decision", "pending")
        row_cls = f"row {decision}" + (" needtag" if needs_tag else "")
        rows_html.append(f"""
        <tr data-zuid="{html.escape(r['zuid'])}" data-tier="{r['tier_abc']}" data-needtag="{'1' if needs_tag else '0'}" class="{row_cls}">
          <td class="dt">{html.escape(r['date_iso'])}<br><span class="acct">{html.escape(r.get('account',''))}</span></td>
          <td class="amt">{r['amount']:.2f}</td>
          <td class="desc">{html.escape(r.get('descriptor',''))}{transfer}{flag}{enrich}
              <div class="rat">{html.escape(r.get('rationale',''))}</div></td>
          <td class="cat">
            <select class="catsel">{_category_options(r.get('final_category_uid'))}</select>
            <span class="badge" style="background:{badge}">{r['tier']}·{r['tier_abc']} {r['confidence']:.2f}</span>
          </td>
          <td class="act">
            <button class="appr" onclick="setDecision(this,'approved')">✓</button>
            <button class="rej"  onclick="setDecision(this,'rejected')">✕</button>
            <span class="state">{decision}</span>
          </td>
        </tr>""")
    table = "\n".join(rows_html) or '<tr><td colspan="5">Nothing staged. Run <code>make stage</code>.</td></tr>'
    return _PAGE.replace("{{RUN}}", html.escape(run_dir.name)) \
               .replace("{{N}}", str(n)).replace("{{NA}}", str(n_a)) \
               .replace("{{NUNK}}", str(n_unknown)) \
               .replace("{{ROWS}}", table)


_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Expense Extractor — Review</title>
<style>
 body{font:14px -apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f6f8fa;color:#1f2328}
 header{position:sticky;top:0;background:#fff;border-bottom:1px solid #d0d7de;padding:12px 20px;display:flex;gap:12px;align-items:center;z-index:5}
 header h1{font-size:16px;margin:0;flex:1}
 button{cursor:pointer;border:1px solid #d0d7de;border-radius:6px;background:#fff;padding:5px 10px;font-size:13px}
 .primary{background:#1f883d;color:#fff;border-color:#1a7f37}
 .ghost{background:#f6f8fa}
 table{border-collapse:collapse;width:100%;background:#fff}
 td{border-bottom:1px solid #eaeef2;padding:8px 10px;vertical-align:top}
 th{text-align:left;padding:8px 10px;font-size:12px;color:#57606a;border-bottom:1px solid #d0d7de}
 .amt{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
 .dt{white-space:nowrap;color:#1f2328}.acct{color:#8c959f;font-size:12px}
 .desc{max-width:420px}.rat{color:#8c959f;font-size:11px;margin-top:3px}
 .enrich{color:#0969da;font-size:12px;margin-top:2px}.xfer{color:#8250df;font-size:12px}
 .catsel{max-width:240px;padding:3px}
 .badge{color:#fff;font-size:11px;padding:1px 6px;border-radius:10px;margin-left:6px;white-space:nowrap}
 .act{white-space:nowrap}.appr{color:#1a7f37}.rej{color:#cf222e}
 .state{font-size:11px;color:#8c959f;margin-left:6px}
 tr.approved{background:#e9f6ec}tr.rejected{background:#fbe9e9;opacity:.6}
 tr.needtag{background:#fff8e6}tr.needtag.approved{background:#e9f6ec}
 .needtag{color:#9a6700;font-size:12px;font-weight:600}
 .unkpill{background:#fff1c2;color:#7a5c00;border:1px solid #e6c84d;border-radius:10px;padding:2px 8px;font-size:12px}
 #msg{padding:6px 12px;border-radius:6px}
</style></head><body>
<header>
  <h1>Review — run <code>{{RUN}}</code> · <span id="cnt">{{N}}</span> staged</h1>
  <span class="unkpill" id="unkpill">{{NUNK}} unknown → need tag</span>
  <span id="msg"></span>
  <button class="ghost" onclick="filterUnknown()">Show unknown</button>
  <button class="ghost" onclick="approveTierA()">Approve all Tier-A ({{NA}})</button>
  <button onclick="save()">Save</button>
  <button class="primary" onclick="commit()">Save &amp; Commit</button>
</header>
<table>
 <thead><tr><th>Date</th><th>Amount</th><th>Transaction</th><th>Category</th><th>Decision</th></tr></thead>
 <tbody>{{ROWS}}</tbody>
</table>
<script>
function setDecision(btn,val){let tr=btn.closest('tr');tr.dataset.decision=val;
  tr.classList.remove('approved','rejected');tr.classList.add(val);
  tr.querySelector('.state').textContent=val;}
function approveTierA(){document.querySelectorAll('tr.row').forEach(tr=>{
  if(tr.dataset.tier==='A'){tr.dataset.decision='approved';tr.classList.add('approved');
  tr.querySelector('.state').textContent='approved';}});}
let _unkOnly=false;
function filterUnknown(){_unkOnly=!_unkOnly;document.querySelectorAll('tr.row').forEach(tr=>{
  tr.style.display=(_unkOnly && tr.dataset.needtag!=='1')?'none':'';});}
// approved rows whose category picker is still blank = untagged unknowns the commit
// path will skip. Warn so the human doesn't think they were committed.
function untaggedApproved(){let n=0;document.querySelectorAll('tr.row').forEach(tr=>{
  let dec=tr.dataset.decision||tr.querySelector('.state').textContent;
  if(dec==='approved' && !tr.querySelector('.catsel').value)n++;});return n;}
function collect(){let d={};document.querySelectorAll('tr.row').forEach(tr=>{
  let z=tr.dataset.zuid,dec=tr.dataset.decision||tr.querySelector('.state').textContent;
  let sel=tr.querySelector('.catsel');
  d[z]={decision:dec,category_uid:sel.value,category:sel.options[sel.selectedIndex].text};});
  return d;}
async function post(url){let r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({decisions:collect()})});return r.json();}
function flash(t,ok){let m=document.getElementById('msg');m.textContent=t;
  m.style.background=ok?'#e9f6ec':'#fff8c5';}
async function save(){let j=await post('/save');flash('Saved '+j.saved+' decisions',true);}
async function commit(){let u=untaggedApproved();
  let m='Commit approved rows to the DB copy + CSV?';
  if(u)m=u+' approved row(s) are still UNKNOWN (no category picked) and will be SKIPPED. '+
        'Tag them first, or continue to commit only the tagged rows?';
  if(!confirm(m))return;
  let j=await post('/commit');flash('Committed '+j.db_inserted+' → '+(j.csv||'').split('/').pop()+
  '  (dup '+j.skipped_duplicate+', incomplete '+j.skipped_incomplete+')',true);}
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="text/html; charset=utf-8"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if not length:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _save_decisions(self, payload: dict) -> int:
        decisions = payload.get("decisions", {})
        # Only persist actionable (approved/rejected) decisions.
        clean = {z: d for z, d in decisions.items() if d.get("decision") in ("approved", "rejected")}
        (_STATE["run_dir"] / "decisions.json").write_text(
            json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
        return len(clean)

    def do_GET(self):
        if self.path.split("?")[0] == "/":
            self._send(200, _render(_STATE["run_dir"]))
        else:
            self._send(404, "not found")

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            payload = self._read_json()
            if path == "/save":
                n = self._save_decisions(payload)
                self._send(200, json.dumps({"saved": n}), "application/json")
            elif path == "/commit":
                self._save_decisions(payload)
                from core.commit import run_commit
                summary = run_commit(_STATE["run_dir"])
                self._send(200, json.dumps(summary), "application/json")
            else:
                self._send(404, json.dumps({"error": "not found"}), "application/json")
        except Exception as exc:  # surface errors to the UI rather than 500-crash
            self._send(200, json.dumps({"error": str(exc)}), "application/json")

    def log_message(self, *args):
        pass  # quiet


def main():
    ap = argparse.ArgumentParser(description="Phase 3 review UI")
    ap.add_argument("--run", default=None, help="Run dir name (default: latest)")
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()

    run_dir = (RUNS_DIR / args.run) if args.run else _latest_run()
    if run_dir is None or not (run_dir / "staged.jsonl").exists():
        print("ERROR: no staged run found. Run 'make stage' first.", file=sys.stderr)
        sys.exit(1)

    _STATE["run_dir"] = run_dir
    _STATE["categories"] = _load_categories()
    print(f"==> Review UI for run {run_dir.name} — {len(_load_staged(run_dir))} staged")
    print(f"==> Open http://127.0.0.1:{args.port}/   (Ctrl-C to stop)")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
