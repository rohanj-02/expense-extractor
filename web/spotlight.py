"""
web/spotlight.py — what the sign-off screen shows.

One payment fills the screen, in the colour of its category, with the proof next to it. `payment()` turns a
staged row into plain words, and the *_page functions wrap them in HTML. web/signoff_app.py serves the pages
and saves the decisions; web/static/ holds the script, the styles and the typeface.

Two rules, both tested in tests/test_spotlight.py:
  - Nothing here decides. An agent's category is offered on a row that stays pending.
  - Statement and email text is data. It reaches the page as JSON, and the script only ever writes it as text.
"""

from __future__ import annotations

import html
import json
import re
import zlib
from datetime import date
from pathlib import Path
from typing import Optional

from core.agent import is_uncertain, needs_agent

STATIC = Path(__file__).parent / "static"
FILES = {"spotlight.css": "text/css; charset=utf-8", "spotlight.js": "text/javascript; charset=utf-8",
         "anek-latin.woff2": "font/woff2", "anek-latin-ext.woff2": "font/woff2", "OFL.txt": "text/plain; charset=utf-8"}

# Feedback the agent and the rule files can learn from: id in decisions.json -> words on screen
FLAGS = {"wrong_category": "Wrong category", "wrong_email": "Wrong email", "wrong_amount": "Wrong amount or type",
         "add_rule": "Needs a rule", "add_alias": "Known by another name"}


# ---------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------

PALETTE = {   # name -> (background, text on it)
    "violet": ("#4a2bd0", "#ffffff"), "orange": ("#ff8b3e", "#2b1100"), "amber": ("#ffc53d", "#2b1d00"),
    "green": ("#3cc78a", "#00210f"), "blue": ("#0b5fc4", "#ffffff"), "pink": ("#f26aa8", "#2c0016"),
    "teal": ("#0b7168", "#ffffff"), "red": ("#c9243f", "#ffffff"), "sky": ("#8fd0ff", "#04233d"),
    "lime": ("#c9df4f", "#1c2400"), "plum": ("#7a1f6b", "#ffffff"), "slate": ("#33415c", "#ffffff"),
    "blank": ("#d5dcec", "#141a33"),
}
_HUES = [k for k in PALETTE if k not in ("slate", "blank")]
_USUAL = {
    "violet": ("movies", "streaming", "entertainment", "games", "music"), "orange": ("eating out", "food", "restaurants"),
    "amber": ("ordering in", "takeaway"), "green": ("supermarket", "groceries", "quick commerce"),
    "blue": ("cab", "metro", "transport", "fuel", "trains"), "pink": ("gifts", "family", "childcare"),
    "teal": ("pharmacy", "health", "gym"), "red": ("electricity", "bills", "rent"),
    "sky": ("phone", "internet", "travel", "hotels"), "lime": ("salary", "interest", "income"),
    "plum": ("shopping", "online", "electronics", "clothes"), "slate": ("transfer",),
}
_BY_NAME = {name: hue for hue, names in _USUAL.items() for name in names}


def colours(category: Optional[str]) -> tuple[str, str]:
    """(background, text) for a category. A name that is not in the list above always gets the same colour."""
    if not category:
        return PALETTE["blank"]
    name = category.strip().lower()
    return PALETTE[_BY_NAME.get(name) or _HUES[zlib.crc32(name.encode()) % len(_HUES)]]


# ---------------------------------------------------------------------------
# Words
# ---------------------------------------------------------------------------

_RAILS = {"upi", "pos", "ecom", "card", "neft", "imps", "ach", "transfer", "payment", "the", "and", "for", "from", "with"}


def _grouped(whole: int) -> str:
    """Indian digit grouping: 12,34,567."""
    s = str(whole)
    head, tail = s[:-3], s[-3:]
    return re.sub(r"(?<=\d)(?=(\d\d)+$)", ",", head) + "," + tail if head else tail


def money(amount: float) -> str:
    paise = round(abs(amount or 0) * 100)
    return f"₹{_grouped(paise // 100)}" + (f".{paise % 100:02d}" if paise % 100 else "")


def _date(iso) -> Optional[date]:
    try:
        return date.fromisoformat(str(iso or "")[:10])
    except ValueError:
        return None


def _day(d: date) -> str:
    return f"{d:%A} {d.day} {d:%B}"


def _when(mail_day, row_day) -> str:
    m, r = _date(mail_day), _date(row_day)
    if not m or not r:
        return ""
    gap = (r - m).days
    if gap == 0:
        return f"{_day(m)}, the same day"
    return f"{_day(m)}, {abs(gap)} day{'' if abs(gap) == 1 else 's'} {'earlier' if gap > 0 else 'later'}"


def shared_words(line: str, text: str) -> Optional[tuple[int, int]]:
    """Where in a statement line the longest run of words stands that also appears in `text`."""
    words = [(m.group().lower(), m.start(), m.end()) for m in re.finditer(r"[^\W_]+", line)]
    seen = " " + " ".join(re.findall(r"[^\W_]+", text.lower())) + " "
    best = None
    for i in range(len(words)):
        for j in range(i + 1, len(words) + 1):
            run = [w for w, *_ in words[i:j]]
            if f" {' '.join(run)} " not in seen:
                break
            if run[0] in _RAILS or run[-1] in _RAILS or not any(len(w) > 2 for w in run):
                continue
            if best is None or words[j - 1][2] - words[i][1] > best[1] - best[0]:
                best = (words[i][1], words[j - 1][2])
    return best


def _marked(text: str, amount, words: str) -> list[list]:
    """The text in pieces, [piece, marked], with the amount and the shared words marked."""
    a = abs(amount or 0)
    sums = "|".join(map(re.escape, sorted({f"{a:,.2f}", f"{a:.2f}", money(a)[1:]}, key=len, reverse=True)))
    finds = [rf"(?<![\d,.])(?:₹\s?|rs\.?\s?|inr\s?)?(?:{sums})(?!\d|[.,]\d)"] if a else []
    if words:
        finds.append(r"\b" + r"[\W_]+".join(map(re.escape, re.findall(r"[^\W_]+", words))) + r"\b")
    if not finds:
        return [[text, False]]
    out, at = [], 0
    for m in re.finditer("|".join(finds), text, re.I):
        out += [[text[at:m.start()], False], [m.group(), True]]
        at = m.end()
    return [p for p in out + [[text[at:], False]] if p[0]]


def _sender(addr: str) -> str:
    return re.sub(r"\s*<[^>]*>\s*$", "", addr or "").strip(' "') or (addr or "")


def _why_sorted(row: dict) -> tuple[str, str]:
    """(why this category, the words of the line it rests on), from the categorizer's rationale."""
    kind, _, rest = str(row.get("rationale") or "").partition(":")
    if kind in ("exact_memory", "alias_match"):
        return "You filed this the same way before.", rest
    if kind == "rule":
        return "One of your own rules covers this.", rest
    if kind == "user_alias":
        token = rest.split("→")[0]
        return f"You told the app where {token.capitalize()} belongs.", token
    if kind == "merchant_token":
        m = re.match(r"(.+?) \(n=(\d+) share=([\d.]+)\)", rest)
        if m:
            token, n = m.group(1), int(m.group(2))
            hits = round(n * float(m.group(3)))
            return f"{f'All {n}' if hits == n else f'{hits} of {n}'} earlier {token.capitalize()} payments went here.", token
    if kind == "email_merchant":
        return f"The email shows this was {rest}.", rest
    if kind in ("knn_sim", "rapidfuzz_sim"):
        return "It looks like payments you filed here before.", ""
    return "Sorted by the app.", ""


_SURE = {"high": "The agent is very sure", "medium": "The agent is fairly sure", "low": "The agent is not very sure"}


def _looked(agent: dict) -> list[list[str]]:
    """Each search the agent made, and what came back."""
    out = []
    for s in agent.get("steps") or []:
        args, tool, n = s.get("args") or {}, s.get("tool"), s.get("matches") or 0
        text, amount = args.get("text"), args.get("amount")
        about = (f" {'about' if tool == 'search_emails' else 'with'} “{text}”" if text else "") + (f" of {money(float(amount))}" if isinstance(amount, (int, float)) else "")
        what = {"first_look": "Receipts and past expenses", "search_past_expenses": "Past expenses" + about,
                "search_emails": "Emails" + about, "nearby_transactions": "Payments around that day"}.get(tool)
        if tool == "suggest_category" and str(s.get("error") or "").startswith("rejected"):
            out.append([f"A first guess, {args.get('category')}", "Not enough proof"])
        elif what:
            out.append([what, "Did not work" if s.get("error") else f"{n} found" if n else "Nothing"])
    second = agent.get("second") or {}
    if second:
        same = second.get("category") == agent.get("category")
        out.append(["A second model", f"{'Agrees' if same else second.get('category')}, {float(second.get('p') or 0):.0%} sure"])
    return [x for i, x in enumerate(out) if x not in out[:i]]


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z“\"'])", (text or "").strip()) if s]


# ---------------------------------------------------------------------------
# One payment
# ---------------------------------------------------------------------------

def payment(row: dict, run: str) -> dict:
    """Everything the screen says about one staged row."""
    agent, line = row.get("agent") or {}, str(row.get("descriptor") or "")
    day, decision = _date(row.get("date_iso")), row.get("decision") or "pending"
    transfer, logged = bool(row.get("is_transfer")), bool(row.get("already_in_mm"))
    ask, status = is_uncertain(row), agent.get("status")
    name = str(row.get("final_category") or "").split("›")[-1].strip()
    category = {"uid": row["final_category_uid"], "name": name} if row.get("final_category_uid") else None
    notes, mail, proof, clue = [], None, [], ""

    if transfer:
        category = {"uid": "", "name": "Transfer"}
        title = "This moves money between your own accounts, so it is not spending."
        if not row.get("dest_account_uid"):
            notes.append("The other account is not known, so it will not be saved to your expense app.")
    elif logged:
        title = "You already logged this one. It will not be added again."
    elif ask and status == "suggested":
        said = _sentences(agent.get("reason")) or ["The agent found a match."]
        title, notes, clue = said[0], said[1:], str(agent.get("reason") or "")
        if agent.get("category_uid") and decision == "pending":
            category = {"uid": agent["category_uid"], "name": agent["category"]}
    elif ask:
        title = ("The agent found nothing, so you filed it yourself." if status == "no_suggestion" and decision == "approved"
                 else "You have filed this one in different ways before." if row.get("contested")
                 else "This one is only a guess." if category
                 else "Nothing explains this one. Do you remember it?" if status == "no_suggestion"
                 else "The app has not seen this one before.")
        notes, clue = [agent["reason"]] if agent.get("reason") else [], str(agent.get("reason") or "")
    else:
        title, clue = _why_sorted(row)

    for e in agent.get("evidence") or []:
        parts = str(e.get("text") or "").split(" · ")
        if e.get("kind") == "email" and len(parts) >= 3 and not mail:
            mail = {"from": _sender(parts[1]), "when": _when(parts[0], row.get("date_iso")),
                    "subject": " · ".join(parts[2:]), "text": e.get("snippet") or ""}
        elif e.get("kind") not in ("statement line", None):
            proof.append({"kind": e["kind"].capitalize(), "text": str(e.get("text") or "")})
    if not mail and row.get("email_matched"):
        mail = {"from": _sender(row.get("email_from")), "when": _when(row.get("email_date"), row.get("date_iso")),
                "subject": row.get("email_subject") or "", "text": row.get("email_snippet") or ""}

    span = (shared_words(line, mail["text"]) if mail and ask else None) or shared_words(line, clue) or (0, 0)
    if mail:
        mail["body"] = _marked(re.sub(r"\s+", " ", mail.pop("text")).strip(), row.get("amount"), line[slice(*span)])

    sure = (_SURE.get(agent.get("confidence"), _SURE["low"]) if status == "suggested"
            else "The agent would not guess" if status == "no_suggestion"
            else "The agent could not finish" if status == "error" else "The agent has not looked yet")
    if not ask:
        sure = "Already in your expense app" if logged else "Sorted for you"
    # A sorted row can also be approved with all the others at sign-off, so it never claims to have been checked.
    sure = {"approved": "Checked by you" if ask else "Approved by you", "rejected": "Left out by you"}.get(decision, sure)
    return {
        "id": row["zuid"], "run": run, "account": row.get("account") or "", "iso": row.get("date_iso") or "",
        "date": _day(day) if day else "No date", "day": f"{day.day} {day:%b}" if day else "",
        "amount": money(row.get("amount")), "incoming": row.get("type") in ("income", "transfer_in"),
        "line": [line[:span[0]], line[slice(*span)], line[span[1]:]],
        "state": "logged" if logged else "ask" if ask else "sorted", "transfer": transfer, "category": category,
        "decision": decision, "title": title, "notes": notes, "sure": sure, "mail": mail, "proof": proof,
        "looked": _looked(agent), "waiting": needs_agent(row),
        "rank": ["high", "medium", "low", None].index(agent.get("confidence") if status == "suggested" else None),
        "note": row.get("signoff_comment") or "", "flags": row.get("feedback_flags") or [],
    }


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

_e = html.escape


def _embed(data) -> str:
    """JSON for a <script> tag. No "<" survives, so no text in it can end the tag."""
    return ('<script type="application/json" id="data">'
            + json.dumps(data, ensure_ascii=False).replace("<", "\\u003c") + "</script>")


def _shell(title: str, page: str, body: str, demo: bool, nav: str, style: str = "") -> str:
    label = "<span>Synthetic demo data</span>" if demo else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_e(title)}</title><link rel="stylesheet" href="/static/spotlight.css">
<link rel="preload" href="/static/anek-latin.woff2" as="font" type="font/woff2" crossorigin></head>
<body class="{page}"{style}>
<header class="top"><a class="home" href="/">{_e(title)}</a><nav>{nav}{label}</nav></header>
{body}
<script src="/static/spotlight.js"></script></body></html>"""


def _nav(demo: bool, here: str = "") -> str:
    links = [("/statements", "Statements")] + ([("/results", "How good is the agent?")] if demo else [])
    return "".join(f'<a href="{href}">{text}</a>' for href, text in links if href != here)


def spotlight_page(title: str, runs: list[dict], payments: list[dict], categories: list[dict], demo: bool) -> str:
    """The review screen for one or more statements. `runs`: id, account, signed."""
    data = {"title": title, "runs": runs, "demo": demo, "blank": PALETTE["blank"], "done": PALETTE["green"],
            "payments": sorted(payments, key=lambda p: (p["iso"], p["run"])),
            "categories": [{**c, "colours": colours(c["name"])} for c in categories], "transfer": colours("Transfer")}
    flags = "".join(f'<button type="button" class="chip flag" data-flag="{k}" aria-pressed="false">{_e(v)}</button>' for k, v in FLAGS.items())
    body = f"""<main id="one" hidden>
<section class="payment">
<div id="date"></div>
<div id="amount" class="amount"></div>
<div id="line" class="line"></div>
<h1 id="category" class="category" tabindex="-1"></h1>
<div id="sure" class="sure"></div>
</section>
<section class="card" aria-label="Why, and what to do">
<h2 id="why"></h2>
<div id="notes" class="notes"></div>
<div id="mail" class="mail"></div>
<div id="proof" class="notes"></div>
<dl id="looked" class="looked"></dl>
<div id="picker" class="picker" hidden>
<label for="find">Find a category</label><input id="find" type="search" autocomplete="off">
<div id="choices" class="chips"></div>
</div>
<div class="acts">
<button type="button" id="file" class="big solid"></button>
<button type="button" id="choose" class="big"></button>
<button type="button" id="skip" class="big plain"></button>
</div>
<button type="button" id="agent" class="big" hidden></button>
<details id="more"><summary>Something wrong?</summary><div class="more">
<div class="chips" role="group" aria-label="What is wrong">{flags}</div>
<label for="note">Note</label><textarea id="note" rows="2"></textarea>
<div class="acts"><button type="button" id="leave" class="small">Leave this payment out</button>
<a id="source" class="small" target="_blank" rel="noopener">Open the statement</a></div></div>
</details>
</section>
</main>
<main id="all" hidden>
<div class="lead"><h1 id="headline" tabindex="-1"></h1><p id="summary"></p>
<div class="acts"><button type="button" id="go" class="big solid"></button></div></div>
<section class="card"><table class="list"><thead><tr><th scope="col">Date</th><th scope="col">Payment</th>
<th scope="col">Category</th><th scope="col">Status</th><th scope="col" class="num">Amount</th></tr></thead><tbody id="rows"></tbody></table></section>
</main>
<footer id="foot"><div id="strip" class="strip" role="group" aria-label="Every payment, oldest first"></div>
<div class="tally"><span id="from"></span><span class="now"><span id="tally" role="status"></span>
<button type="button" id="undo" class="link" hidden>Undo</button></span><span id="to"></span></div></footer>
<noscript>This page needs JavaScript. It runs on your computer only.</noscript>
{_embed(data)}"""
    nav = '<button type="button" id="see" class="link">All payments</button>' + _nav(demo)
    return _shell(title, "field", body, demo, nav)


def statements_page(runs: list[dict], message: str, demo: bool) -> str:
    """Every statement, newest first, and the upload form. `runs`: id, account, file, period, payments, left, signed."""
    rows = "".join(
        f'<li><a href="/run/{_e(r["id"])}"><strong>{_e(r["account"])}</strong><span>{_e(r["period"])}</span>'
        f'<span>{r["payments"]} payments</span><span class="state">'
        + ("Signed off" if r["signed"] else f'{r["left"]} need you' if r["left"] > 1 else "1 needs you" if r["left"] else "Ready to sign off")
        + "</span></a></li>" for r in runs)
    note = f'<p class="message" role="alert">{_e(message)}</p>' if message else ""
    hint = " In the demo, try the files in demo/sample_data/statements." if demo else ""
    body = f"""<main class="plain-page">{note}
<h1>{"Statements" if runs else "Add your first statement"}</h1>
{f'<ul class="statements">{rows}</ul>' if runs else ""}
<section class="card add"><h2>Add a statement</h2>
<p>PDF, CSV or Excel. It is read on this computer and nothing is uploaded anywhere else.{hint}</p>
<form method="POST" action="/upload" enctype="multipart/form-data">
<label for="statement">Statement file</label>
<input id="statement" type="file" name="statement" accept=".pdf,.csv,.xlsx,.xls" required>
<button type="submit" class="big solid">Read this statement</button></form></section></main>"""
    home = "Back to payments" if any(not r["signed"] for r in runs) else "Expense Extractor"
    return _shell(home, "blank", body, demo, _nav(demo, "/statements"))


_KINDS = {"familiar": "A shop you have used before", "mixed": "A marketplace you file in different ways",
          "receipt": "A new shop, explained by an email", "renamed": "A payee you know under another name",
          "no evidence": "Nothing to go on"}


def _pct(x) -> str:
    return "none" if x is None else f"{x * 100:.0f}%"


def results_page(summary: dict) -> str:
    """The synthetic benchmark, before and after the agent, one square per expense. Never a real-world score."""
    b, full = summary.get("agent_first_benchmark") or summary["agent_benchmark"], summary.get("agent_benchmark") or {}
    first = b is not full
    before = "Keyword rules" if first else "Without the agent"
    groups = []
    for kind, v in b["by_kind"].items():
        n, rules, agent = v["rows"], v["right_before"], v["right_after"]
        squares = "".join('<i class="sq{}{}"></i>'.format(" rules" if i < rules else "", " agent" if i < agent else "") for i in range(n))
        groups.append(f'<div class="kind"><div><strong>{_e(_KINDS.get(kind, kind))}</strong><span class="if-rules">{rules} of {n}</span>'
                      f'<span class="if-agent">{agent} of {n}</span></div><div class="squares" aria-hidden="true">{squares}</div></div>')
    nothing = (b["by_kind"].get("no evidence") or {}).get("rows")
    fairer = (f' The full categorizer, which also learns from past expenses, gets {full["correct_before"]} right without the agent '
              f'and {full["correct_after"]} with it.' if first and full else "")
    m, ag, w = summary.get("metrics") or {}, summary.get("agent") or {}, summary.get("world") or {}
    facts = [(summary.get("statement_rows"), f'payments read from {w.get("statements", "the")} statements'),
             (f'{summary.get("emails_linked")} of {summary.get("emails")}', "emails linked to a payment. An email never creates one"),
             (f'{ag.get("suggested")} of {ag.get("investigated")}', f'uncertain payments the agent suggested a category for, {ag.get("suggested_right")} of them right'),
             (_pct(m.get("category_accuracy")), f'right on {m.get("evaluated")} invented payments kept aside for testing'),
             (_pct(m.get("match_f1")), f'email matching (F1), with {_pct(m.get("match_precision"))} precision and {_pct(m.get("match_recall"))} recall')]
    run = "".join(f"<div><dt>{_e(str(v))}</dt><dd>{_e(t)}</dd></div>" for v, t in facts) if summary.get("statement_rows") else ""
    body = f"""<main class="score">
<section><div class="number"><span class="if-rules">{b["correct_before"]}</span><span class="if-agent">{b["correct_after"]}</span></div>
<h1><span class="if-rules">out of {b["rows"]} right with {"ten keyword rules" if first else "the categorizer"} alone</span>
<span class="if-agent">out of {b["rows"]} right once the agent looks into the rest</span></h1>
<div class="acts"><button type="button" class="big switch" data-view="rules" aria-pressed="false">{before}</button>
<button type="button" class="big switch" data-view="agent" aria-pressed="true">{"Rules, then the agent" if first else "With the agent"}</button></div></section>
<section class="kinds">{"".join(groups)}</section>
</main>
<p class="small-print">Each square is one invented June expense, tested after learning from {b["train_rows"]} invented earlier ones. They were
written to show what the agent can do, so this is not a real-world score.{f" The last {nothing} have no clue anywhere, on purpose." if nothing else ""}{_e(fairer)}
The agent’s answers are a recording of {_e(str(b.get("model")))}. The README has the scores on real data.</p>
{f'<section class="facts"><h2>What happened in this demo</h2><dl>{run}</dl></section>' if run else ""}"""
    return _shell("Back to payments", "results show-agent", body, True, _nav(True, "/results"))
