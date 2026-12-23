"""
core/rulebook.py — Rules a model writes from the person's past decisions, and keeps up to date.

Two roles, which can be two different models:

  the learner      (this file) reads labelled history in batches and writes rules. After each month
                   the person signs off, it sees what the classifier got wrong and revises them.
  the classifier   (core/agent.py) gets the rules that match a new line as evidence (ids R1, R2, ...),
                   next to its own searches. It can also leave a note about a pattern it noticed; the
                   learner reads the notes at the next revision.

The learner proposes, code disposes. Every rule is tested on the whole history before it is saved:

  - A rule describes something that keeps happening: words on the line, a fixed set of amounts, or both,
    and optionally the account, an amount range, and working days or weekends. It has to have held at least
    MIN_SHARE of the time, on at least MIN_CASES past rows from at least MIN_DAYS different days. Nothing
    is ever learned from a single row.
  - A rule without words describes a habit ("a line that is only a person's name, on this account,
    40 to 320"). Code cannot check its `when`, so it is only kept if its category is the most
    common one in that range, and it is always shown with its real record.
  - Only the latest rows count for the test (the last TEST_CASES within RECENT_DAYS), so a rule can
    replace an old way of filing.
  - After each signed-off month the record is updated. A rule that was wrong more often than right
    in its last LAST_CASES uses is retired: this is how the book follows a change of habits.

Lessons are an experiment, off by default (`lessons=True`, LEARNER_LESSONS=1): short advice drawn from the
classifier's own mistakes. Unlike a rule, a lesson cannot be tested on past rows. The classifier files the
month again with it, and it stays only if that does no worse, but the lesson was written from the same
month's answers, so this check is weak. Advice drawn from one odd row then misfiles later ones: on real data
lessons made the next months worse (README).
"""
from __future__ import annotations

import json
import os
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Optional

from core.agent import _days_apart, _payee_tokens, _plain, _same_amount, _same_token, _tokens, flow
from core.legal_names import brand_for

MIN_CASES = 4             # a rule needs this many past payments ...
MIN_DAYS = 3              # ... on this many different days: one purchase, or one evening, is not a pattern
MIN_SHARE = 0.7
RECENT_DAYS = 365
TEST_CASES = 12
DRIFT_DAYS = 90           # the learner sees this window apart from the time before it
LAST_CASES = 4
BATCH = 45
MAX_TURNS = 4
MAX_LESSONS = 20


PARTS_OF_WEEK = ("Monday to Friday", "weekends")


def _part_of_week(day: str) -> str:
    try:
        return PARTS_OF_WEEK[date.fromisoformat(day[:10]).weekday() >= 5]
    except ValueError:
        return ""


def _checkable(rule: dict) -> bool:
    """Whether code alone can tell if a line fits. A habit's `when` ("only a person's name") needs a reader."""
    return bool(rule["words"] or rule.get("amounts"))


class Rulebook:
    def __init__(self, path: Optional[Path] = None):
        self.path, self.rules, self.lessons, self.notes, self._next = path, [], [], [], 1
        self.used: list[str] = []            # signed-off rows the learner has already learned from
        if path and Path(path).exists():
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            self.rules, self._next = data["rules"], data["next"]
            self.lessons, self.notes, self.used = data.get("lessons", []), data.get("notes", []), data.get("used", [])

    def save(self) -> None:
        if self.path:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            Path(self.path).write_text(json.dumps({"rules": self.rules, "lessons": self.lessons, "notes": self.notes,
                                                   "used": self.used, "next": self._next}, indent=1, ensure_ascii=False), encoding="utf-8")

    # --- matching -----------------------------------------------------------

    @staticmethod
    def _fits(rule: dict, words: list[str], account: str, amount: float, kind: str, day: str = "") -> bool:
        if rule.get("days") and _part_of_week(day) != rule["days"]:
            return False
        if rule.get("amounts") and not any(abs(amount - a) < 0.005 for a in rule["amounts"]):
            return False
        return (rule["kind"] == kind and (not rule["account"] or rule["account"] == account)
                and (rule["min_amount"] is None or amount >= rule["min_amount"])
                and (rule["max_amount"] is None or amount <= rule["max_amount"])
                and all(any(_same_token(w, t) for t in words) for w in rule["words"]))

    @staticmethod
    def _words(text: str) -> list[str]:
        return _tokens(text) + _tokens(brand_for(text) or "")

    def matching(self, row: dict) -> list[dict]:
        """The rules that apply to a row: the most specific first, then the best record."""
        words = self._words(row.get("descriptor", ""))
        hits = [r for r in self.rules if self._fits(r, words, row.get("account_uid") or "", float(row.get("amount") or 0),
                                                    flow(row), row.get("date_iso") or "")]
        return sorted(hits, key=lambda r: (-len(r["words"]), not r.get("amounts"), -r["held"] / max(1, r["cases"]), r["id"]))

    def test(self, rule: dict, history: list[dict], today: str) -> tuple[int, int, dict, int]:
        """(times it held, times it applied, what those rows were, on how many days it held) on the recent history."""
        seen: dict = {}
        for h in history:
            gap = _days_apart(today, h.get("date_iso", ""))
            if h.get("category") and gap is not None and 0 <= gap <= RECENT_DAYS and self._fits(
                    rule, self._words(h.get("descriptor", "")), h.get("account_uid") or "",
                    float(h.get("amount") or 0), flow(h), h.get("date_iso") or ""):
                seen.setdefault(h.get("zuid") or id(h), (gap, h["category"]))
        latest = sorted(seen.values(), key=lambda x: x[0])[:TEST_CASES if _checkable(rule) else 5 * TEST_CASES]
        ways = Counter(c for _, c in latest)
        return (ways.get(rule["category"], 0), sum(ways.values()), dict(ways.most_common(6)),
                len({gap for gap, c in latest if c == rule["category"]}))

    # --- what the learner may do --------------------------------------------

    def propose(self, args: dict, history: list[dict], today: str, categories: list[str], accounts: dict[str, str]) -> dict:
        cat = next((c for c in categories if _plain(c) == _plain(args.get("category"))), None)
        if cat is None:
            return {"error": f"{args.get('category')!r} is not a category. Use a name from the list."}
        words = [w for x in (args.get("words") or []) for w in _tokens(str(x))]
        num = lambda k: float(args[k]) if args.get(k) not in (None, "", 0) else None  # noqa: E731
        acct = {v: k for k, v in accounts.items()}.get(str(args.get("account") or "").strip(), "")
        if args.get("account") and not acct:
            return {"error": f"there is no account {args['account']!r}"}
        rule = {"words": words, "account": acct, "min_amount": num("min_amount"), "max_amount": num("max_amount"),
                "amounts": sorted({float(a) for a in (args.get("amounts") or []) if a})[:12],
                "days": args.get("days") if args.get("days") in PARTS_OF_WEEK else "",
                "kind": "income" if args.get("kind") == "income" else "expense", "category": cat,
                "when": str(args.get("when") or "")[:160]}
        if not _checkable(rule) and not (rule["when"] and rule["max_amount"] and acct):
            return {"error": "a rule without words needs `amounts`, or `when` with an account and a max_amount"}
        held, cases, ways, days = self.test(rule, history, today)
        if cases and (held < MIN_CASES or days < MIN_DAYS):
            return {"rejected": f"it held {held} times, on {days} different days: that is not a pattern yet",
                    "those_rows_were": ways}
        if _checkable(rule) and (cases < MIN_CASES or held / cases < MIN_SHARE):
            return {"rejected": f"it held {held} of the last {cases} times", "those_rows_were": ways,
                    "hint": "narrow it with another word, an account or an amount range, or drop it"}
        if not _checkable(rule) and (not ways or max(ways, key=ways.get) != cat or held < 5):
            return {"rejected": f"{cat} is not the most common category there", "those_rows_were": ways}
        same = next((r for r in self.rules if all(r[k] == rule[k] for k in ("words", "account", "min_amount", "max_amount",
                                                                            "amounts", "days", "kind"))), None)
        if same:
            same.update(category=cat, when=rule["when"], held=held, cases=cases, last=[])
            return {"updated": same["id"], "record": f"{held} of {cases}"}
        rule.update(id=f"R{self._next}", held=held, cases=cases, last=[], since=today)
        self._next += 1
        self.rules.append(rule)
        return {"saved": rule["id"], "record": f"{held} of {cases}"}

    def drop(self, rule_id: str) -> dict:
        n = len(self.rules)
        self.rules = [r for r in self.rules if r["id"] != rule_id]
        return {"dropped": rule_id} if len(self.rules) < n else {"error": f"there is no rule {rule_id}"}

    def learn(self, text: str, replaces: str = "") -> dict:
        text = " ".join(str(text or "").split())[:240]
        if len(text) < 15:
            return {"error": "write the lesson in one or two sentences"}
        kept = [x for x in self.lessons if x["id"] != str(replaces).strip()]
        if len(kept) >= MAX_LESSONS:
            return {"error": f"there are already {MAX_LESSONS} lessons: replace one"}
        self.lessons = kept + [{"id": f"L{self._next}", "text": text}]
        self._next += 1
        return {"saved": self.lessons[-1]["id"]}

    def feedback(self, rows: list[dict]) -> list[str]:
        """Update each word rule's record with signed-off rows ({..., "truth"}). Returns the retired ids."""
        for row in rows:
            for r in self.matching(row):
                ok = r["category"] == row["truth"]
                if _checkable(r):                 # a habit's `when` cannot be checked, so it is not scored
                    r["held"], r["cases"] = r["held"] + ok, r["cases"] + 1
                    r["last"] = (r["last"] + [int(ok)])[-LAST_CASES:]
        gone = [r["id"] for r in self.rules if len(r["last"]) >= 2 and sum(r["last"]) * 2 < len(r["last"])]
        self.rules = [r for r in self.rules if r["id"] not in gone]
        return gone

    def describe(self, rule: dict, accounts: Optional[dict] = None) -> str:
        parts = [f"line has {' + '.join(rule['words'])}"] if rule["words"] else []
        if rule["when"]:
            parts.append(rule["when"])
        if rule["account"]:
            parts.append(f"account {(accounts or {}).get(rule['account'], 'this one')}")
        if rule.get("amounts"):
            parts.append("amount exactly " + " or ".join(f"{a:g}" for a in rule["amounts"]))
        if rule.get("days"):
            parts.append(f"on {rule['days']}")
        if rule["min_amount"] or rule["max_amount"]:
            parts.append(f"amount {rule['min_amount'] or 0:g} to {rule['max_amount'] or 'any'}")
        return f"{'; '.join(parts)} → {rule['category']} (held {rule['held']} of {rule['cases']} times)"


# ---------------------------------------------------------------------------
# The learner
# ---------------------------------------------------------------------------

LEARNER = """You keep a rulebook for one person's expenses. Another model uses it to file new bank statement lines. \
You are shown lines the person has already filed. Write rules that will file FUTURE lines the way they do.

- Good rules are general: a merchant's own word ("swiggy"), not a full line, a city, a reference number or a \
payment gateway (razorpay, payu).
- Banks print company names, people write brand names. If you know both, write a rule for each.
- One merchant filed in several ways: look for what separates them (amount, account) and write one rule per way. \
If nothing does, write a rule for the most recent way only if it clearly leads.
- People change how they file things. When recent rows differ from old ones, follow the recent ones.
- You may also write rules for well-known merchants of a kind the person clearly has a category for, if past rows support it.
- Lines that are only a person's name are usually small direct payments. For those, write a habit: no words, \
`when` = "the line is only a person's name", the account, and an amount range.
- A rule is about something that KEEPS happening. Never write one from a single line, however clear it looks: it needs at \
least 4 payments on 3 different days. The page of regular payments lists what repeats: the same payee, the same few amounts, \
only on working days, every month, or always with an email from the same sender.
- A fixed set of amounts can be a rule of its own (`amounts`, without words): a set lunch price stays the same when the \
company name or the account changes. Add `days` if it only happens on working days.
- Every rule is tested on its latest past cases before it is saved. If one is rejected, read why, then narrow it or move on.
- Do not repeat rules that are already in the book. Send all your rules in one turn, one save_rule call each. \
In the next turn fix the rejected ones that are worth it, again all at once. Then call finish.

Categories (use a name exactly):
"""


REVISE = """Now improve the classifier for the coming months: write rules for merchants and habits that are new, and fix or \
drop rules that led to mistakes. One odd row is not a pattern."""


REVISE_LESSONS = """

Also write lessons, with save_lesson. For each mistake ask what general advice would have prevented it: what a category means to this \
person, how they file a KIND of merchant (also ones not seen yet), which evidence misled the classifier and what should have \
counted instead. Write advice that will help on other lines, not an exception for one line. If the mistake could not have been \
avoided from what was known, write nothing. Merge a lesson with an older one if they overlap (replaces)."""


def _spec(name, description, required=(), **props):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": props, "required": list(required)}}}


def _learner_tools(lessons: bool = False) -> list[dict]:
    text, number = {"type": "string"}, {"type": "number"}
    return [
        _spec("save_rule", "Test a rule on its latest past cases and save it if it holds.", ("words", "category"),
              words={"type": "array", "items": text, "description": "words that must all be on the line; [] for a habit"},
              category=text, kind={"type": "string", "enum": ["expense", "income"]},
              account={**text, "description": "only for this account, such as acct2"}, min_amount=number, max_amount=number,
              amounts={"type": "array", "items": number, "description": "only these exact amounts, such as set prices"},
              days={"type": "string", "enum": list(PARTS_OF_WEEK), "description": "only if it happens on just these days"},
              when={**text, "description": "for a habit: what the line looks like, in words"}),
        _spec("test_words", "See how past lines with these words were filed, without saving anything.", ("words",),
              words={"type": "array", "items": text}),
        _spec("drop_rule", "Remove a rule that no longer fits.", ("id",), id=text),
        *([_spec("save_lesson", "Save advice for the classifier, drawn from its mistakes.", ("lesson",),
                 lesson=text, replaces={**text, "description": "id of an older lesson this one replaces"}),
           _spec("drop_lesson", "Remove a lesson that led to mistakes.", ("id",), id=text)] if lessons else []),
        _spec("finish", "Nothing more to add or change."),
    ]


class Learner:
    def __init__(self, backend, book: Rulebook, verbose: bool = False, jobs: int = 1, lessons: bool = False):
        self.backend, self.book, self.verbose, self.jobs, self.lessons = backend, book, verbose, jobs, lessons
        self._lock = threading.Lock()

    def study(self, history: list[dict], today: str, lines: list[dict], accounts: dict[str, str],
              emails: Optional[list[dict]] = None) -> int:
        """Read labelled statement lines in batches, plus what words and amounts say across the history."""
        self._setup(history, today, accounts)
        regular = self._regular(emails or [])
        before = len(self.book.rules)
        shown = ["How the person's words, brands and small payments were filed:\n" + part for part in self._statistics()]
        if regular:
            shown.insert(0, "Regular payments of the past year. These are the best rules to write:\n" + "\n".join(regular))
        rows = sorted(lines, key=lambda r: r.get("date_iso", ""), reverse=True)
        for i in range(0, len(rows), BATCH):
            shown.append("Statement lines and how the person filed them (date | line | account | amount | category):\n"
                         + "\n".join(self._line(r, r["category"]) for r in rows[i:i + BATCH]))
        with ThreadPoolExecutor(self.jobs) as pool:
            list(pool.map(self._session, shown))
        self.book.save()
        return len(self.book.rules) - before

    def revise(self, history: list[dict], today: str, scored: list[dict], accounts: dict[str, str], refile=None) -> dict:
        """A month was signed off: `scored` rows carry the classifier's `answer` and the person's `truth`.
        `refile(rows)` has the classifier file rows again and returns its answers; with it, new lessons
        (if they are on) are kept only if they do not cost accuracy on this month."""
        self._setup(history, today, accounts)
        gone = self.book.feedback(scored)
        before = {r["id"] for r in self.book.rules}
        rows = "\n".join(self._line(r, r["truth"]) + ("" if r["answer"] == r["truth"] else
                         f"   <- MISTAKE: the classifier said {r['answer']}" + (f", because: {r['why'][:160]}" if r.get("why") else ""))
                         for r in scored)
        lessons, old = "\n".join(f"{x['id']}: {x['text']}" for x in self.book.lessons) or "(none yet)", list(self.book.lessons)
        notes = "\n".join(f"- {n}" for n in self.book.notes)
        self._session("The person signed off a new month. Lines and how they filed them (date | line | account | amount | "
                      f"category):\n{rows}\n\n" + (f"Notes the classifier left:\n{notes}\n\n" if notes else "")
                      + (f"Retired, because they stopped holding: {', '.join(gone)}\n\n" if gone else "")
                      + (f"Lessons the classifier has now:\n{lessons}\n\n" if self.lessons else "")
                      + REVISE + (REVISE_LESSONS if self.lessons else ""), lessons=self.lessons)
        self.book.notes, verdict = [], ""
        if refile and self.book.lessons != old:
            was = sum(r["answer"] == r["truth"] for r in scored)
            now = sum(a == r["truth"] for a, r in zip(refile(scored), scored))
            verdict = f"replay {was} -> {now} of {len(scored)}"
            if now < was:
                self.book.lessons, verdict = old, verdict + ", new lessons dropped"
        self.book.notes = []                     # the replay leaves notes too, and has seen the answers
        self.book.save()
        after = {r["id"] for r in self.book.rules}
        return {"retired": len(gone), "added": len(after - before), "dropped": len(before - after),
                "lessons": len(self.book.lessons), "check": verdict}

    # --- internals ------------------------------------------------------------

    def _setup(self, history, today, accounts):
        self.history, self.today, self.accounts = [h for h in history if h.get("category")
                                                   and h["category"] != "Uncategorized"], today, accounts
        recent = [h for h in self.history if (_days_apart(today, h.get("date_iso", "")) or 0) <= RECENT_DAYS]
        used = Counter((h["category"], flow(h)) for h in recent)
        self.categories = list(dict.fromkeys(c for (c, _), _ in used.most_common()))
        self.listing = "\n".join(f"- {c} [{k}, used {n}x]" for (c, k), n in used.most_common())
        self.recent = recent

    def _line(self, r: dict, category: str) -> str:
        return (f'{r.get("date_iso")} | {r.get("descriptor", "")[:60]} | {self.accounts.get(r.get("account_uid"), "?")} | '
                f'{flow(r)} {float(r.get("amount") or 0):g} | {category}')

    def _statistics(self, top: int = 120, part: int = 40) -> list[str]:
        """Pages of what the history says, each short enough for one session."""
        word: dict[str, Counter] = {}
        rows = list({h.get("zuid") or id(h): h for h in self.recent}.values())
        new = {id(h) for h in rows if (_days_apart(self.today, h.get("date_iso", "")) or 0) <= DRIFT_DAYS}
        fresh: dict[str, Counter] = {}
        for h in rows:
            for t in set(_tokens(h.get("descriptor", ""))):
                word.setdefault(t, Counter())[h["category"]] += 1
                if id(h) in new:
                    fresh.setdefault(t, Counter())[h["category"]] += 1
        ways_of = lambda c, k: ", ".join(f"{name} {n}" for name, n in c.most_common(k)) or "none"  # noqa: E731
        often = sorted(((w, c) for w, c in word.items() if sum(c.values()) >= 3), key=lambda x: (-sum(x[1].values()), x[0]))
        lines = [f"{w}: {ways_of(ways, 3)} | {ways_of(fresh.get(w, Counter()), 2)}" for w, ways in often[:top]]
        pages = ["\n".join([f"Words in their own notes and on statement lines, past year | last {DRIFT_DAYS} days:",
                            *lines[i:i + part]]) for i in range(0, len(lines), part)]
        out = [f"Payments by account and amount, past year | last {DRIFT_DAYS} days:"]
        for acct, name in self.accounts.items():
            for lo, hi in ((0, 40), (40, 150), (150, 350), (350, 1000)):
                near = [h for h in rows if h.get("account_uid") == acct and flow(h) == "expense"
                        and lo <= float(h.get("amount") or 0) < hi]
                if len(near) >= 8:
                    out.append(f"{name}, {lo} to {hi}: {ways_of(Counter(h['category'] for h in near), 4)} | "
                               f"{ways_of(Counter(h['category'] for h in near if id(h) in new), 4)}")
        return pages + (["\n".join(out)] if len(out) > 1 else [])

    @staticmethod
    def _senders(h: dict, emails: list[dict], word: str = "") -> set[str]:
        """Who wrote within a few days of this payment, naming its amount or being the payee. Bank alerts say nothing."""
        out = set()
        for e in emails:
            gap = _days_apart(e.get("date_iso", ""), h.get("date_iso", ""))
            if gap is None or abs(gap) > 5 or e.get("_is_bank_alert"):
                continue
            sender = str(e.get("from_addr") or "").split("@")[-1].strip("> ").lower()
            if (any(_same_token(word, t) for t in _tokens(sender)) if word else False) or (
                    abs(gap) <= 3 and any(_same_amount(a, h.get("amount") or 0) for a in e.get("amounts") or [])):
                out.add(sender)
        return out - {""}

    def _regular(self, emails: list[dict], top: int = 60) -> list[str]:
        """What repeats, found in code: a payee or an exact amount seen on MIN_DAYS different days or more and mostly
        filed one way, with its days of the week, its rhythm and the sender of the email that comes with it."""
        rows = list({h.get("zuid") or id(h): h for h in self.recent}.values())
        groups: dict[tuple, list[dict]] = {}
        for h in rows:
            amount = float(h.get("amount") or 0)
            for w in set(_payee_tokens(h.get("descriptor", ""))):
                groups.setdefault(("word", w, flow(h)), []).append(h)
            if amount and not (amount >= 100 and amount % 50 == 0):
                groups.setdefault(("amount", amount, flow(h)), []).append(h)
        found = []
        for (what, key, kind), hs in groups.items():
            days = sorted({h["date_iso"] for h in hs if h.get("date_iso")})
            cat, n = Counter(h["category"] for h in hs).most_common(1)[0]
            if len(days) < MIN_DAYS or n < MIN_CASES or n / len(hs) < MIN_SHARE:
                continue
            text = [f'{"the word " + key if what == "word" else f"exactly {key:g}"} ({kind}): {cat} {n} of {len(hs)}, on {len(days)} days']
            parts = Counter(_part_of_week(d) for d in days)
            if len(days) >= 5 and parts.most_common(1)[0][1] >= 0.95 * len(days):
                text.append(f"only {parts.most_common(1)[0][0]}")
            same = [(a, c) for a, c in Counter(float(h.get("amount") or 0) for h in hs).most_common(6) if c >= 2]
            if what == "word" and sum(c for _, c in same) >= len(hs) / 2:
                text.append("mostly exactly " + ", ".join(f"{a:g} ({c}x)" for a, c in same))
            gaps = sorted(_days_apart(b, a) for a, b in zip(days, days[1:]))
            if sum(26 <= g <= 35 for g in gaps) >= 0.6 * len(gaps):
                text.append("about once a month")
            senders = Counter(s for h in hs for s in self._senders(h, emails, key if what == "word" else ""))
            if senders and senders.most_common(1)[0][1] >= max(2, len(hs) / 2):
                text.append(f"{senders.most_common(1)[0][1]} came with an email from {senders.most_common(1)[0][0]}")
            found.append((-len(text), -len(days), "; ".join(text)))
        return [x for *_, x in sorted(found)[:top]]

    def _session(self, shown: str, lessons: bool = False) -> None:
        book = "\n".join(f"{r['id']}: {self.book.describe(r, self.accounts)}" for r in self.book.rules) or "(empty)"
        messages = [{"role": "system", "content": LEARNER + self.listing},
                    {"role": "user", "content": f"The rulebook now:\n{book}\n\n{shown}"}]
        for step in range(MAX_TURNS):
            try:
                msg = self.backend.chat(messages, _learner_tools(lessons), key="learner", step=step)
            except Exception as exc:
                if self.verbose:
                    print("  learner failed:", exc, flush=True)
                return
            messages.append(msg)
            calls = msg.get("tool_calls") or []
            if not calls:
                return
            for c in calls:
                name, args = c["function"]["name"], c["function"].get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {}
                if name == "finish":
                    return
                with self._lock:
                    result = self._do(name, args)
                messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result, ensure_ascii=False)})

    def _do(self, name: str, args: dict) -> dict:
        try:
            if name == "save_rule":
                return self.book.propose(args, self.history, self.today, self.categories, self.accounts)
            if name == "test_words":
                rule = {"words": [w for x in args.get("words") or [] for w in _tokens(str(x))], "account": "", "kind": "expense",
                        "min_amount": None, "max_amount": None, "category": ""}
                return {"those_rows_were": self.book.test(rule, self.history, self.today)[2]} if rule["words"] else {
                    "error": "give at least one distinctive word"}
            if name == "save_lesson":
                return self.book.learn(args.get("lesson"), args.get("replaces") or "")
            if name == "drop_lesson":
                self.book.lessons = [x for x in self.book.lessons if x["id"] != str(args.get("id"))]
                return {"lessons_left": len(self.book.lessons)}
            if name == "drop_rule":
                return self.book.drop(str(args.get("id")))
        except (TypeError, ValueError, AttributeError) as exc:
            return {"error": f"bad arguments: {exc}"}
        return {"error": f"there is no tool called {name!r}"}


def account_names(history: list[dict]) -> dict[str, str]:
    """{account uid: a short name}, the most used first."""
    used = Counter(h.get("account_uid") for h in history if h.get("account_uid"))
    return {uid: f"acct{i}" for i, (uid, _) in enumerate(sorted(used.items(), key=lambda kv: (-kv[1], kv[0])), 1)}


# ---------------------------------------------------------------------------
# On your own data: make learn
# ---------------------------------------------------------------------------

def signed_off(runs_dir: Path, skip: set[str]) -> list[dict]:
    """Rows the agent investigated and the person then approved: its answer next to theirs."""
    from core.agent import _jsonl, approved_decisions
    truth, out = {d["zuid"]: d["category"] for d in approved_decisions(runs_dir)}, {}
    for f in sorted(Path(runs_dir).glob("*/staged.jsonl")):
        for r in _jsonl(f):
            a = r.get("agent") or {}
            if r.get("zuid") in truth and r["zuid"] not in skip and a.get("status") in ("suggested", "no_suggestion"):
                out[r["zuid"]] = {**r, "truth": truth[r["zuid"]], "why": a.get("reason", ""),
                                  "answer": a["category"] if a["status"] == "suggested" else "Uncategorized"}
    return list(out.values())


def learn(book: Rulebook, learner, classifier, history: list[dict], lines: list[dict], runs_dir: Path,
          emails: list[dict], today: str, lessons: bool = False) -> dict:
    """Write the first rulebook from the past, or revise it with the rows signed off since."""
    from core.agent import Agent, approved_decisions
    known = {h.get("zuid") for h in history}
    history = history + [d for d in approved_decisions(runs_dir) if d["zuid"] not in known]
    accounts, student = account_names(history), Learner(learner, book, lessons=lessons)
    report: dict = {}
    if not book.rules:
        report["studied"] = student.study(history, today, lines, accounts, emails)
    new = signed_off(runs_dir, set(book.used))
    if new:
        hidden = {r["zuid"] for r in new}
        blank = [{k: v for k, v in r.items() if k not in ("agent", "truth", "answer", "why")} for r in new]
        agent = Agent(classifier, [h for h in history if h.get("zuid") not in hidden], emails, blank, book=book)

        def refile(_):
            return [a["category"] if a["status"] == "suggested" else "Uncategorized" for a in map(agent.investigate, blank)]
        report["revised"] = student.revise(history, today, new, accounts, refile)
        book.used += sorted(hidden)
        book.save()
    return {**report, "new_rows": len(new), "rules": len(book.rules), "lessons": len(book.lessons)}


def main() -> None:
    """python -m core.rulebook: run it after signing off a statement. LEARNER_MODEL may differ from AGENT_MODEL."""
    from core.agent import DEFAULT_RULEBOOK, PROJECT_ROOT, _jsonl
    from core.categorize import DEFAULT_TRAIN_PATH
    from core.enrich import load_email_signals
    from core.llm import get_agent_backend, get_learner_backend
    learner, classifier = get_learner_backend(), get_agent_backend()
    if learner is None or not learner.available() or not classifier.available():
        raise SystemExit("The learner's or the agent's model is not reachable. Start Ollama, or check LEARNER_MODEL / AGENT_MODEL.")
    book = Rulebook(DEFAULT_RULEBOOK)
    lines = [r for r in _jsonl(PROJECT_ROOT / "data" / "golden" / "statement_train.jsonl") if r.get("category")]
    print(json.dumps(learn(book, learner, classifier, _jsonl(DEFAULT_TRAIN_PATH), lines, PROJECT_ROOT / "data" / "runs",
                           load_email_signals(), date.today().isoformat(),
                           lessons=os.environ.get("LEARNER_LESSONS") == "1"), indent=2, ensure_ascii=False))
    print("\n".join([*(f"{r['id']}: {book.describe(r)}" for r in book.rules), *(f"{x['id']}: {x['text']}" for x in book.lessons)]))


if __name__ == "__main__":
    main()
