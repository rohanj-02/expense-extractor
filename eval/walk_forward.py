"""
eval/walk_forward.py — The agent as it would really be used: learn up to a date, file the next months,
and learn again from each month the person signs off.

  1. Everything after --until is hidden: history, statement lines, memories.
  2. The learner (core/rulebook.py) reads the past and writes a rulebook. With --practice N the
     classifier first files the last N months before the date blind, and the learner writes rules
     from its mistakes (and, with --lessons, free-text advice).
  3. The classifier (core/agent.py) files every line of the next month. No keyword rules, no
     cascade: it has the rulebook, past expenses, emails and nearby transactions.
  4. The month is scored. Only then are its true labels added to the history, and the learner
     revises the rulebook. Then the next month.

Compared, on the same lines and the same knowledge at each point:
  keyword rules   the fixed rules in config/rules.yaml, which never learn
  cascade         the whole non-LLM categorizer, retrained before each month

    python eval/walk_forward.py --until 2025-09-30 --months 3 --model qwen3.6 --learner muse-glimmer-1.5:30b

--no-book leaves the learner out; --frozen never reveals a month (what drift costs).
The sealed holdout is not used: its rows are removed from the training files when those are built.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.run_agent_eval import _as_row, _jsonl, _make_fold  # noqa: E402

CASCADE = """import json,sys
sys.path.insert(0,'.')
from core.categorize import Categorizer
full, rules = Categorizer(enable_llm=False), Categorizer(enable_llm=False, learned=False)
for l in open('eval/statement_holdout.jsonl'):
    r = json.loads(l)
    print(json.dumps([r['zuid'], *(c.classify(r['descriptor'], r.get('memo', ''))['category'] for c in (rules, full))]))
"""


def _months(until: str, n: int, start: int = 0) -> list[str]:
    """n months in a row, from the one after `until` (start=0) or `start` months away from it."""
    y, m = int(until[:4]), int(until[5:7])
    return [f"{y + (m + i) // 12}-{(m + i) % 12 + 1:02d}" for i in range(start, start + n)]


def baselines(month: str, stmt: list[dict]) -> dict[str, tuple[str, str]]:
    """{zuid: (keyword rules, cascade)}, both built from what was known before the month."""
    golden = [r for f in (ROOT / "data" / "golden").glob("*.jsonl") for r in _jsonl(f)]
    hidden = {r["zuid"] for r in golden if (r.get("date_iso") or "") >= f"{month}-01"}
    with tempfile.TemporaryDirectory(prefix="walk-") as tmp:
        ws = _make_fold(Path(tmp) / "ws", hidden, stmt)
        out = subprocess.run([sys.executable, "-c", CASCADE], cwd=ws, check=True, capture_output=True, text=True).stdout
    return {z: (a, b) for z, a, b in map(json.loads, out.splitlines())}


def walk(classifier, learner, until: str, months: int, frozen: bool = False, book_path: Path | None = None,
         limit: int | None = None, jobs: int = 1, practice: int = 0, lessons: bool = False) -> list[dict]:
    from core.agent import Agent
    from core.enrich import load_email_signals
    from core.rulebook import Learner, Rulebook, account_names
    stmt = [r for r in _jsonl(ROOT / "data" / "golden" / "statement_train.jsonl") if r.get("category")]
    everything, emails = _jsonl(ROOT / "data" / "golden" / "combined_train.jsonl"), load_email_signals()
    known = lambda day: [h for h in everything if (h.get("date_iso") or "9") < day]  # noqa: E731
    test = _months(until, months)
    calendar = _months(until, months + practice, start=-practice)
    first = calendar[0] + "-01"
    history, accounts = known(first), account_names(known(test[0] + "-01"))
    book = student = None
    if learner is not None:
        book = Rulebook(book_path)
        student = Learner(learner, book, verbose=True, jobs=jobs, lessons=lessons)
        if not book.rules:
            t0 = time.time()
            student.study(history, first, [r for r in stmt if r["date_iso"] < first], accounts, emails)
            print(f"learner: {len(book.rules)} rules from the past, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    out = []
    for month in calendar:
        rows = [r for r in stmt if r["date_iso"][:7] == month][:limit]
        if not frozen:
            history = known(f"{month}-01")
        if student is not None and month == test[0] and practice:
            student.study(history, f"{month}-01", [r for r in stmt if r["date_iso"] < f"{month}-01"], accounts, emails)
            print(f"rulebook at the start of the test: {len(book.rules)} rules, {len(book.lessons)} lessons", flush=True)
        base = baselines(month, stmt) if month in test else {r["zuid"]: ("", "") for r in rows}
        blank = [_as_row(r, {"category": "Uncategorized", "tier_abc": "C"}) for r in rows]
        agent = Agent(classifier, history, emails, blank, book=book)
        scored = []
        with ThreadPoolExecutor(jobs) as pool:
            answers = list(pool.map(agent.investigate, blank))
        for rec, a in zip(rows, answers):
            res = {"zuid": rec["zuid"], "month": month, "descriptor": rec["descriptor"], "truth": rec["category"],
                   "keyword_rules": base[rec["zuid"]][0], "cascade": base[rec["zuid"]][1],
                   "answer": a["category"] if a["status"] == "suggested" else "Uncategorized", "agent": a}
            scored.append(res)
            print(f"  [{'right' if res['answer'] == res['truth'] else 'WRONG' if a['status'] == 'suggested' else a['status']:13s}]"
                  f" {a['seconds']:5.1f}s", file=sys.stderr, flush=True)
        if month in test:
            out += scored
            report(scored, month)
        else:
            print(f"practice {month}: agent {sum(s['answer'] == s['truth'] for s in scored)} of {len(scored)}", flush=True)
        if student is not None and (month not in test or not frozen) and month != calendar[-1]:
            y, m = map(int, month.split("-"))
            after = f"{y + m // 12}-{m % 12 + 1:02d}-01"
            shown = [{**rec, **row, "type_name": rec.get("type_name"), "answer": s["answer"], "truth": s["truth"],
                      "why": s["agent"]["reason"]}
                     for rec, row, s in zip(rows, blank, scored)]
            def refile(_):
                with ThreadPoolExecutor(jobs) as pool:
                    return [a["category"] if a["status"] == "suggested" else "Uncategorized"
                            for a in pool.map(agent.investigate, blank)]
            print(f"learner after {month}: {student.revise(known(after), after, shown, accounts, refile)}, "
                  f"{len(book.rules)} rules", flush=True)
    return out


def report(rows: list[dict], name: str) -> None:
    n = len(rows) or 1
    right = lambda k: sum(r[k] == r["truth"] for r in rows)  # noqa: E731
    print(f"{name:8s} {len(rows):3d} rows | keyword rules {right('keyword_rules')} ({right('keyword_rules') / n:.0%}) | "
          f"cascade {right('cascade')} ({right('cascade') / n:.0%}) | agent {right('answer')} ({right('answer') / n:.0%})", flush=True)


def main() -> None:
    from core.llm import DEFAULT_AGENT_MODEL, OllamaChat
    ap = argparse.ArgumentParser(description="Learn up to a date, then file the next months")
    ap.add_argument("--until", default="2025-09-30")
    ap.add_argument("--months", type=int, default=3)
    ap.add_argument("--model", default=DEFAULT_AGENT_MODEL)
    ap.add_argument("--think", default="")
    ap.add_argument("--learner", default="")
    ap.add_argument("--learner-think", default="")
    ap.add_argument("--no-book", action="store_true")
    ap.add_argument("--frozen", action="store_true")
    ap.add_argument("--limit", type=int, help="rows per month")
    ap.add_argument("--practice", type=int, default=0, help="months before --until to practise on")
    ap.add_argument("--lessons", action="store_true", help="let the learner also write free-text advice")
    ap.add_argument("--jobs", type=int, default=1, help="rows filed at the same time, if the model server can")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    learner = None if args.no_book else OllamaChat(args.learner or args.model, think=args.learner_think or args.think, timeout=900,
                                                 max_tokens=12000, context=32768)
    book = args.out.with_suffix(".book.json")
    book.unlink(missing_ok=True)
    rows = walk(OllamaChat(args.model, think=args.think), learner, args.until, args.months, args.frozen, book, args.limit, args.jobs, args.practice,
                args.lessons)
    args.out.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    report(rows, "all")


if __name__ == "__main__":
    main()
