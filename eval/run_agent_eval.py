"""
eval/run_agent_eval.py — Does the agent (core/agent.py) help on the rows the categorizer
could not place?

Runs the categorizer over labelled statement rows, hands the uncertain ones (unknown or
tier C) to the agent, and compares its suggestions with the true categories:

  before      share of all rows right with the categorizer alone
  after       the same if a person accepted every suggestion as is
  suggestions right / wrong, and how often it declined to answer

Two row sets:
  (default)   the sealed holdout, eval/statement_holdout.jsonl. For the final score only.
  --dev       5 folds cut from the TRAINING rows. Each fold's rows are removed from the history
              and the memories are rebuilt without them, in a temporary workspace. Choose the
              model and the prompt here, never on the holdout.

    python eval/run_agent_eval.py --dev --model qwen3.6,gpt-oss:20b
    python eval/run_agent_eval.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FOLDS = 5


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def _dump(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _as_row(rec: dict, res: dict) -> dict:
    """A labelled record as the agent sees it in production: a staged row, WITHOUT its label."""
    from core.agent import flow
    unknown = res["category"] == "Uncategorized"
    return {"zuid": rec.get("zuid"), "account_uid": rec.get("account_uid"), "descriptor": rec.get("descriptor", ""), "amount": rec.get("amount"),
            "currency": rec.get("currency"), "date_iso": rec.get("date_iso"), "type": flow(rec),
            "predicted_category": res["category"], "tier_abc": res["tier_abc"], "needs_review": unknown}


def score(backend, limit: int | None = None, verbose: bool = False) -> list[dict]:
    """One result per labelled row of this workspace's eval/statement_holdout.jsonl."""
    from core.agent import Agent, is_uncertain, mark_contested, mark_misfits
    from core.categorize import DEFAULT_TRAIN_PATH, Categorizer
    from core.enrich import load_email_signals

    records = [r for r in _jsonl(ROOT / "eval" / "statement_holdout.jsonl") if r.get("category")]
    cat = Categorizer(enable_llm=False)
    pairs = [(r, _as_row(r, cat.classify(r.get("descriptor", ""), r.get("memo", "")))) for r in records]
    context = [_as_row(r, {"category": "", "tier_abc": ""})
               for r in _jsonl(ROOT / "data" / "golden" / "statement_train.jsonl")] + [row for _, row in pairs]
    history, emails = _jsonl(DEFAULT_TRAIN_PATH), load_email_signals()
    mark_contested([row for _, row in pairs], history, emails)
    mark_misfits([row for _, row in pairs], history)
    agent = Agent(backend, history, emails, context)
    out, asked = [], 0
    for rec, row in pairs:
        res = {"truth": rec["category"], "before": row["predicted_category"], "after": row["predicted_category"],
               "group": None, "agent": None, "descriptor": row["descriptor"], "zuid": row["zuid"]}
        if is_uncertain(row) and (limit is None or asked < limit):
            asked += 1
            a = agent.investigate(row)
            res.update(agent=a, group="unknown" if row["needs_review"] else "low confidence" if row["tier_abc"] == "C"
                       else "misfit" if row.get("misfit") else "contested")
            if a["status"] == "suggested":
                res["after"] = a["category"]
            if verbose:
                mark = {"suggested": "right" if res["after"] == res["truth"] else "WRONG"}.get(a["status"], a["status"])
                print(f'  [{mark:13s}] {row["descriptor"][:44]:44s} {a["seconds"]:5.1f}s '
                      f'{len(a["steps"])} searches', file=sys.stderr, flush=True)
        out.append(res)
    return out


def _make_fold(ws: Path, hidden: set[str], stmt: list[dict]) -> Path:
    """A workspace whose history does not contain the hidden rows, with memories rebuilt from it."""
    for d in ("core", "connectors", "eval", "config"):
        if (ROOT / d).exists():
            shutil.copytree(ROOT / d, ws / d, ignore=shutil.ignore_patterns("__pycache__"))
    for f in sorted((ROOT / "data" / "golden").glob("*.jsonl")):
        _dump(ws / "data" / "golden" / f.name, [r for r in _jsonl(f) if r.get("zuid") not in hidden])
    _dump(ws / "eval" / "statement_holdout.jsonl", [r for r in stmt if r["zuid"] in hidden])
    (ws / "data" / "raw").mkdir()
    if (ROOT / "data" / "raw" / "emails").exists():
        os.symlink(ROOT / "data" / "raw" / "emails", ws / "data" / "raw" / "emails")
    for db in (ROOT / "data").glob("*.mmbak"):
        os.symlink(db, ws / "data" / db.name)
    for mod in ("core.memory", "core.merchant_memory"):
        subprocess.run([sys.executable, "-m", mod], cwd=ws, env={**os.environ, "PYTHONPATH": str(ws)},
                       check=True, capture_output=True)
    return ws


def dev_scores(models: list[str], limit: int | None) -> dict[str, list[dict]]:
    """{model: pooled results over the folds}. The folds are prepared once, in parallel; the
    model calls run one at a time, because a local server answers one request at a time."""
    stmt = _jsonl(ROOT / "data" / "golden" / "statement_train.jsonl")
    if not stmt:
        raise SystemExit("No data/golden/statement_train.jsonl. Run `make golden` first.")
    folds: list[set[str]] = [set() for _ in range(FOLDS)]
    for r in stmt:
        folds[int(hashlib.sha1(f"dev{r['zuid']}".encode()).hexdigest(), 16) % FOLDS].add(r["zuid"])
    results: dict[str, list[dict]] = {}
    with tempfile.TemporaryDirectory(prefix="agent-dev-") as tmp:
        with ThreadPoolExecutor(FOLDS) as pool:
            spaces = list(pool.map(lambda k: _make_fold(Path(tmp) / f"fold{k}", folds[k], stmt), range(FOLDS)))
        for model in models:
            pooled: list[dict] = []
            for ws in spaces:
                subprocess.run([sys.executable, "eval/run_agent_eval.py", "--raw", "part.json", "--model", model,
                                *(["--limit", str(limit)] if limit is not None else [])],
                               cwd=ws, env={**os.environ, "PYTHONPATH": str(ws)}, check=True)
                pooled += json.loads((ws / "part.json").read_text())
            results[model] = pooled
            _report("dev", model, pooled)
    return results


def _report(split: str, model: str, results: list[dict]) -> dict:
    """Print the summary and keep it, with the per-row investigations, under eval/ (git-ignored)."""
    summary = {"split": split, **summarize(results, model)}
    tag = f"dev_{re.sub(r'[^A-Za-z0-9.]+', '-', model)}" if split == "dev" else "holdout"
    (ROOT / "eval" / f"agent_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _dump(ROOT / "eval" / f"agent_{tag}_rows.jsonl", results)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def summarize(results: list[dict], model: str) -> dict:
    asked = [r for r in results if r["agent"]]
    sug = [r for r in asked if r["agent"]["status"] == "suggested"]
    right = lambda rows, k="after": sum(r[k] == r["truth"] for r in rows)  # noqa: E731
    secs = sorted(r["agent"]["seconds"] for r in asked)
    n = len(results) or 1
    return {
        "model": model, "rows": len(results), "uncertain": len(asked),
        "accuracy_before": round(right(results, "before") / n, 4), "accuracy_after": round(right(results) / n, 4),
        "correct_before": right(results, "before"), "correct_after": right(results),
        "suggested": len(sug), "suggested_right": right(sug), "suggested_wrong": len(sug) - right(sug),
        "declined": sum(r["agent"]["status"] == "no_suggestion" for r in asked),
        "errors": sum(r["agent"]["status"] == "error" for r in asked),
        "by_confidence": {c: f"{right(g)}/{len(g)}" for c in ("high", "medium", "low")
                          if (g := [r for r in sug if r["agent"]["confidence"] == c])},
        "by_group": {g: {"rows": len(rows), "right_before": right(rows, "before"), "right_after": right(rows),
                         "suggested": sum(r["agent"]["status"] == "suggested" for r in rows)}
                     for g in ("unknown", "low confidence", "misfit", "contested") if (rows := [r for r in asked if r["group"] == g])},
        "tools_used": dict(Counter(s["tool"] for r in asked for s in r["agent"]["steps"]).most_common()),
        "seconds_median": secs[len(secs) // 2] if secs else None, "seconds_max": secs[-1] if secs else None,
    }


def main() -> None:
    from core.llm import DEFAULT_AGENT_MODEL, get_agent_backend
    ap = argparse.ArgumentParser(description="Score the agent on labelled uncertain rows")
    ap.add_argument("--dev", action="store_true", help="folds cut from the training rows (for tuning)")
    ap.add_argument("--model", help="overrides AGENT_MODEL; with --dev, a comma-separated list to compare")
    ap.add_argument("--limit", type=int, help="at most this many uncertain rows (per fold with --dev)")
    ap.add_argument("--raw", type=Path, help=argparse.SUPPRESS)      # one fold's results, for --dev
    ap.add_argument("--record", type=Path, help=argparse.SUPPRESS)   # keep the model's turns, for demo/benchmark.py
    args = ap.parse_args()
    if args.dev:
        models = (args.model or os.environ.get("AGENT_MODEL", DEFAULT_AGENT_MODEL)).split(",")
        dev_scores(models, args.limit)
        return
    if args.model:
        os.environ["AGENT_MODEL"] = args.model
    backend = get_agent_backend()
    if backend is None or not backend.available():
        raise SystemExit("The agent's model is not reachable. Start Ollama, or check AGENT_MODEL.")
    if args.record:
        from core.llm import Recorder
        backend = Recorder(backend)
    results = score(backend, args.limit, verbose=True)
    if args.record:
        backend.save(args.record)
    if args.raw:
        args.raw.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
    else:
        _report("holdout", backend.model, results)


if __name__ == "__main__":
    main()
