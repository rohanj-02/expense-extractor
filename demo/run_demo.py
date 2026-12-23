"""
demo/run_demo.py — Run the real pipeline end to end on SYNTHETIC data, then (optionally)
open the sign-off UI on the results.

Copies the code into a throwaway workspace (default .demo/), so every stage's
PROJECT_ROOT is that workspace and the repo's own data/ is never read or written.
Writes a synthetic world (demo/synth.py) around the committed mock statements in
demo/sample_data/, and runs the stage CLIs in order with fixture-mode Gmail and the
recorded (mock) LLM. The agent's model turns are recorded too (demo/agent_replay.json, made by
demo/record_agent.py); its searches run for real. No accounts, no network, no paid APIs.

    uv run python -m demo.run_demo [--workdir .demo] [--fresh] [--serve] [--port 5001]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CODE = ["core", "connectors", "web", "eval/run_eval.py",
        "demo/__init__.py", "demo/synth.py", "demo/statements.py", "demo/record_agent.py",
        "demo/agent_replay.json"]
BATCH_RUN = "demo_batch"


def _env(workdir: Path) -> dict:
    from demo.synth import CARD_UID
    return {**os.environ, "EXPENSE_FIXTURE_MODE": "1", "GMAIL_AUTH_MODE": "fixture",
            "LLM_BACKEND": "mock", "LLM_MOCK_FIXTURES": str(workdir / "demo" / "llm_fixtures.json"),
            "PIPELINE_LLM": "1", "PIPELINE_AGENT": "1",
            "AGENT_BACKEND": "ollama" if os.environ.get("DEMO_AGENT_LIVE") else "replay",
            "AGENT_REPLAY": str(workdir / "demo" / "agent_replay.json"), "MM_BACKUP": str(workdir / "data" / "demo.mmbak"),
            "MATCH_EVAL_ACCOUNT": CARD_UID, "PYTHONPATH": str(workdir)}


def _sh(workdir: Path, *args: str) -> str:
    res = subprocess.run([sys.executable, *args], cwd=workdir, env=_env(workdir),
                         capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} failed:\n{res.stdout[-2000:]}\n{res.stderr[-2000:]}")
    return res.stdout


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] \
        if path.exists() else []


def prepare(workdir: Path) -> dict:
    from demo.synth import build_world
    workdir.mkdir(parents=True, exist_ok=True)
    for rel in CODE:
        src, dst = REPO / rel, workdir / rel
        if not src.exists():
            continue                                # agent_replay.json before its first recording
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    return build_world(workdir, samples=REPO / "demo" / "sample_data")


def _outcome(row: dict) -> str:
    """What the pipeline concluded for a staged row, in the vocabulary of truth.json."""
    if row.get("is_transfer"):
        return "transfer"
    if row.get("needs_review"):
        return "unknown"
    return row.get("rolled_up_from") or row.get("final_category") or "unknown"


def approve_all(run_dir: Path) -> int:
    """TESTS ONLY: stands in for the human at the review screen and approves every staged row
    that has a category. Unknowns stay pending, as they would until a person tags them."""
    staged = _jsonl(run_dir / "staged.jsonl")
    decisions = {r["zuid"]: {"decision": "approved", "category": r.get("final_category"),
                             "category_uid": r.get("final_category_uid")}
                 for r in staged if r.get("final_category_uid") and not r.get("already_in_mm")}
    (run_dir / "decisions.json").write_text(json.dumps(decisions, indent=2), encoding="utf-8")
    return len(decisions)


def run_demo(workdir: Path) -> dict:
    world = prepare(workdir)
    for stage in (["-m", "core.golden"], ["-m", "core.memory"], ["-m", "core.merchant_memory"],
                  ["-m", "core.ingest"], ["-m", "core.extract", "--run", BATCH_RUN],
                  ["-m", "core.match", "--run", BATCH_RUN], ["eval/run_eval.py"]):
        _sh(workdir, *stage)

    truth = json.loads((workdir / "demo" / "truth.json").read_text())
    agent_truth = json.loads((workdir / "demo" / "agent_truth.json").read_text())
    statements, investigated = [], []
    for pdf in sorted((workdir / "data" / "raw" / "statements_in").glob("*.pdf")):
        _sh(workdir, "-m", "core.pipeline", str(pdf), "--run", pdf.stem)
        run_dir = workdir / "data" / "runs" / pdf.stem
        report = json.loads((run_dir / "report.json").read_text())
        staged = _jsonl(run_dir / "staged.jsonl")
        investigated += [r for r in staged if r.get("agent")]
        scored = [r for r in staged if r["descriptor"] in truth and not r.get("already_in_mm")]
        statements.append({
            "run": pdf.stem, "file": pdf.name, "account": report.get("account"),
            "rows": len(staged), "already_in_mm": report.get("already_in_mm", 0),
            "with_email": sum(1 for r in staged if r.get("email_matched")),
            "transfers": sum(1 for r in staged if r.get("is_transfer")),
            "unknown_to_tag": sum(1 for r in staged if r.get("needs_review")),
            "tiers": dict(sorted(Counter(r.get("tier") or "none" for r in staged).items())),
            "correct": sum(1 for r in scored if _outcome(r) == (truth[r["descriptor"]] or "unknown")),
            "scored": len(scored),
        })

    batch = workdir / "data" / "runs" / BATCH_RUN
    stmt = _jsonl(batch / "statement_tx.jsonl")
    signals = _jsonl(batch / "email_signals.jsonl")
    matches = _jsonl(batch / "matches.jsonl")
    metrics = json.loads((workdir / "eval" / "metrics.json").read_text())
    summary = {
        "world": world,
        "statement_rows": len(stmt),
        "emails": len(signals),
        "emails_linked": len({m["message_id"] for m in matches}),
        "statement_rows_with_email": len({m.get("tx_zuidkey") for m in matches}),
        "expenses_created_by_email": 0,   # statements are the source of truth: emails only enrich
        "statements": statements,
        "agent": {
            "model": next((r["agent"]["model"] for r in investigated), None),
            "investigated": len(investigated),
            "suggested": sum(r["agent"]["status"] == "suggested" for r in investigated),
            "suggested_right": sum(r["agent"]["status"] == "suggested"
                                   and r["agent"]["category"] == agent_truth.get(r["descriptor"]) for r in investigated),
            "searches": sum(len(r["agent"]["steps"]) for r in investigated),
        },
        "metrics": {k: metrics.get(k) for k in ("category_accuracy", "coverage", "tier_a_precision",
                                                 "match_precision", "match_recall", "match_f1",
                                                 "evaluated")},
    }
    from demo.benchmark import REPLAY, REPLAY_FIRST, score
    if REPLAY.exists():                     # absent only before its first recording
        summary["agent_benchmark"] = score()    # separate synthetic train/test sets; see demo/benchmark.py
    if REPLAY_FIRST.exists():
        summary["agent_first_benchmark"] = score(first=True)
    (workdir / "data" / "runs" / "demo_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def serve(workdir: Path, port: int) -> None:
    print(f"\n==> Sign-off UI on the demo data: http://127.0.0.1:{port}/   (Ctrl-C to stop)\n")
    try:
        res = subprocess.run([sys.executable, "-m", "web.signoff_app", "--port", str(port)],
                             cwd=workdir, env=_env(workdir), check=False)
        if res.returncode not in (0, -2, 130):
            print(f"The UI server exited ({res.returncode}). Is port {port} free? "
                  f"Try `make demo-ui PORT=5050`.", file=sys.stderr)
    except KeyboardInterrupt:
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default=str(REPO / ".demo"))
    ap.add_argument("--fresh", action="store_true", help="delete the workspace first")
    ap.add_argument("--serve", action="store_true", help="open the sign-off UI when done")
    ap.add_argument("--serve-only", action="store_true", help="open the UI on the last demo run")
    ap.add_argument("--port", type=int, default=5001)
    args = ap.parse_args()
    wd = Path(args.workdir)
    if args.serve_only:
        if not (wd / "data" / "runs").exists():
            raise SystemExit(f"No demo run in {wd}. Run `make demo` first.")
        serve(wd, args.port)
        return
    if args.fresh and wd.exists():
        shutil.rmtree(wd)
    s = run_demo(wd)
    print(json.dumps(s, indent=2))
    if args.serve:
        serve(wd, args.port)


if __name__ == "__main__":
    main()
