#!/usr/bin/env python3
"""
scripts/autopilot.py — Phase 5: daily incremental run.

One command that does the daily loop end-to-end and leaves a review-ready batch:

  (1) ingest   pull new emails + statement attachments since the cursor (best-effort;
               OAuth/IMAP if credentials are present, else skipped with a note). Emailed
               bank-statement PDFs are saved to data/raw/attachments/<msg>/<file>.pdf.
  (2) extract  email signals from data/raw/emails
  (3) parse    statements from BOTH data/raw/attachments (emailed statements) AND
               --statements-dir (default data/raw/statements_in, a manual drop folder)
  (4) stage    the rows MISSING from MM → categorize (combined model + email +
               transfer routing) → staged.jsonl + staged.mmbak + staged_review.csv

NOTHING is auto-committed (docs/design.md, Locked decisions): the human reviews, then `core.commit` flushes
approved rows into the run's DB copy. Schedule it daily, e.g. cron:

    0 8 * * *  cd /path/to/expenses && .venv/bin/python scripts/autopilot.py >> data/autopilot.log 2>&1

Usage:
  .venv/bin/python scripts/autopilot.py [--year 2026] [--statements-dir DIR]
                                        [--no-ingest] [--limit N]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.accounts import load_accounts                        # noqa: E402
from core.pipeline import stage_missing_statements             # noqa: E402
from core.statement_golden import parse_year_statements        # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "data" / "runs"
# Emailed bank statements land here (connectors.gmail.fetch_messages default).
ATTACHMENT_DIR = PROJECT_ROOT / "data" / "raw" / "attachments"
# A manual drop folder for statements the user downloads by hand.
DEFAULT_STATEMENTS_DIR = PROJECT_ROOT / "data" / "raw" / "statements_in"


def _try_ingest() -> str:
    """Run `core.ingest` to pull new mail. Best-effort: never fails the run."""
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "core.ingest"],
            cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=600,
        )
        tail = (proc.stdout or proc.stderr or "").strip().splitlines()
        return "ok: " + (tail[-1] if tail else "(no output)")
    except Exception as exc:
        return f"skipped ({exc})"


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 5 — daily autopilot (stage for review)")
    ap.add_argument("--year", default=str(datetime.now().year),
                    help="year to scope statement parsing/MM comparison (default: current)")
    ap.add_argument("--statements-dir", default=str(DEFAULT_STATEMENTS_DIR))
    ap.add_argument("--no-ingest", action="store_true", help="skip the Gmail pull")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    print(f"==> [1/4] ingest")
    print(f"    {('skipped (--no-ingest)' if args.no_ingest else _try_ingest())}")

    stmt_dir = Path(args.statements_dir)
    accounts = load_accounts()
    # Parse BOTH the emailed-statement cache (filled by ingest above) AND the manual
    # drop folder. parse_year_statements dedups identical PDFs by content sha1, scopes
    # to `year`, skips encrypted/no-account docs — so this is safe to re-run daily.
    parse_dirs = [d for d in (ATTACHMENT_DIR, stmt_dir) if d.exists()]
    print(f"==> [2/4] parse statements for {args.year} in: "
          f"{', '.join(str(d) for d in parse_dirs) or '(no dirs found)'}")
    if not parse_dirs:
        print(f"    no statement dirs found ({ATTACHMENT_DIR}, {stmt_dir}) — nothing to parse.")
        return 0
    stmt_txs = parse_year_statements(parse_dirs, accounts, args.year, verbose=False)
    print(f"    parsed {len(stmt_txs)} statement txns")
    if not stmt_txs:
        print("    Nothing to do (no statement txns for the year in those dirs).")
        return 0

    run_id = "autopilot_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / run_id
    print(f"==> [3/4] match ↔ MM + [4/4] categorize + stage")
    rep = stage_missing_statements(stmt_txs, run_dir, mm_year=args.year, limit=args.limit)

    s = rep["stage_summary"]
    print("\n" + "=" * 56)
    print(f"  AUTOPILOT — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 56)
    print(f"  Parsed / already-in-MM : {rep['parsed']} / {rep['matched_in_mm']}")
    print(f"  MM-missing candidates  : {rep['missing']}  "
          f"(skipped {rep.get('skipped_small', 0)} ₹≤2 micro-charges)")
    print(f"  Staged for review      : {s['staged']}   (A={s.get('tier_a',0)} "
          f"B={s.get('tier_b',0)} C={s.get('tier_c',0)})")
    print(f"  Transfers flagged      : {rep['transfers']}")
    print(f"  Unknown → tag at review: {s.get('needs_review', rep['uncategorized'])}"
          f"   (cryptic/no-signal; tag at sign-off)")
    if s.get("staged", 0):
        print(f"\n  Review : python -m web.review_app --run {run_id}")
        print(f"  Commit : python -m core.commit --run {run_id}   (after sign-off)")
    else:
        print(f"\n  Nothing new to review.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
