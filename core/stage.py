"""
core/stage.py — Phase 3 staging.

Takes categorized proposals (from `core.categorize.run_categorize` → proposals.jsonl)
and prepares them for human review + commit:

  1. Dedup against existing MM history by ZUID (read-only) AND within the batch.
  2. Write `<run>/staged.jsonl` — one review record per NEW transaction, carrying the
     prediction, tier/confidence, rationale, email enrichment, and a `decision` field
     (defaults to "pending" — a human must sign off on EVERY row before commit).
  3. Copy the ORIGINAL `.mmbak` → `<run>/staged.mmbak` (a clean working copy; commit
     writes approved rows into this copy, NEVER the original).
  4. Write `<run>/staged_review.csv` — a human-readable preview.

Determinism: same proposals + same DB → same staged output (rows sorted by
date, amount, zuid). The original `.mmbak` is opened read-only and never modified.
"""

from __future__ import annotations

import csv
import glob
import json
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# Map StatementTx.type / golden type_name → MM ZDO_TYPE
TYPE_TO_ZDO = {
    "income": "0",
    "expense": "1",
    "transfer_out": "3",
    "transfer_in": "4",
    "transfer": "3",
}


def _find_db() -> Optional[Path]:
    files = sorted(glob.glob(str(DATA_DIR / "*.mmbak")))
    return Path(files[0]) if files else None


def _existing_zuids(db_path: Path) -> set[str]:
    """All ZUIDs already in the live MM DB (read-only) — the dedup key set."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return {r[0] for r in con.execute("SELECT ZUID FROM ZINOUTCOME WHERE ZUID IS NOT NULL")}
    finally:
        con.close()


def _proposal_zuid(p: dict) -> str:
    """The stable dedup key for a proposal (synthetic ZUID for new statement rows)."""
    return p.get("zuid") or p.get("zuidkey") or ""


# Confidence tier at which we roll a leaf prediction UP to its parent for review.
# Tier C = the categorizer's own "needs review" bucket (low-confidence kNN / no match).
# For those, a broad-but-safe PARENT bucket is a better default than a shaky leaf —
# the human narrows it to a leaf at sign-off (docs/design.md, Locked decisions: human signs off on all).
_ROLLUP_REVIEW_TIER = "C"


def _to_staged_record(p: dict, parent_map: Optional[dict] = None) -> dict:
    """Normalize a categorized proposal into a review record.

    When the prediction is low-confidence (tier C) AND the predicted leaf has a parent,
    the DEFAULT (`final_category`) is rolled up to that parent — a safe broad bucket the
    human can narrow. `parent_map` = {leaf_uid: {parent_uid, parent_name}} from
    core.taxonomy.load_parent_uid_map.
    """
    parent_map = parent_map or {}
    type_name = p.get("type") or p.get("type_name") or "expense"
    pred_cat = p.get("predicted_category") or "Uncategorized"
    pred_uid = p.get("predicted_category_uid")
    tier_abc = p.get("prediction_tier_abc") or "C"
    is_transfer = bool(p.get("is_transfer", False))

    # Default review choice = the leaf prediction.
    final_cat, final_uid = pred_cat, pred_uid
    rolled_up_from = None
    parent_info = parent_map.get(pred_uid or "")
    if tier_abc == _ROLLUP_REVIEW_TIER and parent_info and pred_cat != "Uncategorized":
        # Low-confidence → propose the PARENT bucket (commit-able uid), human picks leaf.
        rolled_up_from = pred_cat
        final_cat = parent_info["parent_name"] or pred_cat
        final_uid = parent_info["parent_uid"] or pred_uid

    # "Unknown" = a non-transfer the categorizer could not resolve to a commit-able
    # category (e.g. a cryptic person-to-person UPI payment with no statement or email
    # signal). It is NOT guessed: it is surfaced for the human to TAG at sign-off.
    # The review UI defaults its category picker to a blank option and the commit path
    # skips it as "incomplete" until tagged, so an unknown can never auto-commit a wrong
    # category. (Transfers are routed, not "unknown", so they're excluded.)
    needs_review = (not is_transfer) and (not final_uid or final_cat == "Uncategorized")

    return {
        "zuid": _proposal_zuid(p),
        "date_iso": p.get("post_date_iso") or p.get("date_iso") or "",
        "amount": round(float(p.get("amount", 0) or 0), 2),
        "currency": p.get("currency") or "INR",
        "type": type_name,
        "zdo_type": TYPE_TO_ZDO.get(type_name, "1"),
        "account": p.get("account") or p.get("account_name") or "",
        "account_uid": p.get("account_uid") or "",
        "descriptor": p.get("raw_descriptor") or p.get("descriptor") or "",
        # prediction
        "predicted_category": pred_cat,
        "predicted_category_uid": pred_uid,
        "tier": p.get("prediction_tier") or "",
        "tier_abc": tier_abc,
        "confidence": round(float(p.get("prediction_confidence", 0) or 0), 3),
        "rationale": p.get("prediction_rationale") or "",
        # Email enrichment (shown in the sign-off UI; None when no email matched).
        "email_context": p.get("email_context"),
        "email_matched": bool(p.get("email_match")),
        "email_subject": p.get("email_subject"),
        "email_from": p.get("email_from"),
        "email_snippet": p.get("email_snippet"),
        "email_date": p.get("email_date"),
        "email_days_apart": p.get("email_days_apart"),
        "email_message_id": p.get("email_message_id"),
        # True when this parsed row already exists in MM (shown as "already recorded";
        # its zuid is the MM zuid so commit dedups it). Default False.
        "already_in_mm": bool(p.get("already_in_mm")),
        "is_transfer": is_transfer,
        # Destination ZASSETUID for a transfer (autopay→card / broker→Investment).
        # Carried through so commit can write MM's two-leg double-entry; None when the
        # destination is unknown (a generic transfer the human resolves at sign-off).
        "dest_account_uid": p.get("dest_account_uid"),
        # parent rollup for review (low-confidence leaves default to their parent)
        "rolled_up_from": rolled_up_from,
        # True → an "unknown" the human MUST tag at sign-off before it can commit.
        "needs_review": needs_review,
        # review decision — a human sets this in the review UI. Never auto-approved.
        "decision": "pending",  # pending | approved | rejected
        "final_category": final_cat,
        "final_category_uid": final_uid,
    }


def run_stage(run_dir: Path, db_path: Optional[Path] = None,
              dedup_against_mm: bool = True) -> dict:
    """Stage proposals for review. Returns a summary dict.

    dedup_against_mm: when True (default, the autopilot/backfill path) rows whose ZUID is
    already in MM are dropped. The single-statement sign-off UI passes False so it can
    REVEAL every parsed row (already-recorded ones keep their MM zuid + an `already_in_mm`
    flag, so commit still dedups them — they just stay visible for context)."""
    proposals_path = run_dir / "proposals.jsonl"
    if not proposals_path.exists():
        print(f"ERROR: {proposals_path} not found. Run 'make categorize' first.", file=sys.stderr)
        return {"staged": 0, "duplicates": 0}

    if db_path is None:
        db_path = _find_db()
    if db_path is None or not db_path.exists():
        print("ERROR: no .mmbak found in data/.", file=sys.stderr)
        return {"staged": 0, "duplicates": 0}

    existing = _existing_zuids(db_path)

    # Leaf→parent map (with commit-able parent UIDs) for the low-confidence rollup.
    try:
        from core.taxonomy import load_parent_uid_map
        parent_map = load_parent_uid_map(db_path)
    except Exception:
        parent_map = {}

    staged: list[dict] = []
    seen: set[str] = set()
    duplicates = 0
    with open(proposals_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            p = json.loads(line)
            zuid = _proposal_zuid(p)
            if not zuid:
                continue
            if zuid in seen or (dedup_against_mm and zuid in existing):
                duplicates += 1
                continue
            seen.add(zuid)
            staged.append(_to_staged_record(p, parent_map))

    # Deterministic order
    staged.sort(key=lambda r: (r["date_iso"], r["amount"], r["zuid"]))

    # 1) staged.jsonl
    staged_path = run_dir / "staged.jsonl"
    with open(staged_path, "w", encoding="utf-8") as f:
        for r in staged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 2) clean DB working copy (commit writes into THIS, never the original)
    staged_db = run_dir / "staged.mmbak"
    shutil.copy2(db_path, staged_db)

    # 3) human-readable CSV preview
    csv_path = run_dir / "staged_review.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "amount", "type", "account", "descriptor",
                    "predicted_category", "tier", "confidence", "needs_review",
                    "rationale", "decision"])
        for r in staged:
            w.writerow([r["date_iso"], r["amount"], r["type"], r["account"], r["descriptor"],
                        r["predicted_category"], f'{r["tier"]}/{r["tier_abc"]}',
                        r["confidence"], "UNKNOWN→tag" if r.get("needs_review") else "",
                        r["rationale"], r["decision"]])

    summary = {
        "staged": len(staged),
        "duplicates": duplicates,
        "staged_jsonl": str(staged_path),
        "staged_db": str(staged_db),
        "review_csv": str(csv_path),
        "tier_a": sum(1 for r in staged if r["tier_abc"] == "A"),
        "tier_b": sum(1 for r in staged if r["tier_abc"] == "B"),
        "tier_c": sum(1 for r in staged if r["tier_abc"] == "C"),
        # "unknown" rows awaiting a human tag (cannot commit until tagged)
        "needs_review": sum(1 for r in staged if r.get("needs_review")),
    }
    return summary


def _latest_run() -> Optional[Path]:
    runs = sorted((PROJECT_ROOT / "data" / "runs").glob("*/"), reverse=True)
    return Path(runs[0]) if runs else None


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Phase 3 stage")
    ap.add_argument("--run", default=None, help="Run dir name (default: latest)")
    args = ap.parse_args()

    run_dir = (PROJECT_ROOT / "data" / "runs" / args.run) if args.run else _latest_run()
    if run_dir is None:
        print("ERROR: no run dir. Run extract/match/categorize first.", file=sys.stderr)
        sys.exit(1)

    print(f"==> Staging: {run_dir}")
    s = run_stage(run_dir)
    print(f"    staged   : {s['staged']}  (A={s.get('tier_a',0)} B={s.get('tier_b',0)} C={s.get('tier_c',0)})")
    print(f"    unknown  : {s.get('needs_review',0)} need a human tag at sign-off (cannot commit until tagged)")
    print(f"    dedup'd  : {s['duplicates']} already in MM / batch")
    print(f"    review   : {s.get('review_csv','')}")
    print(f"    db copy  : {s.get('staged_db','')}")
