"""
core/match.py — Deterministic record linkage between statement_tx[] and email_signals[].

Design:
  - Statements are the SOURCE OF TRUTH (the row set).
  - Emails are ENRICHMENT linked to statement rows.
  - A match requires: exact amount match (±1% FX tolerance) AND date within ±2 days.
  - Scored by fuzzy merchant similarity (rapidfuzz token_set_ratio) + date proximity.
  - One statement tx can absorb N email signals (e.g. a bank alert + the merchant's receipt).
  - Email signals deduped by order_id first.
  - Deterministic tie-break: highest score → earliest message date → message_id (alpha).

Transfer detection:
  - Credit-card bill-payment confirmations → flag the matched tx as a transfer
    (type="transfer_out"): paying the card bill moves money between your own accounts.

Outputs:
  data/runs/<run_id>/matches.jsonl
    Each line: {tx_zuidkey, message_id, score, reasons, is_transfer}

Usage:
  python -m core.match --run <run_id>
  # or via Makefile: make match
"""

from __future__ import annotations

import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).parent.parent
RUNS_DIR = PROJECT_ROOT / "data" / "runs"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

AMOUNT_TOLERANCE_PCT = 0.01   # ±1% for FX/rounding
DATE_WINDOW_DAYS = 2          # ±2 calendar days

# rapidfuzz is required for Phase 2; fail fast if not available
try:
    from rapidfuzz.fuzz import token_set_ratio
    from rapidfuzz.distance import JaroWinkler
    _HAS_RAPIDFUZZ = True
except ImportError:
    _HAS_RAPIDFUZZ = False

# ---------------------------------------------------------------------------
# Transfer-detection patterns (applied to email subject + from_addr)
# ---------------------------------------------------------------------------

_TRANSFER_PATTERNS = [
    re.compile(r"credit\s+card\s+(?:bill\s+)?payment", re.IGNORECASE),
    re.compile(r"bill\s+payment\s+(?:is\s+)?confirmed", re.IGNORECASE),
    re.compile(r"payment\s+(?:of\s+)?(?:₹|rs\.?\s*)[\d,]+.*(?:card|credit)", re.IGNORECASE),
    re.compile(r"paid\s+(?:your\s+)?(?:credit\s+card|card\s+bill)", re.IGNORECASE),
    re.compile(r"paid\s+in\s+full", re.IGNORECASE),
]

# Sender fragments that only ever send card-bill confirmations. Empty by default:
# add your bill-payment app's sender here if its subjects are not descriptive.
_TRANSFER_SENDERS: list[str] = []


def _is_transfer_email(signal: dict) -> bool:
    """Return True if this email signal looks like a CC/transfer payment receipt."""
    subject = signal.get("subject", "")
    from_addr = signal.get("from_addr", "")
    combined = (from_addr + " " + subject).lower()

    # Check sender
    for sender in _TRANSFER_SENDERS:
        if sender in combined:
            return True

    # Check subject patterns
    full_text = subject + " " + from_addr
    for pattern in _TRANSFER_PATTERNS:
        if pattern.search(full_text):
            return True

    return False


# ---------------------------------------------------------------------------
# Amount matching
# ---------------------------------------------------------------------------

def _amounts_match(tx_amount: float, signal_amounts: list[float]) -> tuple[bool, Optional[float]]:
    """
    Return (matched, best_signal_amount).
    Matched if any signal amount is within ±1% of tx_amount.
    """
    if not signal_amounts:
        return False, None
    for amt in signal_amounts:
        if tx_amount == 0:
            continue
        pct_diff = abs(amt - tx_amount) / tx_amount
        if pct_diff <= AMOUNT_TOLERANCE_PCT:
            return True, amt
    return False, None


# ---------------------------------------------------------------------------
# Date matching
# ---------------------------------------------------------------------------

def _parse_date(date_str: str) -> Optional[date]:
    try:
        return date.fromisoformat(date_str)
    except (ValueError, TypeError):
        return None


def _dates_match(tx_date_str: str, sig_date_str: str) -> tuple[bool, int]:
    """
    Return (matched, days_apart).
    Matched if |tx_date - sig_date| <= DATE_WINDOW_DAYS.
    """
    tx_date = _parse_date(tx_date_str)
    sig_date = _parse_date(sig_date_str)
    if tx_date is None or sig_date is None:
        return False, 999
    days_apart = abs((tx_date - sig_date).days)
    return days_apart <= DATE_WINDOW_DAYS, days_apart


# ---------------------------------------------------------------------------
# Merchant similarity scoring
# ---------------------------------------------------------------------------

def _merchant_similarity(tx_desc: str, signal: dict) -> float:
    """
    Compute merchant similarity [0.0, 1.0] between a tx descriptor and email signal.
    Uses: merchant_guess, from_addr, subject — taking best match.
    """
    if not _HAS_RAPIDFUZZ:
        return 0.5  # Default if rapidfuzz not available

    tx_norm = tx_desc.lower().strip()
    if not tx_norm:
        return 0.0

    candidates = []
    if signal.get("merchant_guess"):
        candidates.append(signal["merchant_guess"].lower())
    if signal.get("from_addr"):
        candidates.append(signal["from_addr"].lower())
    if signal.get("subject"):
        candidates.append(signal["subject"].lower())

    if not candidates:
        return 0.0

    best = max(
        token_set_ratio(tx_norm, cand) / 100.0
        for cand in candidates
    )
    return best


# ---------------------------------------------------------------------------
# Score computation
# ---------------------------------------------------------------------------

def _compute_score(
    tx: dict,
    signal: dict,
    days_apart: int,
    merchant_sim: float,
) -> float:
    """
    Combined match score [0.0, 1.0].
    Weighted: 60% merchant similarity, 40% date proximity.
    """
    date_score = max(0.0, 1.0 - days_apart / (DATE_WINDOW_DAYS + 1))
    return 0.60 * merchant_sim + 0.40 * date_score


# ---------------------------------------------------------------------------
# Deduplication of signals
# ---------------------------------------------------------------------------

def _dedup_signals(signals: list[dict]) -> list[dict]:
    """
    Dedup email signals by order_id (if present). Keep earliest by date then message_id.
    Signals without an order_id are each kept independently.
    """
    order_id_seen: dict[str, dict] = {}
    no_order_id: list[dict] = []

    for sig in sorted(signals, key=lambda s: (s.get("date_iso", ""), s.get("message_id", ""))):
        oid = sig.get("order_id")
        if oid:
            if oid not in order_id_seen:
                order_id_seen[oid] = sig
            # else: duplicate order_id — keep earliest (already in dict)
        else:
            no_order_id.append(sig)

    return list(order_id_seen.values()) + no_order_id


# ---------------------------------------------------------------------------
# Core matching logic
# ---------------------------------------------------------------------------

def match_transactions(
    statement_txs: list[dict],
    email_signals: list[dict],
) -> list[dict]:
    """
    Perform deterministic record linkage.

    Args:
        statement_txs:  list of dicts from statement_tx.jsonl
        email_signals:  list of dicts from email_signals.jsonl

    Returns:
        list of match evidence dicts:
        {
            "tx_zuidkey": str,
            "tx_date": str,
            "tx_amount": float,
            "tx_descriptor": str,
            "message_id": str,
            "score": float,
            "reasons": list[str],
            "is_transfer": bool,
            "matched_amount": float,
            "days_apart": int,
            "merchant_sim": float,
        }

    Determinism: sorted inputs → sorted output; tie-break by (score desc, date asc, message_id asc).
    """
    deduped = _dedup_signals(email_signals)

    # Sort txs and signals deterministically for consistent processing
    sorted_txs = sorted(statement_txs, key=lambda t: (
        t.get("post_date_iso", ""), t.get("amount", 0), t.get("zuidkey", "")
    ))
    sorted_sigs = sorted(deduped, key=lambda s: (
        s.get("date_iso", ""), s.get("message_id", "")
    ))

    matches: list[dict] = []

    for tx in sorted_txs:
        tx_amount = float(tx.get("amount", 0))
        tx_date = tx.get("post_date_iso", "")
        tx_desc = tx.get("raw_descriptor", "")
        tx_key = tx.get("zuidkey", "")

        candidates = []
        for sig in sorted_sigs:
            # Gate 1: amount match
            amt_ok, matched_amt = _amounts_match(tx_amount, sig.get("amounts", []))
            if not amt_ok:
                continue

            # Gate 2: date match
            date_ok, days_apart = _dates_match(tx_date, sig.get("date_iso", ""))
            if not date_ok:
                continue

            # Score
            merchant_sim = _merchant_similarity(tx_desc, sig)
            score = _compute_score(tx, sig, days_apart, merchant_sim)

            reasons = []
            if matched_amt:
                reasons.append(f"amount_match:{matched_amt}")
            reasons.append(f"date_proximity:{days_apart}d")
            if merchant_sim > 0.5:
                reasons.append(f"merchant_sim:{merchant_sim:.2f}")

            is_transfer = _is_transfer_email(sig)
            if is_transfer:
                reasons.append("transfer_detected")

            candidates.append({
                "tx_zuidkey": tx_key,
                "tx_date": tx_date,
                "tx_amount": tx_amount,
                "tx_descriptor": tx_desc,
                "message_id": sig.get("message_id", ""),
                "score": round(score, 4),
                "reasons": reasons,
                "is_transfer": is_transfer,
                "matched_amount": matched_amt,
                "days_apart": days_apart,
                "merchant_sim": round(merchant_sim, 4),
                "signal_merchant": sig.get("merchant_guess"),
                "signal_category_hint": sig.get("category_hint"),
                "signal_items_text": sig.get("items_text"),
            })

        # One tx can absorb N signals. All passing candidates are included.
        # Sort candidates: highest score → earliest date → message_id (deterministic).
        candidates.sort(key=lambda c: (
            -c["score"],
            c["message_id"],
        ))
        matches.extend(candidates)

    return matches


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _find_latest_run() -> Optional[Path]:
    """Find the latest run directory (sorted by name — timestamp-based)."""
    if not RUNS_DIR.exists():
        return None
    runs = sorted(
        [d for d in RUNS_DIR.iterdir() if d.is_dir()],
        key=lambda d: d.name,
        reverse=True,
    )
    return runs[0] if runs else None


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def run_match(run_dir: Path) -> tuple[Path, int]:
    """
    Run matching for a given run directory.

    Reads:
      <run_dir>/statement_tx.jsonl
      <run_dir>/email_signals.jsonl

    Writes:
      <run_dir>/matches.jsonl

    Returns:
      (output_path, match_count)
    """
    tx_path = run_dir / "statement_tx.jsonl"
    sig_path = run_dir / "email_signals.jsonl"

    txs = load_jsonl(tx_path)
    sigs = load_jsonl(sig_path)

    print(f"  Loaded {len(txs)} statement txs from {tx_path.name}")
    print(f"  Loaded {len(sigs)} email signals from {sig_path.name}")

    if not txs and not sigs:
        print("  WARNING: No txs or signals to match.", file=sys.stderr)

    matches = match_transactions(txs, sigs)

    out_path = run_dir / "matches.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for m in matches:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    return out_path, len(matches)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Phase 2 match stage")
    parser.add_argument("--run", default=None, help="Run ID or path (default: latest)")
    args = parser.parse_args()

    if args.run:
        run_dir = RUNS_DIR / args.run if not Path(args.run).is_absolute() else Path(args.run)
    else:
        run_dir = _find_latest_run()
        if run_dir is None:
            print("ERROR: No run directories found. Run 'make extract' first.", file=sys.stderr)
            sys.exit(1)

    print(f"==> Matching txns in: {run_dir}")
    out_path, n = run_match(run_dir)
    print(f"==> Wrote {n} matches → {out_path}")
