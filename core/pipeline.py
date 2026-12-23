"""
core/pipeline.py — shared orchestration for staging statement transactions that are
MISSING from Money Manager, ready for human sign-off.

Used by:
  - scripts/autopilot.py   (daily incremental run over new statements)
  - web/signoff_app.py     (one uploaded statement at a time)

Flow (all local, NEVER auto-commits; deterministic up to the optional model steps — docs/design.md, Locked decisions):
  statement txns → match↔MM read-only (skip rows already in MM) → email enrichment →
  categorize (combined model) / transfer routing → proposals.jsonl → core.stage
  (staged.jsonl + staged.mmbak working copy + staged_review.csv) → optionally the agent
  (core/agent.py), which adds suggestions to the rows that are still uncertain.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from core.categorize import Categorizer
from core.enrich import categorize_enriched, enrich_transactions, load_email_signals
from core.stage import run_stage
from core.statement_golden import (
    _date_delta,
    _whole_rupee_equal,
    load_mm_rows,
    match_statement_to_mm,
)
from core.transfer_link import classify_transfer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ACCOUNTS_PATH = PROJECT_ROOT / "config" / "accounts.yaml"

# Statement lines at/below this rupee amount are NOT surfaced as missing from the
# expense app. These are card verification micro-charges (₹1-₹2 authorisation pokes
# from cloud providers, app stores, lounges) that nobody records by hand, so they would
# otherwise show up as "missing" forever. Only affects what is SURFACED: matched small
# transactions and the golden/eval are untouched.
MIN_SURFACE_AMOUNT = 2.0


def default_categorizer() -> Categorizer:
    """The categorizer the pipeline uses when none is passed in.

    The LLM tier is off by default here: the daily run should be fast and must never wait
    on a model. Set PIPELINE_LLM=1 to enable it (the backend comes from LLM_BACKEND, and
    the demo uses the recorded `mock` backend)."""
    return Categorizer(enable_llm=os.environ.get("PIPELINE_LLM", "0") == "1")


def investigate_uncertain(run_dir: Path) -> Optional[dict]:
    """Let the agent (core/agent.py) look into the rows staging left uncertain. Off by default,
    because it takes seconds per row: set PIPELINE_AGENT=1, or press "Investigate" in the UI."""
    if os.environ.get("PIPELINE_AGENT", "0") != "1":
        return None
    from core.agent import run_agent
    return run_agent(run_dir)


def propose_for(tx: dict, cat: Categorizer) -> dict:
    """Categorize one (email-enriched) statement txn → a proposal dict for staging.

    Transfers are routed first (classify_transfer); everything else goes through the
    combined model with email-merchant enrichment (category only — the transfer short
    circuit is disabled so it can't double-fire).
    """
    desc = tx.get("raw_descriptor", "")
    acct = tx.get("account_uid")

    tcls = classify_transfer(desc, source_account_uid=acct)
    if tcls["is_transfer"]:
        return {
            **tx,
            "type": tcls["type"] or tx.get("type", "transfer_out"),
            "predicted_category": "Transfer",
            "predicted_category_uid": None,
            "prediction_tier": "transfer",
            "prediction_tier_abc": "A",
            "prediction_confidence": 0.95,
            "prediction_rationale": f"transfer:{tcls['rule_id']}",
            "dest_account_uid": tcls.get("dest_account_uid"),
            "email_context": tx.get("email_merchant"),
            "is_transfer": True,
        }

    res = categorize_enriched(
        {**tx, "is_transfer_descriptor": False, "is_transfer_email": False},
        cat, apply_transfer=False,
    )
    return {
        **tx,
        "predicted_category": res.get("category", "Uncategorized"),
        "predicted_category_uid": res.get("category_uid"),
        "prediction_tier": res.get("tier", ""),
        "prediction_tier_abc": res.get("tier_abc", "C"),
        "prediction_confidence": res.get("confidence", 0.0),
        "prediction_rationale": res.get("rationale", ""),
        "email_context": tx.get("email_merchant"),
        "is_transfer": False,
    }


def stage_missing_statements(
    statement_txs: list[dict],
    run_dir: Path,
    mm_year: Optional[str] = None,
    signals: Optional[list[dict]] = None,
    cat: Optional[Categorizer] = None,
    limit: Optional[int] = None,
    min_amount: float = MIN_SURFACE_AMOUNT,
) -> dict:
    """
    Find the statement txns NOT already in MM, categorize them, and stage for review.

    Args:
      statement_txs: parsed StatementTx dicts (need raw_descriptor, amount,
                     post_date_iso, account_uid).
      run_dir:       where proposals.jsonl + staged artifacts are written.
      mm_year:       restrict the MM read-only comparison to this year (faster); None = all.
      signals:       preloaded email signals (else loaded from data/raw/emails).
      cat:           preloaded Categorizer (else constructed, enable_llm=False).
      limit:         cap the number of proposals (dry run).
      min_amount:    skip MM-missing txns at/below this rupee amount (card auth/verification
                     micro-charges nobody records). See MIN_SURFACE_AMOUNT.

    Returns a report dict: {parsed, matched, ambiguous, missing, skipped_small, proposals,
    transfers, uncategorized, stage_summary}.
    """
    mm_rows = load_mm_rows(year=mm_year) if mm_year else load_mm_rows()
    _golden, stats, unmatched = match_statement_to_mm(
        statement_txs, mm_rows, return_unmatched=True
    )

    # Drop trivial micro-charges (≤ min_amount) — never in MM, so they'd surface forever
    # as "missing". Only the SURFACED set is affected; the golden/eval is built elsewhere.
    n_unmatched = len(unmatched)
    if min_amount > 0:
        unmatched = [t for t in unmatched if abs(float(t.get("amount", 0) or 0)) > min_amount]
    skipped_small = n_unmatched - len(unmatched)

    report = {
        "parsed": len(statement_txs),
        "matched_in_mm": stats["matched"],
        "ambiguous": stats["ambiguous_skipped"],
        "missing": stats["unmatched"],
        "skipped_small": skipped_small,
        "proposals": 0,
        "transfers": 0,
        "uncategorized": 0,
        "stage_summary": {"staged": 0, "duplicates": 0},
    }
    if not unmatched:
        return report

    if signals is None:
        signals = load_email_signals()
    if cat is None:
        cat = default_categorizer()

    enriched = enrich_transactions(unmatched, signals)
    proposals = [propose_for(tx, cat) for tx in enriched]
    if limit:
        proposals = proposals[:limit]

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "proposals.jsonl", "w", encoding="utf-8") as f:
        for p in proposals:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    summary = run_stage(run_dir)
    from core.agent import flag_contested
    report["contested"] = flag_contested(run_dir, signals)
    report["agent"] = investigate_uncertain(run_dir)

    report["proposals"] = len(proposals)
    report["transfers"] = sum(1 for p in proposals if p.get("is_transfer"))
    report["uncategorized"] = sum(1 for p in proposals if p.get("predicted_category") == "Uncategorized")
    report["stage_summary"] = summary
    return report


# ---------------------------------------------------------------------------
# Single-file upload flow (web sign-off UI)
# ---------------------------------------------------------------------------

def parse_single_statement(
    path: Path,
    accounts: Optional[list[dict]] = None,
    passwords: Optional[list[str]] = None,
) -> tuple[list[dict], Optional[dict]]:
    """
    Parse ONE statement file (PDF/CSV/Excel) → (statement-tx dicts, resolved account).

    PDF: decrypt (candidate passwords) → resolve_account from the statement text →
    PdfStatementParser. CSV/Excel: CsvStatementParser (account inferred from filename).
    Raises ValueError with a human message on an unidentifiable/encrypted/empty file.
    """
    from core.accounts import load_accounts, resolve_account
    from core.extract import _pdf_text_and_password, _sha1_of_file

    accounts = accounts if accounts is not None else load_accounts()
    suffix = path.suffix.lower()
    sha = _sha1_of_file(path)

    if suffix == ".pdf":
        from connectors.statements.pdf_parser import PdfStatementParser
        from core.secrets import candidate_passwords

        passwords = passwords if passwords is not None else candidate_passwords()
        try:
            text, password = _pdf_text_and_password(path, passwords)
        except Exception as exc:
            raise ValueError(f"Could not open/decrypt the PDF ({exc}). If it is password-"
                             f"protected, add the password to config/secrets.yaml.") from exc
        acct = resolve_account(text, accounts)  # may raise on ambiguity
        if acct is None:
            raise ValueError("Could not identify which account this statement belongs to "
                             "(no statement_match matched the statement text).")
        rows = PdfStatementParser().parse(path, account=str(acct["name"]),
                                          source_ref=sha, password=password)
        out = []
        for r in rows:
            r.account_uid = str(acct["uid"])
            d = r.as_dict()
            d["source_file"] = path.name
            out.append(d)
        return out, acct

    if suffix in (".csv", ".xlsx", ".xls"):
        from connectors.statements.csv_parser import CsvStatementParser
        rows = CsvStatementParser(ACCOUNTS_PATH).parse(path, account=path.stem, source_ref=sha)
        return [r.as_dict() for r in rows], None

    raise ValueError(f"Unsupported file type '{suffix}'. Upload a PDF, CSV or Excel statement.")


def _mm_match_for(tx: dict, mm_rows: list[dict], used: set[str],
                  date_window: int = 3) -> Optional[dict]:
    """Unique MM row matching this parsed txn (whole-rupee + ±date_window + same account),
    skipping already-used MM zuids. None if 0 or >1 candidates (deterministic)."""
    sacct = (tx.get("account_uid") or "").strip()
    cands = []
    for m in mm_rows:
        if m["zuid"] in used:
            continue
        if not _whole_rupee_equal(tx.get("amount", 0), m["amount"]):
            continue
        delta = _date_delta(tx.get("post_date_iso", ""), m["date_iso"])
        if delta is None or delta > date_window:
            continue
        if sacct and m["account_uid"] and sacct != m["account_uid"]:
            continue
        cands.append(m)
    return cands[0] if len(cands) == 1 else None


def stage_statement_file(
    file_path: Path,
    run_dir: Path,
    accounts: Optional[list[dict]] = None,
    signals: Optional[list[dict]] = None,
    cat: Optional[Categorizer] = None,
) -> dict:
    """
    Parse ONE uploaded statement → tag already-in-MM rows → email-enrich → categorize →
    stage EVERY row for human sign-off (already-recorded rows are revealed too, flagged
    `already_in_mm` with their MM zuid so commit dedups them).

    Returns a report: {file, account, parsed, already_in_mm, new, error?, stage_summary}.
    """
    from core.accounts import load_accounts

    accounts = accounts if accounts is not None else load_accounts()
    report: dict = {"file": Path(file_path).name, "account": None, "parsed": 0,
                    "already_in_mm": 0, "new": 0, "stage_summary": {"staged": 0}}
    try:
        txs, acct = parse_single_statement(Path(file_path), accounts)
    except Exception as exc:
        report["error"] = str(exc)
        return report

    report["parsed"] = len(txs)
    report["account"] = (acct or {}).get("name") if acct else (txs[0].get("account") if txs else None)
    if not txs:
        report["error"] = "No transactions found in this statement."
        return report

    # Tag rows already present in MM (deterministic order; unique match required).
    mm_rows = load_mm_rows()
    used: set[str] = set()
    for tx in sorted(txs, key=lambda t: (t.get("post_date_iso", ""), round(float(t.get("amount", 0) or 0)),
                                         t.get("raw_descriptor", ""))):
        m = _mm_match_for(tx, mm_rows, used)
        if m is not None:
            tx["already_in_mm"] = True
            tx["_mm_zuid"] = m["zuid"]
            used.add(m["zuid"])

    if signals is None:
        signals = load_email_signals()
    enriched = enrich_transactions(txs, signals)
    if cat is None:
        cat = default_categorizer()

    # Already-recorded rows commit under their MM zuid → commit dedups them.
    for tx in enriched:
        if tx.get("already_in_mm") and tx.get("_mm_zuid"):
            tx["zuid"] = tx["_mm_zuid"]

    proposals = [propose_for(tx, cat) for tx in enriched]
    for p, tx in zip(proposals, enriched):
        p["already_in_mm"] = bool(tx.get("already_in_mm"))

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "proposals.jsonl", "w", encoding="utf-8") as f:
        for p in proposals:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    # dedup_against_mm=False → keep already-recorded rows visible in the review.
    summary = run_stage(run_dir, dedup_against_mm=False)
    report["already_in_mm"] = sum(1 for p in proposals if p.get("already_in_mm"))
    report["new"] = len(proposals) - report["already_in_mm"]
    report["stage_summary"] = summary
    from core.agent import flag_contested
    report["contested"] = flag_contested(run_dir, signals)
    report["agent"] = investigate_uncertain(run_dir)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    """Stage one statement file for sign-off, exactly as the upload UI does.

        python -m core.pipeline data/raw/statements_in/<file>.pdf [--run <run_id>]
    """
    import argparse
    ap = argparse.ArgumentParser(description="Stage one statement for human sign-off")
    ap.add_argument("file", type=Path)
    ap.add_argument("--run", default=None, help="run id (default: signoff_<file stem>)")
    args = ap.parse_args()
    run_dir = PROJECT_ROOT / "data" / "runs" / (args.run or f"signoff_{args.file.stem}")
    report = stage_statement_file(args.file, run_dir)
    print(json.dumps(report, indent=2))
    if report.get("error"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
