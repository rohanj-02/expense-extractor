"""
core/extract.py — Extract structured signals from cached emails and statement files.

Two extraction functions:

  extract_email_signals(run_dir)
    Reads every .json file in data/raw/emails/, applies deterministic regex/heuristic
    extraction, and writes data/runs/<run_id>/email_signals.jsonl (sorted, stable).

  extract_statements(run_dir, accounts_config)
    For each account in accounts.yaml that has csv_column_map set and a matching
    statement in data/raw/statements_in/, runs the appropriate parser and writes
    data/runs/<run_id>/statement_tx.jsonl (sorted, stable).

Output types:
  EmailSignal — {message_id, date_iso, from_addr, subject, merchant_guess,
                  amounts, order_id, items_text, category_hint}
  StatementTx  — see connectors/statements/base.StatementTx.as_dict()

Usage:
  python -m core.extract            # uses latest auto-generated run_id
  python -m core.extract --run myrun
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import yaml

PROJECT_ROOT = Path(__file__).parent.parent
EMAIL_CACHE_DIR = PROJECT_ROOT / "data" / "raw" / "emails"
STATEMENTS_IN_DIR = PROJECT_ROOT / "data" / "raw" / "statements_in"
ACCOUNTS_CONFIG = PROJECT_ROOT / "config" / "accounts.yaml"
RUNS_DIR = PROJECT_ROOT / "data" / "runs"


# ---------------------------------------------------------------------------
# EmailSignal extraction helpers
# ---------------------------------------------------------------------------

# Matches Indian amounts: ₹1,234.56 / Rs. 500 / INR 999 / $12.99 / €8.50
_AMOUNT_PATTERNS = [
    re.compile(r"(?:₹|Rs\.?\s*|INR\s*|USD\s*|\$|€)\s*([\d,]+(?:\.\d{1,2})?)", re.IGNORECASE),
    re.compile(r"([\d,]+(?:\.\d{2}))\s*(?:₹|Rs\.?|INR)", re.IGNORECASE),
    # Fallback: bare number that looks like an amount in a financial context
    re.compile(r"\b([\d]{1,6}(?:,\d{3})*(?:\.\d{2}))\b"),
]

_ORDER_ID_PATTERN = re.compile(
    r"(?:order\s*(?:id|no\.?|number)?\s*[:#\s]\s*)([A-Z0-9][A-Z0-9\-]{5,29})",
    re.IGNORECASE,
)

_ITEM_BLOCK_PATTERN = re.compile(
    r"(?:you\s+(?:ordered|purchased|bought)|order\s+summary|items?\s+ordered|your\s+order)(.{0,800}?)(?:total|subtotal|payment|amount|delivery)",
    re.IGNORECASE | re.DOTALL,
)

# Known-sender → category hint mapping (add more as you configure accounts). Bank alert
# senders are recognised by content instead (core.enrich._is_bank_alert).
_SENDER_HINTS: dict[str, str] = {
    "amazon": "Shopping",
    "flipkart": "Shopping",
    "swiggy": "Food",
    "zomato": "Food",
    "blinkit": "Groceries",
    "zepto": "Groceries",
    "bigbasket": "Groceries",
    "uber": "Transport",
    "ola": "Transport",
    "rapido": "Transport",
    "paytm": "Finance",
    "phonepe": "Finance",
    "gpay": "Finance",
    "netflix": "Entertainment",
    "spotify": "Entertainment",
    "hotstar": "Entertainment",
    "jiocinema": "Entertainment",
    "airtel": "Phone",
    "jio": "Phone",
    "vi ": "Phone",
}

# Sender → merchant name
_SENDER_MERCHANTS: dict[str, str] = {
    "amazon": "Amazon",
    "flipkart": "Flipkart",
    "swiggy": "Swiggy",
    "zomato": "Zomato",
    "blinkit": "Blinkit",
    "zepto": "Zepto",
    "bigbasket": "BigBasket",
    "uber": "Uber",
    "ola": "Ola",
    "rapido": "Rapido",
    "netflix": "Netflix",
    "spotify": "Spotify",
    "airtel": "Airtel",
    "jio": "Jio",
}


def _guess_merchant(from_addr: str, subject: str) -> Optional[str]:
    """Heuristically guess the merchant from sender and subject."""
    # Use word boundaries to avoid substring false matches (e.g. "ola" in "cola")
    combined = (from_addr + " " + subject).lower()
    for keyword, merchant in _SENDER_MERCHANTS.items():
        # Use word boundary match to avoid false positives like "ola" in "cola"
        pattern = r"\b" + re.escape(keyword) + r"\b"
        if re.search(pattern, combined):
            return merchant
    # Fallback: extract domain from from_addr
    m = re.search(r"@([a-z0-9\-]+)\.", from_addr.lower())
    if m:
        domain = m.group(1)
        # Capitalize and return if it looks like a merchant name
        if len(domain) > 2 and domain not in {"gmail", "yahoo", "outlook", "hotmail", "noreply"}:
            return domain.capitalize()
    return None


def _extract_amounts(text: str) -> list[float]:
    """Extract all distinct monetary amounts from text, deduped and sorted."""
    found: set[float] = set()
    for pattern in _AMOUNT_PATTERNS:
        for m in pattern.finditer(text):
            raw = m.group(1).replace(",", "")
            try:
                val = float(raw)
                if 0.01 <= val <= 9_999_999:
                    found.add(round(val, 2))
            except ValueError:
                pass
    return sorted(found)


def _extract_order_id(text: str) -> Optional[str]:
    m = _ORDER_ID_PATTERN.search(text)
    return m.group(1).strip() if m else None


def _extract_items_text(text: str) -> Optional[str]:
    m = _ITEM_BLOCK_PATTERN.search(text)
    if m:
        raw = m.group(1).strip()
        # Collapse whitespace
        return re.sub(r"\s+", " ", raw)[:500]
    return None


def _category_hint(from_addr: str, subject: str) -> Optional[str]:
    combined = (from_addr + " " + subject).lower()
    for keyword, hint in _SENDER_HINTS.items():
        # Use word boundary to avoid substring false matches
        pattern = r"\b" + re.escape(keyword.strip()) + r"\b"
        if re.search(pattern, combined):
            return hint
    return None


def extract_email_signal(msg: dict) -> dict:
    """
    Extract an EmailSignal dict from a normalized message dict.

    The extraction is deterministic and pure: same input → same output.
    """
    body = msg.get("body_text", "") or msg.get("body_html", "") or ""
    from_addr = msg.get("from_addr", "")
    subject = msg.get("subject", "")

    # Combine subject + body for extraction (subject often has the amount)
    full_text = subject + "\n" + body

    return {
        "message_id": msg.get("message_id", ""),
        "date_iso": msg.get("date_iso", ""),
        "from_addr": from_addr,
        "subject": subject,
        "merchant_guess": _guess_merchant(from_addr, subject),
        "amounts": _extract_amounts(full_text),
        "order_id": _extract_order_id(full_text),
        "items_text": _extract_items_text(full_text),
        "category_hint": _category_hint(from_addr, subject),
    }


# ---------------------------------------------------------------------------
# Statement extraction
# ---------------------------------------------------------------------------

def _load_accounts(accounts_config: Path = ACCOUNTS_CONFIG) -> list[dict]:
    with open(accounts_config, encoding="utf-8") as f:
        return yaml.safe_load(f).get("accounts", [])


def _sha1_of_file(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _pdf_text_and_password(path: Path, passwords: list[str]) -> tuple[str, str]:
    """
    Return (full-text, working_password) for a PDF, trying each candidate password
    until one opens it. Raises the last error if none work (e.g. encrypted and we have
    no/wrong password). Bank email-attached statements are encrypted, so we must
    decrypt before we can even read which account the statement belongs to. We scan
    ALL pages because some issuers print the identifying product name / account number
    only on a later page.
    """
    import pdfplumber  # type: ignore
    last_err: Optional[Exception] = None
    for pw in passwords:
        try:
            with pdfplumber.open(str(path), password=pw or "") as pdf:
                text = "\n".join((pg.extract_text() or "") for pg in pdf.pages)
            return text, pw
        except Exception as exc:  # wrong password / corrupt — try the next candidate
            last_err = exc
    raise last_err or RuntimeError(f"cannot open {path}")


def _csv_account_for(fpath: Path, csv_accounts: dict) -> Optional[str]:
    """Map a CSV file to an account uid by filename prefix, or the sole CSV account."""
    for uid in csv_accounts:
        if fpath.stem.startswith(uid):
            return uid
    if len(csv_accounts) == 1:
        return next(iter(csv_accounts))
    return None


def _parse_pdf_with_account(pdf_parser, fpath: Path, source_ref: str, accounts: list[dict]) -> list:
    """
    Parse a PDF statement, attributing it to the right ZASSET account.

    The account is resolved from the statement's own text (core.accounts), NOT the
    filename — so the user can name files however they like. Encrypted statements
    (bank email attachments) are decrypted by trying each configured password
    (core.secrets); an undecryptable statement is skipped with a warning rather than
    crashing the run. On a confident match the rows carry account=<friendly name> and
    account_uid=<ZASSETUID>; with no account match we still parse (account=<filename
    stem>, account_uid=None) so nothing is silently dropped.
    """
    from core import accounts as acct_mod
    from core.secrets import candidate_passwords

    try:
        text, password = _pdf_text_and_password(fpath, candidate_passwords())
    except Exception as exc:
        print(f"  [extract] WARNING: cannot open {fpath.name} "
              f"(encrypted? add its password to config/secrets.yaml): {exc}", file=sys.stderr)
        return []

    acct = None
    try:
        acct = acct_mod.resolve_account(text, accounts)
    except Exception as exc:  # ambiguous match
        print(f"  [extract] WARNING: account resolution failed for {fpath.name}: {exc}",
              file=sys.stderr)

    if acct is not None:
        rows = pdf_parser.parse(fpath, account=str(acct["name"]),
                                source_ref=source_ref, password=password)
        for r in rows:
            r.account_uid = str(acct["uid"])
        return rows

    print(f"  [extract] WARNING: no account match for {fpath.name}; parsing without account_uid",
          file=sys.stderr)
    try:
        return pdf_parser.parse(fpath, account=fpath.stem, source_ref=source_ref, password=password)
    except Exception as exc:  # unknown layout / 0 rows — don't crash the whole run
        print(f"  [extract] WARNING: could not parse {fpath.name}: {exc}", file=sys.stderr)
        return []


# ---------------------------------------------------------------------------
# Run directory helpers
# ---------------------------------------------------------------------------

def _make_run_dir(run_id: Optional[str] = None) -> Path:
    if run_id is None:
        run_id = "run_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


# ---------------------------------------------------------------------------
# Public extract functions
# ---------------------------------------------------------------------------

def extract_email_signals(run_dir: Optional[Path] = None) -> tuple[Path, int]:
    """
    Extract EmailSignal from every cached email in data/raw/emails/.

    Returns:
        (output_path, count) where count = number of signals written.
    """
    if run_dir is None:
        run_dir = _make_run_dir()

    out_path = run_dir / "email_signals.jsonl"
    signals: list[dict] = []

    if EMAIL_CACHE_DIR.exists():
        for json_path in sorted(EMAIL_CACHE_DIR.glob("*.json")):
            with open(json_path, encoding="utf-8") as f:
                msg = json.load(f)
            signal = extract_email_signal(msg)
            signals.append(signal)

    # Sort for determinism: by date_iso then message_id
    signals.sort(key=lambda s: (s.get("date_iso", ""), s.get("message_id", "")))

    with open(out_path, "w", encoding="utf-8") as f:
        for sig in signals:
            f.write(json.dumps(sig, ensure_ascii=False) + "\n")

    return out_path, len(signals)


def extract_statements(
    run_dir: Optional[Path] = None,
    statements_in_dir: Optional[Path] = None,
    accounts_config: Path = ACCOUNTS_CONFIG,
) -> tuple[Path, int]:
    """
    Parse statement files from data/raw/statements_in/ using per-account config.

    Matches files to accounts by:
      1. Exact filename prefix match (<account_uid>_<anything>.<ext>)
      2. OR single account with csv_column_map (if only one such account exists)

    Writes data/runs/<run_id>/statement_tx.jsonl, sorted by (account, post_date_iso, amount).

    Returns:
        (output_path, count) where count = number of statement rows written.
    """
    if run_dir is None:
        run_dir = _make_run_dir()
    if statements_in_dir is None:
        statements_in_dir = STATEMENTS_IN_DIR

    from connectors.statements.csv_parser import CsvStatementParser
    from connectors.statements.pdf_parser import PdfStatementParser

    csv_parser = CsvStatementParser(accounts_config)
    pdf_parser = PdfStatementParser()
    accounts = _load_accounts(accounts_config)

    # Build uid → account dict for accounts that have csv_column_map
    csv_accounts = {a["uid"]: a for a in accounts if a.get("csv_column_map")}

    all_rows: list[dict] = []

    if statements_in_dir.exists():
        for fpath in sorted(statements_in_dir.iterdir()):
            if not fpath.is_file():
                continue
            suffix = fpath.suffix.lower()
            if suffix not in {".csv", ".pdf"}:
                continue

            source_ref = _sha1_of_file(fpath)
            try:
                if suffix == ".pdf" and pdf_parser.can_parse(fpath):
                    # PDFs: account resolved from statement text (not filename).
                    rows = _parse_pdf_with_account(pdf_parser, fpath, source_ref, accounts)
                elif suffix == ".csv" and csv_parser.can_parse(fpath):
                    account_uid = _csv_account_for(fpath, csv_accounts)
                    if account_uid is None:
                        print(f"  [extract] WARNING: cannot determine account for {fpath.name} — skipping",
                              file=sys.stderr)
                        continue
                    rows = csv_parser.parse(fpath, account=account_uid, source_ref=source_ref)
                else:
                    continue
                all_rows.extend(r.as_dict() for r in rows)
            except Exception as exc:
                print(f"  [extract] ERROR parsing {fpath.name}: {exc}", file=sys.stderr)

    # Sort for determinism
    all_rows.sort(key=lambda r: (r.get("account", ""), r.get("post_date_iso", ""),
                                 r.get("amount", 0), r.get("raw_descriptor", "")))

    # Disambiguate genuinely-identical rows (same account+date+amount+descriptor —
    # e.g. two identical card charges on one day). Without this they'd share a
    # synthetic ZUID and collapse to one row, silently losing a real transaction.
    # The seq-suffixed form is sanctioned by docs/design.md, Determinism.
    seen_keys: dict[str, int] = {}
    for r in all_rows:
        k = r.get("zuidkey", "")
        seen_keys[k] = seen_keys.get(k, 0) + 1
        if seen_keys[k] > 1:
            r["zuidkey"] = f'{k}_{r.get("post_date_iso", "")}_{seen_keys[k] - 1}'

    out_path = run_dir / "statement_tx.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return out_path, len(all_rows)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Phase 1 extract stage")
    parser.add_argument("--run", default=None, help="Run ID (default: run_<timestamp>)")
    args = parser.parse_args()

    run_dir = _make_run_dir(args.run)
    print(f"==> Run dir: {run_dir}")

    print("==> Extracting email signals ...")
    sig_path, n_signals = extract_email_signals(run_dir)
    print(f"    email_signals.jsonl: {n_signals} signals")

    print("==> Extracting statement transactions ...")
    tx_path, n_tx = extract_statements(run_dir)
    print(f"    statement_tx.jsonl : {n_tx} transactions")

    print(f"\nOutputs:")
    print(f"  {sig_path}")
    print(f"  {tx_path}")
