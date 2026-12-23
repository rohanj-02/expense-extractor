"""
core/enrich.py — Email enrichment for statement transactions.

Provides two public functions:

  load_email_signals(emails_dir) → list[dict]
    Load and extract EmailSignal dicts from every *.json in the cache dir.
    Extraction is deterministic (pure regex/heuristic, no model calls).

  enrich_transactions(txs, signals) → list[dict]
    For each statement tx, find the best-matching email signal
    (amount ±1% + date ±2 days, tie-break: closest amount then date then
    message_id alpha) and attach enrichment fields.
    Returns a NEW list — inputs are never mutated.

  categorize_from_email(signal) → Optional[str]
    Given an email signal, return a generalizable category string
    (or None if no confident match).  Uses ONLY signal fields — never
    reads MM or holdout data.

Transfer detection:
  is_transfer_descriptor(raw_descriptor) → bool
    Apply config/transfer_rules.yaml patterns to a raw descriptor.

  is_transfer_email(signal) → bool
    Apply transfer patterns to the email signal (subject/sender).

All operations are deterministic: same inputs → same outputs.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Optional

import yaml

PROJECT_ROOT = Path(__file__).parent.parent
EMAIL_CACHE_DIR = PROJECT_ROOT / "data" / "raw" / "emails"
TRANSFER_RULES_PATH = PROJECT_ROOT / "config" / "transfer_rules.yaml"

# ---------------------------------------------------------------------------
# HTML → plain text (minimal, no external deps)
# ---------------------------------------------------------------------------

def _html_to_text(html: str) -> str:
    """Strip HTML tags and collapse whitespace to plain text."""
    # Remove style/script blocks first
    html = re.sub(r"<style[^>]*>.*?</style>", " ", html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r"<script[^>]*>.*?</script>", " ", html, flags=re.DOTALL | re.IGNORECASE)
    # Replace block-level tags with newlines
    html = re.sub(r"<(?:br|p|div|li|tr|td|th)[^>]*>", " ", html, flags=re.IGNORECASE)
    # Strip remaining tags
    text = re.sub(r"<[^>]+>", " ", html)
    # Decode common HTML entities
    text = text.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    text = re.sub(r"&#\d+;", " ", text)  # numeric entities
    # Collapse whitespace
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# Amount extraction
# ---------------------------------------------------------------------------

# Pattern for Indian amounts: ₹1,234.56 / Rs.500 / Rs 500.00 / 1,234.00 INR
_AMOUNT_PATTERNS = [
    re.compile(r"(?:₹|Rs\.?\s*)([\d,]+(?:\.\d{1,2})?)", re.IGNORECASE),
    re.compile(r"([\d,]+(?:\.\d{2}))\s*(?:INR|₹|Rs\.?)", re.IGNORECASE),
]


def _extract_amounts(text: str) -> list[float]:
    """Extract distinct monetary amounts from text, sorted ascending."""
    found: set[float] = set()
    for pat in _AMOUNT_PATTERNS:
        for m in pat.finditer(text):
            raw = m.group(1).replace(",", "")
            try:
                val = float(raw)
                if 0.5 <= val <= 9_999_999:
                    found.add(round(val, 2))
            except ValueError:
                pass
    return sorted(found)


# ---------------------------------------------------------------------------
# Bank alert emails: merchant / payee extraction (bank-agnostic)
# ---------------------------------------------------------------------------
# Card and UPI alerts from Indian banks share a few phrasings, for example
#   "Rs.1,449.00 spent on your credit card ending 0000 at SHOPSPHERE on 04-06-2026"
#   "You paid ₹486.00 ... Paid to QUICKBITE ..."
# Matching the phrasing rather than one bank's template keeps this bank-agnostic.

_ALERT_SPENT_RE = re.compile(
    r"(?:Rs\.?|INR|₹)\s*([\d,]+(?:\.\d{1,2})?)\s+(?:was\s+|has\s+been\s+)?(?:spent|debited)\b"
    r".{0,80}?\bat\s+([A-Z0-9][A-Za-z0-9 .&*'\-]{1,60}?)\s+on\s+\d",
    re.IGNORECASE | re.DOTALL,
)
_UPI_PAID_RE = re.compile(
    r"\bpaid\s+(?:Rs\.?|INR|₹)\s*([\d,]+(?:\.\d{1,2})?).{0,40}?\bto\s+(.+?)"
    r"(?=\s+(?:on|date|from|via|ref|transaction)\b|[.\n]|$)",
    re.IGNORECASE | re.DOTALL,
)
_ALERT_SUBJECT_RE = re.compile(
    r"\b(?:transaction|txn|card|upi|debit)\s+alert\b|\balert\b.{0,30}\btransaction\b",
    re.IGNORECASE,
)


def _parse_bank_alert(text: str) -> dict:
    """
    Extract merchant/payee + amount from a bank transaction-alert body.
    Returns {"merchant_raw": str | None, "amount": float | None}.
    """
    for rx in (_ALERT_SPENT_RE, _UPI_PAID_RE):
        m = rx.search(text or "")
        if m:
            try:
                amount = float(m.group(1).replace(",", ""))
            except ValueError:
                amount = None
            return {"merchant_raw": m.group(2).strip(), "amount": amount}
    return {"merchant_raw": None, "amount": None}


def _is_bank_alert(from_addr: str, subject: str, body: str = "") -> bool:
    """A bank's transaction alert (as opposed to a merchant's receipt)."""
    return bool(re.search(r"\balerts?\b", (from_addr or "").lower())
                or _ALERT_SUBJECT_RE.search(subject or "")
                or _ALERT_SPENT_RE.search(body or ""))


# ---------------------------------------------------------------------------
# Transfer emails
# ---------------------------------------------------------------------------
# Paying a credit-card bill moves money between two of your own accounts: it is a
# transfer, not an expense (the purchases were already counted on the card). A
# bill-payment confirmation needs BOTH bill-payment wording and card context, so an
# electricity-bill receipt ("bill payment successful") is never mistaken for one.

_CARD_BILL_RE = re.compile(
    r"\b(?:card\s+bill|bill\s+payment|payment\s+(?:received|towards)|paid\s+in\s+full|repayment)\b",
    re.IGNORECASE,
)
_CARD_CONTEXT_RE = re.compile(
    r"\bcredit\s*card\b|\bcard\s+(?:ending|no\.?|number|bill)\b", re.IGNORECASE,
)


def _is_card_bill_payment(subject: str, body: str = "") -> bool:
    text = f"{subject or ''}\n{body or ''}"
    return bool(_CARD_BILL_RE.search(text) and _CARD_CONTEXT_RE.search(text))


def categorize_from_email(signal: dict) -> Optional[str]:
    """
    Given an email signal dict, return a category string or None.

    Uses ONLY the signal's subject/sender/merchant fields.
    Does NOT read MM or holdout. Returns None when confidence is low.
    """
    subject = (signal.get("subject", "") or "").lower()
    body_text = (signal.get("_body_text", "") or "").lower()  # optional enriched field

    # Only TRANSFER detection is returned here (generalizable). We deliberately do
    # NOT return a merchant->category from a hardcoded dict: that would be answer
    # leakage (docs/design.md, eval integrity). The category is decided later by the
    # train-derived categorizer applied to the email-revealed merchant text
    # (categorize_enriched).
    if _is_card_bill_payment(subject, body_text):
        return "transfer_out"
    return None


# ---------------------------------------------------------------------------
# Transfer detection from descriptor
# ---------------------------------------------------------------------------

class TransferRulesEngine:
    """
    Apply config/transfer_rules.yaml patterns to a raw descriptor string.
    Deterministic: same input → same output. Versioned for cache invalidation.
    """

    def __init__(self, rules_path: Path = TRANSFER_RULES_PATH):
        self._rules: list[dict] = []
        self._version: int = 1
        self._load(rules_path)

    def _load(self, path: Path) -> None:
        if not path.exists():
            return
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        self._version = data.get("version", 1)
        for rule in data.get("rules", []):
            pattern = rule.get("regex", "")
            if pattern:
                self._rules.append({
                    "id": rule.get("id", ""),
                    "pattern": re.compile(pattern, re.IGNORECASE),
                    "type": rule.get("type", "transfer_out"),
                    "dest_account_uid": rule.get("dest_account_uid"),
                    "notes": rule.get("notes", ""),
                })

    @property
    def version(self) -> int:
        return self._version

    def is_transfer(self, raw_descriptor: str) -> tuple[bool, str]:
        """
        Return (is_transfer, matched_rule_id).
        Applies rules to the raw_descriptor (lowercased).
        """
        norm = raw_descriptor.lower().strip()
        for rule in self._rules:
            if rule["pattern"].search(norm):
                return True, rule["id"]
        return False, ""

    def match(self, raw_descriptor: str) -> Optional[dict]:
        """
        Return the first matching rule dict (with id/type/dest_account_uid) or None.
        First match wins (deterministic). The returned dict is a shallow copy of the
        loaded rule minus the compiled pattern.
        """
        norm = raw_descriptor.lower().strip()
        for rule in self._rules:
            if rule["pattern"].search(norm):
                return {
                    "id": rule["id"],
                    "type": rule["type"],
                    "dest_account_uid": rule.get("dest_account_uid"),
                    "notes": rule.get("notes", ""),
                }
        return None


# Singleton for repeated use
_transfer_engine: Optional[TransferRulesEngine] = None


def get_transfer_engine() -> TransferRulesEngine:
    global _transfer_engine
    if _transfer_engine is None:
        _transfer_engine = TransferRulesEngine()
    return _transfer_engine


def is_transfer_descriptor(raw_descriptor: str) -> bool:
    """Return True if the raw descriptor matches any transfer rule."""
    engine = get_transfer_engine()
    result, _ = engine.is_transfer(raw_descriptor)
    return result


# ---------------------------------------------------------------------------
# Email signal loading with enriched parsing
# ---------------------------------------------------------------------------

def _enrich_signal_body(signal: dict, body_text: str) -> dict:
    """
    Add parsed fields (_alert_parsed, _body_text) to a signal.
    Pure: returns a new dict, never mutates input.
    """
    enriched = {**signal}
    enriched["_body_text"] = body_text[:2000]  # cap length
    if _is_bank_alert(signal.get("from_addr", ""), signal.get("subject", ""), body_text):
        enriched["_is_bank_alert"] = True
        enriched["_alert_parsed"] = _parse_bank_alert(body_text)
        # Elevate the merchant/payee named in the alert to merchant_guess.
        m_raw = enriched["_alert_parsed"].get("merchant_raw")
        if m_raw and not enriched.get("merchant_guess"):
            enriched["merchant_guess"] = m_raw
    return enriched


def load_email_signals(emails_dir: Path = EMAIL_CACHE_DIR) -> list[dict]:
    """
    Load all cached emails from emails_dir and extract/enrich signals.

    Returns a list of enriched EmailSignal dicts, sorted by (date_iso, message_id)
    for determinism.
    """
    from core.extract import extract_email_signal

    signals: list[dict] = []

    if not emails_dir.exists():
        return signals

    for json_path in sorted(emails_dir.glob("*.json")):
        try:
            with open(json_path, encoding="utf-8") as f:
                msg = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue

        # Basic signal extraction (from existing extract module)
        sig = extract_email_signal(msg)

        # Extract body text (from HTML if needed)
        body_text = msg.get("body_text", "") or ""
        if not body_text:
            html = msg.get("body_html", "") or ""
            if html:
                body_text = _html_to_text(html)

        # Enrich with parsed body fields
        sig = _enrich_signal_body(sig, body_text)
        sig["_full_text"] = body_text[:20000]     # for the agent: order lines often sit below the first 2,000 characters

        # Extract amounts from body text (may be richer than subject-only extraction)
        body_amounts = _extract_amounts(body_text)
        # Merge with amounts already extracted from subject — deduplicate
        existing = set(sig.get("amounts", []))
        for a in body_amounts:
            existing.add(a)
        sig["amounts"] = sorted(existing)

        # Category hint from email content
        cat = categorize_from_email(sig)
        if cat:
            sig["email_category"] = cat
        else:
            sig["email_category"] = None

        signals.append(sig)

    # Deterministic sort
    signals.sort(key=lambda s: (s.get("date_iso", ""), s.get("message_id", "")))
    return signals


# ---------------------------------------------------------------------------
# Transaction ↔ Email matching
# ---------------------------------------------------------------------------

AMOUNT_TOL_PCT = 0.01   # ±1%
DATE_WINDOW = 2          # ±2 calendar days


def _dates_close(d1: str, d2: str) -> tuple[bool, int]:
    """Return (within_window, days_apart)."""
    from datetime import date as _date
    try:
        da = _date.fromisoformat(d1)
        db = _date.fromisoformat(d2)
        delta = abs((da - db).days)
        return delta <= DATE_WINDOW, delta
    except (ValueError, TypeError):
        return False, 999


def _amounts_close(tx_amt: float, sig_amounts: list[float]) -> tuple[bool, float]:
    """Return (match, closest_sig_amount)."""
    if not sig_amounts or tx_amt == 0:
        return False, 0.0
    best_diff = float("inf")
    best_amt = 0.0
    for a in sig_amounts:
        diff = abs(a - tx_amt) / tx_amt
        if diff < best_diff:
            best_diff = diff
            best_amt = a
    return best_diff <= AMOUNT_TOL_PCT, best_amt


def enrich_transactions(
    txs: list[dict],
    signals: list[dict],
) -> list[dict]:
    """
    Match each statement tx to the best email signal and add enrichment fields.

    Match criteria (primary): amount ±1% AND date ±2 days.
    Tie-break (deterministic): closest_amount_diff ASC, days_apart ASC, message_id ASC.
    One-to-one: each email is assigned to at most one tx (best match wins).

    Fields added to each tx dict:
      email_match: bool
      email_message_id: str | None
      email_merchant: str | None
      email_category: str | None   (from email enrichment, NOT from MM)
      email_subject: str | None
      email_days_apart: int | None
      is_transfer_email: bool
      is_transfer_descriptor: bool

    Returns a NEW list; input dicts are not mutated.
    """
    # Sort txs deterministically
    sorted_txs = sorted(
        txs,
        key=lambda t: (t.get("post_date_iso", ""), t.get("amount", 0), t.get("zuidkey", "")),
    )

    # Build candidate pairs: (tx_idx, signal_idx, score_tuple)
    # score_tuple = (amount_diff_pct, days_apart, message_id) — lower is better
    candidates: list[tuple[int, int, tuple]] = []

    for ti, tx in enumerate(sorted_txs):
        tx_amt = float(tx.get("amount", 0))
        tx_date = tx.get("post_date_iso", "")

        for si, sig in enumerate(signals):
            ok_amt, closest_amt = _amounts_close(tx_amt, sig.get("amounts", []))
            if not ok_amt:
                continue
            ok_date, days_apart = _dates_close(tx_date, sig.get("date_iso", ""))
            if not ok_date:
                continue

            amt_diff_pct = abs(closest_amt - tx_amt) / tx_amt if tx_amt else 0.0
            candidates.append((ti, si, (amt_diff_pct, days_apart, sig.get("message_id", ""))))

    # Assign best match per (tx, signal) — greedy by score, one-to-one
    # Sort all candidates by score ascending (best first)
    candidates.sort(key=lambda c: c[2])

    assigned_tx: set[int] = set()
    assigned_sig: set[int] = set()
    tx_to_sig: dict[int, int] = {}

    for ti, si, score in candidates:
        if ti in assigned_tx or si in assigned_sig:
            continue
        tx_to_sig[ti] = si
        assigned_tx.add(ti)
        assigned_sig.add(si)

    # Build enriched tx list
    enriched: list[dict] = []
    for ti, tx in enumerate(sorted_txs):
        new_tx = {**tx}

        # Transfer detection from descriptor
        new_tx["is_transfer_descriptor"] = is_transfer_descriptor(tx.get("raw_descriptor", ""))

        if ti in tx_to_sig:
            si = tx_to_sig[ti]
            sig = signals[si]
            _, days_apart = _dates_close(tx.get("post_date_iso", ""), sig.get("date_iso", ""))

            new_tx["email_match"] = True
            new_tx["email_message_id"] = sig.get("message_id")
            new_tx["email_merchant"] = sig.get("merchant_guess")
            new_tx["email_category"] = sig.get("email_category")
            new_tx["email_subject"] = sig.get("subject")
            new_tx["email_from"] = sig.get("from_addr")
            new_tx["email_days_apart"] = days_apart
            # A short human-readable snippet of the email body, for the sign-off UI.
            new_tx["email_snippet"] = (sig.get("_body_text") or "").strip()[:280]
            new_tx["email_date"] = sig.get("date_iso")

            # Transfer detection from email (card-bill payment confirmations).
            new_tx["is_transfer_email"] = sig.get("email_category") == "transfer_out"
            new_tx["email_is_bank_alert"] = bool(sig.get("_is_bank_alert"))
        else:
            new_tx["email_match"] = False
            new_tx["email_message_id"] = None
            new_tx["email_merchant"] = None
            new_tx["email_category"] = None
            new_tx["email_subject"] = None
            new_tx["email_from"] = None
            new_tx["email_days_apart"] = None
            new_tx["email_snippet"] = None
            new_tx["email_date"] = None
            new_tx["is_transfer_email"] = False

        enriched.append(new_tx)

    return enriched


# ---------------------------------------------------------------------------
# Enrichment-aware categorization
# ---------------------------------------------------------------------------

def categorize_enriched(tx: dict, categorizer, apply_transfer: bool = True) -> dict:
    """
    Honest enrichment. The email may reveal a clearer MERCHANT than the cryptic
    bank descriptor (e.g. a marketplace receipt that names the actual store); the
    CATEGORY is then decided by the TRAIN-derived categorizer (memory/rules/kNN) —
    never by a hardcoded merchant→category map, and never from MM (docs/design.md, Eval integrity).

    Priority:
      1. Transfer (descriptor or email transfer rule) — only when `apply_transfer`.
         The eval passes apply_transfer=False so CATEGORY accuracy isn't conflated
         with transfer routing (transfers are scored separately / are unlabeled).
      2. If a MERCHANT-RECEIPT email matched, categorize the email merchant text via
         the train categorizer; use it if confident. Bank transaction-ALERT emails
         are skipped — they echo the same cryptic descriptor and
         add no disambiguating information.
      3. Fall back to categorizing the bank descriptor.
    """
    descriptor = tx.get("raw_descriptor", "")

    if apply_transfer and (tx.get("is_transfer_descriptor", False) or tx.get("is_transfer_email", False)):
        return {
            "category": "Transfer",
            "category_uid": None,
            "tier": "transfer_rule",
            "confidence": 0.95,
            "tier_abc": "A",
            "rationale": "transfer_rule:descriptor" if tx.get("is_transfer_descriptor") else "transfer_rule:email",
            "provenance": {},
        }

    # Bank transaction-alert senders carry the SAME merchant string as the statement
    # (no new info); payment gateways are generic. Neither should drive the category.
    _NOISE_MERCHANTS = {"tnspayments", "tns", "razorpay", "payu", "cashfree", "instamojo", "billdesk"}

    if tx.get("email_match"):
        sender = (tx.get("email_from") or "").lower()
        merchant = (tx.get("email_merchant") or "").strip()
        subject = (tx.get("email_subject") or "").strip()
        is_alert = bool(tx.get("email_is_bank_alert")) or _is_bank_alert(sender, subject)
        if not is_alert and merchant and merchant.lower() not in _NOISE_MERCHANTS:
            enrich_text = " ".join(t for t in [merchant, subject] if t).strip()
            res = categorizer.classify(descriptor=enrich_text, memo="")
            if res.get("category") and res["category"] != "Uncategorized":
                return {**res, "tier": "email+" + str(res.get("tier", "")),
                        "rationale": f"email_merchant:{merchant[:30]}"}

    return categorizer.classify(descriptor=descriptor, memo="")
