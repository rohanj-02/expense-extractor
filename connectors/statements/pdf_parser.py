"""
connectors/statements/pdf_parser.py — PDF statement parser (pdfplumber).

Architecture:
  - PdfStatementParser is the entry point. It opens the PDF (decrypting with a
    password when the statement is protected, as bank e-statements usually are).
  - `_detect_issuer` scans the statement text and returns an issuer hook.
  - Each hook is a function: (pdf, account, source_ref) -> list[StatementTx].
  - With no hook, `_generic_parse` looks for a ruled table with date + amount
    columns, and raises if it cannot confidently find one.

Why per-issuer hooks
--------------------
Real statements are not tidy tables. In practice each issuer needs its own small
parser: transaction lines are free text, the debit/credit flag may exist only as a
font colour, the product name may appear only on a later page, and summary boxes
look a lot like transactions. A hook rebuilds each visual line from the PDF's
characters and parses it. It can then RECONCILE the parsed rows against the totals the
statement itself prints, so a parser that silently drops a row fails loudly instead.
The generic table parser has no such check.

This public repository ships one hook, `_parse_demo_card`, for the synthetic
"Demo Bank" card statement in demo/sample_data/. It rebuilds lines from characters and
reads colour-coded credits, as the hooks for real banks do, and it reconciles totals on
every run (the private hooks do that check in their tests). Hooks for real banks are
deliberately not published. To add one,
write a function with the same signature and register a distinctive lowercase
string from the statement in ISSUER_HOOKS.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from connectors.statements.base import StatementParser, StatementTx

# ---------------------------------------------------------------------------
# Amount / date parsing helpers
# ---------------------------------------------------------------------------

_AMOUNT_RE = re.compile(
    r"[\-\+]?\s*(?:₹|Rs\.?|INR)?\s*[\d,]+(?:\.\d{1,2})?(?:\s*(?:Cr|Dr))?",
    re.IGNORECASE,
)
_DATE_FMTS = ["%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d", "%d %b %Y", "%d-%b-%Y", "%d/%b/%Y"]


def _try_parse_date(raw: str) -> Optional[str]:
    raw = raw.strip()
    for fmt in _DATE_FMTS:
        try:
            return datetime.strptime(raw, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def _parse_amount_str(raw: str) -> Optional[float]:
    """Parse an amount cell which may contain 'Cr'/'Dr' suffix."""
    raw = raw.strip()
    is_credit = bool(re.search(r"\bCr\b", raw, re.IGNORECASE))
    is_debit = bool(re.search(r"\bDr\b", raw, re.IGNORECASE))
    cleaned = re.sub(r"[^\d.\-]", "", raw.replace(",", ""))
    if not cleaned:
        return None
    try:
        val = float(cleaned)
        if is_debit:
            val = -abs(val)
        elif is_credit:
            val = abs(val)
        return val
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Generic fallback parser
# ---------------------------------------------------------------------------

def _col_looks_like_date(header: str) -> bool:
    return bool(re.search(r"\bdate\b", header, re.IGNORECASE))


def _col_looks_like_amount(header: str) -> bool:
    return bool(re.search(r"\b(amount|debit|credit|dr|cr|withdrawal|deposit)\b", header, re.IGNORECASE))


def _col_looks_like_desc(header: str) -> bool:
    return bool(re.search(r"\b(description|narration|particulars|merchant|details|remark)\b", header, re.IGNORECASE))


def _generic_parse(
    pdf,
    account: str,
    source_ref: str,
    currency: str = "INR",
) -> list[StatementTx]:
    """
    Generic PDF table parser. Tries each page's tables and picks the one
    that has recognizable date + amount columns. Raises if none found.
    """
    rows: list[StatementTx] = []

    for page in pdf.pages:
        tables = page.extract_tables()
        for table in tables:
            if not table or len(table) < 2:
                continue

            headers = [str(h or "").strip() for h in table[0]]
            if not headers:
                continue

            # Find column indices
            date_idx = next((i for i, h in enumerate(headers) if _col_looks_like_date(h)), None)
            desc_idx = next((i for i, h in enumerate(headers) if _col_looks_like_desc(h)), None)

            # Amount: try combined first, then separate debit/credit
            amount_idx = next((i for i, h in enumerate(headers) if re.search(r"\bamount\b", h, re.IGNORECASE)), None)
            debit_idx = next((i for i, h in enumerate(headers) if re.search(r"\b(debit|dr|withdrawal)\b", h, re.IGNORECASE)), None)
            credit_idx = next((i for i, h in enumerate(headers) if re.search(r"\b(credit|cr|deposit)\b", h, re.IGNORECASE)), None)

            if date_idx is None:
                continue
            if amount_idx is None and (debit_idx is None and credit_idx is None):
                continue
            if desc_idx is None:
                # Fall back to longest text column
                desc_idx = max(range(len(headers)), key=lambda i: len(headers[i]))

            for data_row in table[1:]:
                if not data_row or all((c or "").strip() == "" for c in data_row):
                    continue

                def _cell(idx):
                    if idx is None or idx >= len(data_row):
                        return ""
                    return str(data_row[idx] or "").strip()

                raw_date = _cell(date_idx)
                post_date = _try_parse_date(raw_date)
                if not post_date:
                    continue

                raw_desc = _cell(desc_idx)

                if amount_idx is not None:
                    val = _parse_amount_str(_cell(amount_idx))
                    if val is None:
                        continue
                    tx_type = "income" if val >= 0 else "expense"
                    amount = abs(val)
                else:
                    debit = _parse_amount_str(_cell(debit_idx))
                    credit = _parse_amount_str(_cell(credit_idx))
                    if debit and abs(debit) > 0:
                        tx_type = "expense"
                        amount = abs(debit)
                    elif credit and abs(credit) > 0:
                        tx_type = "income"
                        amount = abs(credit)
                    else:
                        continue

                rows.append(StatementTx(
                    account=account,
                    post_date_iso=post_date,
                    amount=amount,
                    currency=currency,
                    type=tx_type,
                    raw_descriptor=raw_desc,
                    source_ref=source_ref,
                ))

    return rows


# ---------------------------------------------------------------------------
# Building blocks for issuer hooks
# ---------------------------------------------------------------------------

def _color_is_credit(colors) -> bool:
    """
    Several issuers print CREDITS (payments, refunds, reversals) in a green-ish
    colour and DEBITS in black or grey, with no "Cr"/"Dr" marker at all. Detect a
    green-dominant fill colour from the per-character non-stroking colour. Debits
    are black (0,0,0) or grey (g == r), so green dominance (g high, r low, g-r large)
    separates them without hard-coding one issuer's exact shade.
    """
    for col in colors:
        if isinstance(col, (tuple, list)) and len(col) == 3:
            r, g, b = col
            if g > 0.5 and r < 0.45 and (g - r) > 0.25:
                return True
    return False


def _iter_line_chars(page):
    """Yield each visual line's chars (grouped by rounded top, sorted by x0)."""
    lines: dict = {}
    for ch in page.chars:
        lines.setdefault(round(ch["top"]), []).append(ch)
    for top in sorted(lines):
        yield sorted(lines[top], key=lambda c: c["x0"])


def _reconstruct_line(chs, gap: float = 1.0):
    """Rebuild line text from chars (inserting spaces on x-gaps); return (text, src_chars)
    where src_chars[i] is the source char for text[i] (None for inserted spaces)."""
    text_parts: list[str] = []
    srcs: list = []
    prev = None
    for c in chs:
        if prev is not None and c["x0"] - prev["x1"] > gap:
            text_parts.append(" ")
            srcs.append(None)
        text_parts.append(c["text"])
        srcs.append(c)
        prev = c
    return "".join(text_parts), srcs


def _stated_total(text: str, label: str) -> Optional[float]:
    """The amount printed after `label` in a statement summary, or None if absent."""
    m = re.search(re.escape(label) + r"[^\d]{0,40}?(\d[\d,]*\.\d{2})", text, re.IGNORECASE)
    return float(m.group(1).replace(",", "")) if m else None


def _reconcile(rows: list[StatementTx], text: str, source: str,
               debit_label: str, credit_label: str, tolerance: float = 0.02) -> None:
    """Raise if parsed debits/credits disagree with the totals the statement prints."""
    for label, kind in ((debit_label, "expense"), (credit_label, "income")):
        stated = _stated_total(text, label)
        if stated is None:
            continue
        parsed = round(sum(r.amount for r in rows if r.type == kind), 2)
        if abs(parsed - stated) > tolerance:
            raise ValueError(f"Reconciliation failed for {source!r}: {label} parsed "
                             f"{parsed:.2f} vs stated {stated:.2f}")


# ---------------------------------------------------------------------------
# Demo Bank credit card (synthetic; rendered by demo/statements.py)
# ---------------------------------------------------------------------------
# Line format: `DD/MM/YYYY  <DESCRIPTOR>  <AMOUNT>`. Credits carry no marker: they
# are printed in green. The summary box states "Purchases & debits" and "Payments &
# credits", and both must reconcile with the parsed rows.

_DEMO_CARD_LINE = re.compile(r"^\s*(\d{2}/\d{2}/\d{4})\s+(.+?)\s+(\d[\d,]*\.\d{2})\s*$")


def _parse_demo_card(pdf, account: str, source_ref: str) -> list[StatementTx]:
    """Demo Bank Platinum credit-card statement: colour-coded credits, reconciled totals."""
    rows: list[StatementTx] = []
    full_text: list[str] = []
    for page in pdf.pages:
        full_text.append(page.extract_text() or "")
        for chs in _iter_line_chars(page):
            text, srcs = _reconstruct_line(chs)
            m = _DEMO_CARD_LINE.match(text)
            if not m:
                continue
            am_start, am_end = m.span(3)
            amt_colors = {srcs[i].get("non_stroking_color")
                          for i in range(am_start, am_end) if i < len(srcs) and srcs[i] is not None}
            rows.append(StatementTx(
                account=account,
                post_date_iso=datetime.strptime(m.group(1), "%d/%m/%Y").date().isoformat(),
                amount=float(m.group(3).replace(",", "")),
                currency="INR",
                type="income" if _color_is_credit(amt_colors) else "expense",
                raw_descriptor=re.sub(r"\s+", " ", m.group(2)).strip(),
                source_ref=source_ref,
            ))
    _reconcile(rows, "\n".join(full_text), source_ref,
               debit_label="Purchases & debits", credit_label="Payments & credits")
    return rows


# Issuer detection: ordered (key, hook). The first key found in the statement text
# (lowercased) wins, so list more specific keys before generic ones. A production
# deployment registers one entry per card or account product it receives.
ISSUER_HOOKS: list[tuple[str, Callable]] = [
    ("demo bank platinum credit card", _parse_demo_card),
]


def _detect_issuer(pdf) -> Optional[Callable]:
    """
    Scan ALL pages' text for an issuer key (ordered, specific first). Every page is
    scanned because some issuers print the product name only on a later page; a
    first-page-only scan then picks the wrong parser and yields 0 rows.
    """
    text = "\n".join((pg.extract_text() or "") for pg in pdf.pages).lower()
    for key, fn in ISSUER_HOOKS:
        if key in text:
            return fn
    return None


# ---------------------------------------------------------------------------
# Main parser class
# ---------------------------------------------------------------------------

class PdfStatementParser(StatementParser):
    """PDF statement parser using pdfplumber. Dispatches to issuer hooks."""

    def can_parse(self, file_path: Path) -> bool:
        return file_path.suffix.lower() == ".pdf"

    def parse(
        self,
        file_path: Path,
        account: str,
        source_ref: str,
        currency: str = "INR",
        password: Optional[str] = None,
    ) -> list[StatementTx]:
        """
        Parse a PDF statement for the given account.

        First page text is checked against ISSUER_HOOKS for a bank-specific
        parser; falls back to _generic_parse. `password` decrypts encrypted
        statements (bank email attachments are typically password-protected).

        Raises:
            ValueError: if 0 rows parsed.
        """
        try:
            import pdfplumber  # type: ignore
        except ImportError as e:
            raise ImportError("pdfplumber is required: pip install pdfplumber") from e

        with pdfplumber.open(file_path, password=password or "") as pdf:
            hook = _detect_issuer(pdf)
            if hook is not None:
                rows = hook(pdf, account, source_ref)
            else:
                rows = _generic_parse(pdf, account, source_ref, currency=currency)

        self._assert_nonempty(rows, str(file_path))
        return rows
