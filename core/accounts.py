"""
core/accounts.py — account registry + statement → ZASSET account resolution.

Each entry in config/accounts.yaml carries `uid` (the real Money Manager
ZASSET.ZUID) and an optional `statement_match`: a list of lowercase substrings
that uniquely identify that account's statement (its product title or own
account number). Given a statement's extracted text, `resolve_account` returns
the matching account so its transactions can commit into the right ZASSET.

IMPORTANT — why match on title/account-number, NOT card tails:
  Bank statements cross-reference each other by card number (a savings-account
  statement lists "CC 000000000XXXXXX0000 Autopay" for the card it pays). Matching
  on a card tail would therefore match multiple accounts. We match only on
  statement-title/product strings and the account's OWN account number, which
  appear in exactly one statement. `resolve_account` raises on any ambiguity so a
  leak can never silently misattribute money.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml

PROJECT_ROOT = Path(__file__).parent.parent
ACCOUNTS_CONFIG = PROJECT_ROOT / "config" / "accounts.yaml"


def load_accounts(path: Path = ACCOUNTS_CONFIG) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f).get("accounts", [])


def resolve_account(text: str, accounts: Optional[list[dict]] = None) -> Optional[dict]:
    """
    Return the single account whose `statement_match` substrings appear in `text`.

    Returns None if nothing matches. Raises ValueError if >1 account matches
    (ambiguous → refuse rather than risk misattributing transactions).
    """
    if accounts is None:
        accounts = load_accounts()
    low = text.lower()
    hits: list[dict] = []
    for a in accounts:
        for sub in (a.get("statement_match") or []):
            if sub and sub.lower() in low:
                hits.append(a)
                break
    if not hits:
        return None
    if len(hits) > 1:
        names = ", ".join(str(a.get("name")) for a in hits)
        raise ValueError(f"ambiguous account match ({names}) — fix statement_match in accounts.yaml")
    return hits[0]


def account_map(accounts: Optional[list[dict]] = None) -> dict[str, str]:
    """
    label → ZASSETUID, for commit's `account_map`. Includes the account name, the
    uid itself, and every `statement_match` token — all lowercased — so a row whose
    `account` is a name, a uid, or a match token still resolves to the ZASSETUID.
    """
    if accounts is None:
        accounts = load_accounts()
    m: dict[str, str] = {}
    for a in accounts:
        uid = str(a["uid"])
        m[uid.lower()] = uid
        if a.get("name"):
            m[str(a["name"]).strip().lower()] = uid
        for sub in (a.get("statement_match") or []):
            if sub:
                m[sub.lower()] = uid
    return m


def uid_to_name(accounts: Optional[list[dict]] = None) -> dict[str, str]:
    """ZASSETUID → friendly account name."""
    if accounts is None:
        accounts = load_accounts()
    return {str(a["uid"]): str(a.get("name", a["uid"])) for a in accounts}


def card_tail_registry(accounts: Optional[list[dict]] = None) -> dict[str, str]:
    """
    Map a card-number tail (e.g. "0000", "00") → that card's ZASSETUID.

    Built ONLY from the optional `card_tail` field on CARD accounts. This drives
    transfer-destination linking (a savings-account autopay debit carrying a card
    PAN/tail → transfer_out to THAT card). It is deliberately SEPARATE from
    `resolve_account`/`statement_match`: card tails cross-reference between
    statements, so using them to resolve which account a *statement* belongs to
    would misattribute money. They are safe only as a transfer destination map.

    Deterministic: sorted iteration; if two accounts ever declared the same tail
    (a config error) the first by sorted (tail, uid) wins.
    """
    if accounts is None:
        accounts = load_accounts()
    reg: dict[str, str] = {}
    for a in sorted(accounts, key=lambda x: str(x.get("uid", ""))):
        tail = a.get("card_tail")
        if tail is None:
            continue
        tail = str(tail).strip()
        if tail and tail not in reg:
            reg[tail] = str(a["uid"])
    return reg
