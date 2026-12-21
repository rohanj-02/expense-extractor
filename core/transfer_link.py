"""
core/transfer_link.py — Transfer detection + savings↔card autopay pairing.

This is the enrichment/linking layer for TRANSFERS (money moving between the
user's own accounts), kept deliberately OUT of the holdout-eval categorizer
(core/categorize.py). Two responsibilities:

  classify_transfer(descriptor, source_account_uid=None) → dict
    Structured transfer classification for a single raw descriptor:
      {is_transfer, type, dest_account_uid, rule_id}
    - A savings-account autopay/standing-instruction debit whose descriptor carries
      a credit-card PAN/tail (e.g. "CC 000000000XXXXXX0000 Autopay") → transfer_out
      to THAT card (dest resolved via core/accounts.card_tail_registry).
    - A broker/depository rule from transfer_rules.yaml → transfer_out to the
      investment account named by the rule's dest_account_uid.
    - A card statement's repayment CREDIT ("AUTOPAY THANK YOU") → transfer_in.

  link_transfer_pairs(txs, date_window=DEFAULT_DATE_WINDOW) → list[dict]
    Pair each savings-side transfer_out with the matching card-side transfer_in by
    whole-rupee amount equality (paise ignored for INR) + a small date window, and
    annotate both legs with a shared `transfer_link_id` / counterpart key.
    Inputs are never mutated — a NEW list is returned.

Determinism: sorted iteration, stable tie-breaks, content-addressed link ids.
Local-only: no network/model calls.
"""

from __future__ import annotations

import hashlib
import re
from typing import Optional

from core.accounts import card_tail_registry
from core.enrich import get_transfer_engine

# Date window (calendar days) for pairing a savings debit with the card credit.
# Autopay debit and the card's "AUTOPAY THANK YOU" credit usually land within a
# couple of days of each other.
DEFAULT_DATE_WINDOW = 3


# ---------------------------------------------------------------------------
# Card-tail detection in a descriptor
# ---------------------------------------------------------------------------
# We only treat trailing digits as a card tail when they sit in a card/PAN context,
# so a stray number elsewhere (a ₹83 amount, a "00 items" note) never false-matches.
#
# Two accepted card-token shapes:
#   1. A masked/long PAN token: >=8 chars of digits and X mask, e.g.
#      "000000000XXXXXX0000", "0000XXXXXXXX0000". Its trailing DIGITS are the tail.
#   2. An explicit "ending"/"card"/"xx"/"·" context immediately before the digits,
#      e.g. "card ending 0000", "ending …0000", "card ·00", "xx0000".
# ---------------------------------------------------------------------------

# A long masked/plain PAN token: at least 8 chars made of digits / x / X / * / spaces,
# anchored on a word boundary, ending in digits.
_PAN_TOKEN_RE = re.compile(r"(?<![0-9a-z])((?:[0-9xX*]\s?){8,})(\d{2,})", re.IGNORECASE)

# Explicit card-context directly before the tail digits. Accepted context words:
# ending / card / cc / autopay, an X-mask, a card-dot (·•∙), or "**" / "…" / "...".
_ENDING_CONTEXT_RE = re.compile(
    r"(?:ending|card(?:\s+no\.?)?|\bcc\b|\bautopay\b|xx+|x{2,}|[·•∙]|\*{2,}|\.{3}|…)"
    r"\s*[#:.…\-]?\s*(\d{2,6})\b",
    re.IGNORECASE,
)


def _candidate_tails(descriptor: str) -> list[str]:
    """
    Return candidate card tails found in a descriptor (each as a digit string),
    in a deterministic order, deduplicated. A candidate is the trailing digits of a
    masked/long PAN token, OR the digits following an ending/card/xx/· context.
    """
    norm = descriptor or ""
    found: list[str] = []

    for m in _PAN_TOKEN_RE.finditer(norm):
        # Group the whole token's trailing digit run.
        token = m.group(0)
        trailing = re.search(r"(\d+)$", token)
        if trailing:
            digits = trailing.group(1)
            if digits not in found:
                found.append(digits)

    for m in _ENDING_CONTEXT_RE.finditer(norm):
        digits = m.group(1)
        if digits not in found:
            found.append(digits)

    return found


def _match_card_tail(descriptor: str, registry: dict[str, str]) -> Optional[tuple[str, str]]:
    """
    Return (tail, dest_account_uid) for the FIRST registry tail that matches a card
    token in `descriptor`, else None.

    A registry tail "matches" a candidate when the candidate's trailing digits equal
    the registry tail (so "0000" matches the PAN token "...XXXXXX0000", and a 2-digit
    tail "00" matches "card ·00" or a PAN ending in 00; some issuers print only two). Registry tails are tried
    longest-first so a longer, more specific tail wins over a 2-digit one.
    """
    candidates = _candidate_tails(descriptor)
    if not candidates:
        return None
    # Deterministic: longest registry tail first, then lexical.
    for tail in sorted(registry, key=lambda t: (-len(t), t)):
        for cand in candidates:
            if cand.endswith(tail):
                return tail, registry[tail]
    return None


# ---------------------------------------------------------------------------
# Structured transfer classification
# ---------------------------------------------------------------------------

def _empty_result() -> dict:
    return {"is_transfer": False, "type": None, "dest_account_uid": None, "rule_id": ""}


def classify_transfer(
    descriptor: str,
    source_account_uid: Optional[str] = None,
    accounts: Optional[list[dict]] = None,
) -> dict:
    """
    Classify a single raw descriptor as a transfer (or not).

    Returns: {is_transfer: bool, type: "transfer_out"|"transfer_in"|None,
              dest_account_uid: str|None, rule_id: str}

    Resolution order (first match wins, deterministic):
      1. Card-tail in the descriptor under an autopay/card-bill rule → transfer_out
         to THAT specific card (dest from card_tail_registry). This is checked first
         because it pins the exact destination card.
      2. Any transfer_rules.yaml rule → its type + dest_account_uid (broker rules
         carry the investment account as dest; a card's payment credit is transfer_in).

    `source_account_uid` is accepted for symmetry/future use (e.g. to avoid linking a
    card to itself); it does not currently change the classification.
    """
    if not descriptor:
        return _empty_result()

    engine = get_transfer_engine()
    rule = engine.match(descriptor)

    registry = card_tail_registry(accounts)
    tail_match = _match_card_tail(descriptor, registry)

    # 1. Autopay / card-bill rule + a card tail → transfer_out to that card.
    #    Only when:
    #      - a transfer rule fired with type=transfer_out, AND
    #      - the rule does NOT already declare a dest_account_uid (broker/investment rules
    #        carry their own destination — card-tail detection must not override them), AND
    #      - the matched card is not the source account.
    if (
        tail_match is not None
        and rule is not None
        and rule["type"] == "transfer_out"
        and not rule.get("dest_account_uid")  # don't override broker/investment destination
    ):
        tail, dest_uid = tail_match
        if dest_uid != source_account_uid:
            return {
                "is_transfer": True,
                "type": "transfer_out",
                "dest_account_uid": dest_uid,
                "rule_id": rule["id"],
            }

    # 2. Generic rule (broker dest, autopay-thankyou transfer_in, etc.).
    if rule is not None:
        return {
            "is_transfer": True,
            "type": rule["type"],
            "dest_account_uid": rule.get("dest_account_uid"),
            "rule_id": rule["id"],
        }

    return _empty_result()


# ---------------------------------------------------------------------------
# Whole-rupee equality (INR — paise ignored)
# ---------------------------------------------------------------------------

def _inr_equal(a: float, b: float) -> bool:
    """
    Whole-rupee equality for INR: round each side to the nearest rupee and compare.
    e.g. autopay debit 12_345.00 vs card credit 12_344.80 → round→ 12345 == 12345.
    """
    try:
        return round(float(a)) == round(float(b))
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Pairing savings transfer_out ↔ card transfer_in
# ---------------------------------------------------------------------------

def _date_delta(d1: str, d2: str) -> Optional[int]:
    """Absolute calendar-day distance between two ISO dates, or None if unparseable."""
    from datetime import date as _date
    try:
        return abs((_date.fromisoformat(d1) - _date.fromisoformat(d2)).days)
    except (ValueError, TypeError):
        return None


def _tx_type(tx: dict) -> Optional[str]:
    """The transfer type of a tx: prefer an explicit `transfer_type`, else `type`."""
    return tx.get("transfer_type") or tx.get("type")


def link_transfer_pairs(
    txs: list[dict],
    date_window: int = DEFAULT_DATE_WINDOW,
) -> list[dict]:
    """
    Pair savings-side `transfer_out` legs with card-side `transfer_in` legs.

    A pair is formed when:
      - one tx has transfer type "transfer_out" and the other "transfer_in",
      - amounts are equal at WHOLE-RUPEE granularity (paise ignored, INR),
      - posting dates are within `date_window` calendar days,
      - (when known) the out-leg's dest_account_uid points at the in-leg's account.

    Each paired tx gets:
      transfer_link_id:        shared sha1 id for the pair
      transfer_counterpart:    the counterpart's zuidkey (or index fallback)

    Deterministic: candidate pairs are scored by (date_delta, dest-known, out-key,
    in-key) and assigned greedily best-first, one-to-one. Inputs are never mutated;
    a NEW list of NEW dicts is returned (order preserved).

    Each tx's transfer type is read from `transfer_type` if present, else `type`.
    """
    n = len(txs)
    # Stable key for each tx (zuidkey if present, else its original index).
    def _key(i: int) -> str:
        return str(txs[i].get("zuidkey") or f"#{i}")

    outs = [i for i in range(n) if _tx_type(txs[i]) == "transfer_out"]
    ins = [i for i in range(n) if _tx_type(txs[i]) == "transfer_in"]

    # Build candidate pairs with a deterministic score.
    candidates: list[tuple[tuple, int, int]] = []
    for oi in outs:
        out_tx = txs[oi]
        for ii in ins:
            in_tx = txs[ii]
            if not _inr_equal(out_tx.get("amount", 0), in_tx.get("amount", 0)):
                continue
            delta = _date_delta(out_tx.get("post_date_iso", ""), in_tx.get("post_date_iso", ""))
            if delta is None or delta > date_window:
                continue
            # Prefer pairs whose declared destination matches the credit's account.
            dest = out_tx.get("dest_account_uid")
            in_acct = in_tx.get("account_uid") or in_tx.get("account")
            dest_known = 0 if (dest and in_acct and dest == in_acct) else 1
            # If a destination IS declared but mismatches the in-leg's account, skip.
            if dest and in_acct and dest != in_acct:
                continue
            score = (delta, dest_known, _key(oi), _key(ii))
            candidates.append((score, oi, ii))

    candidates.sort(key=lambda c: c[0])

    used: set[int] = set()
    links: dict[int, tuple[str, int]] = {}  # tx_index → (link_id, counterpart_index)
    for score, oi, ii in candidates:
        if oi in used or ii in used:
            continue
        link_id = hashlib.sha1(f"{_key(oi)}|{_key(ii)}".encode()).hexdigest()[:16]
        links[oi] = (link_id, ii)
        links[ii] = (link_id, oi)
        used.add(oi)
        used.add(ii)

    out_list: list[dict] = []
    for i in range(n):
        new_tx = {**txs[i]}
        if i in links:
            link_id, counterpart = links[i]
            new_tx["transfer_link_id"] = link_id
            new_tx["transfer_counterpart"] = _key(counterpart)
        out_list.append(new_tx)
    return out_list
