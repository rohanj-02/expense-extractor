"""
core/clean.py — Leave probable slips out of the history the agent learns from.

A past row is a slip when the person filed at least ODD_OTHERS nearly identical payments around the same
time, at least ODD_SHARE of them one way, before and after it, and this row another way: one month's rent
filed as something else. Without a later one it may be the start of a new way of filing, so it stays. A broader
name for the same thing (Transport for Cab) is not a slip either.
The row stays in the data. It is only not shown as an example of how the person files things.

This looks at past rows only. A row that is being filed or scored is never dropped or changed: leaving hard
rows out of a test raises the score without making the agent any better.
"""
from __future__ import annotations

from collections import Counter

ODD_OTHERS = 4
ODD_SHARE = 0.8
ODD_DAYS = 180
ODD_WORDS = 0.6


def odd_ones_out(history: list[dict]) -> set[int]:
    """Positions in `history` of the rows that contradict their nearly identical neighbours."""
    from core.agent import _days_apart, _payee_tokens, _plain, flow
    parent = {_plain(h.get("category")): _plain(h.get("category_parent")) for h in history if h.get("category_parent")}
    words = [frozenset(_payee_tokens(h.get("descriptor", ""))) for h in history]
    by_word: dict[str, list[int]] = {}
    for i, ws in enumerate(words):
        for w in ws:
            by_word.setdefault(w, []).append(i)
    odd: set[int] = set()
    for i, h in enumerate(history):
        if not h.get("category") or not words[i]:
            continue
        others: dict = {}
        for j in {j for w in words[i] for j in by_word[w]}:
            o = history[j]
            if j == i or not o.get("category") or (o.get("zuid") and o.get("zuid") == h.get("zuid")) or flow(o) != flow(h):
                continue
            gap = _days_apart(o.get("date_iso", ""), h.get("date_iso", ""))
            if gap is not None and abs(gap) <= ODD_DAYS and len(words[i] & words[j]) >= ODD_WORDS * len(words[i] | words[j]):
                others[o.get("zuid") or j] = (o["category"], gap)
        if len(others) >= ODD_OTHERS:
            usual, n = Counter(c for c, _ in others.values()).most_common(1)[0]
            gaps = [g for c, g in others.values() if c == usual]
            a, b = _plain(usual), _plain(h["category"])
            if a != b and parent.get(a) != b and parent.get(b) != a and n >= ODD_SHARE * len(others) and min(gaps) < 0 < max(gaps):
                odd.add(i)
    return odd


def without_slips(history: list[dict]) -> list[dict]:
    odd = odd_ones_out(history)
    return [h for i, h in enumerate(history) if i not in odd] if odd else history
