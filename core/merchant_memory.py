"""
core/merchant_memory.py — Train-derived MERCHANT-TOKEN memory (Phase 2).

Why this exists
---------------
`core/memory.py` keys on the WHOLE normalized descriptor, so it only fires when a
brand-new transaction repeats an exact past descriptor. Real bank-statement lines
are cryptic ("ZOMATO LTD", "NETFLIX.COM", "BLINKIT MARKETPLACE") and never match a
hand-typed Money Manager note ("zomato lunchbox") character-for-character.

This module learns a generalizable MERCHANT TOKEN -> category map: it pulls the
distinctive brand token out of each *train* descriptor and remembers the category
you most often filed it under. A new statement line is then matched if it CONTAINS
a known brand token.

Eval integrity (docs/design.md, Eval integrity)
-------------------------------
Derived from `data/golden/train.jsonl` ONLY. Never reads the holdout or the MM
answer key. Measured on the blind holdout like every other tier.

Guards against false categorization
-----------------------------------
A naive token->category map memorizes the ITEM/CONTEXT words you type ("banana",
"ice", "cream", "premium", "back", "one") and the PLACE/PEOPLE names in your notes
(a neighbourhood, a city code, a friend's first name) — none of which are merchants, and some of which
would mis-fire on a bank line that happens to contain a generic word. We keep only
tokens that survive ALL of:

  1. Not a generic stop-word (payment-rail / geography-suffix noise).
  2. Not an English dictionary word  -> brands ("zepto") survive, items ("banana") drop.
  3. Not in your non-merchant list (config/non_merchant_tokens.txt: local place
     names and first names that appear in your notes).
  4. >= MIN_SUPPORT transactions of evidence (one-offs don't generalize).
  5. >= MIN_DOMINANCE share for its top category (ambiguous tokens drop).

Merchant-memory hits get MODERATE confidence -> review tier B (never A). They are
*suggestions a human still signs off on*, never auto-committed.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

from core.memory import normalize

PROJECT_ROOT = Path(__file__).parent.parent
# Combined training corpus (MM-history notes ∪ bank descriptors); falls back to the
# MM-only train.jsonl until the combined file is built. See core.statement_golden.
_COMBINED_TRAIN = PROJECT_ROOT / "data" / "golden" / "combined_train.jsonl"
_MM_TRAIN = PROJECT_ROOT / "data" / "golden" / "train.jsonl"
TRAIN_PATH = _COMBINED_TRAIN if _COMBINED_TRAIN.exists() else _MM_TRAIN
MEMORY_OUT = PROJECT_ROOT / "data" / "merchant_memory.json"
WORDLIST_PATHS = ("/usr/share/dict/words", "/usr/dict/words")

# --- thresholds -------------------------------------------------------------
MIN_SUPPORT = 3        # need >= this many train txns mentioning the token
MIN_DOMINANCE = 0.80   # top category must be >= this share of the token's txns
MIN_TOKEN_LEN = 3      # "jio", "pvr", "a2b" are valid 3-char brands

# Confidence the matcher reports. Deliberately moderate so every hit lands in
# review tier B/C, not A — a merchant guess is reviewable, not authoritative.
MATCH_CONFIDENCE = 0.78

# Prefer a LEAF category whose name matches the merchant token over the train
# statistical majority (e.g. freshkart → a "FreshKart" leaf, not its "Groceries" parent).
# Derived from the MM taxonomy (a category literally
# named after the merchant), never from the answer key.
PREFER_LEAF = True

# --- stop-words: payment-rail prefixes, corporate suffixes, geography noise --
_STOP = set(
    """the and to for of in on at a an my me is it via and/or
    pvt ltd limited llp inc co company corp incorporated
    india indian online payment payments pay paytm upi pos card txn transaction
    purchase purchases store retail services service technologies technology
    solutions enterprises private branch bill recharge order orders new from with
    by gift vouchers voucher refund refunds amount paid spent debited credited""".split()
)

# Payment gateways print their own name before the shop's ("RAZ*CAFE MERIDIAN"). They serve every
# kind of shop, so they say nothing about the category, however often one of them was seen.
GATEWAYS = frozenset("raz razorpay payu ptm paytm cashfree billdesk ccavenue instamojo ingenico ing wl easebuzz "
                     "phonepe juspay stripe paypal".split())

# NON-MERCHANT proper nouns: neighbourhoods, city codes and first names that show up
# in hand-typed notes and would otherwise funnel to Transport / Bill-split. Removing
# them makes the memory MORE general (it can only drop coverage, never add leakage)
# and keeps place names out of categorization rules. The list is personal, so it lives
# in an optional, git-ignored config file: one token per line, `#` comments allowed.
NON_MERCHANT_PATH = PROJECT_ROOT / "config" / "non_merchant_tokens.txt"


def _load_non_merchant(path: Path = NON_MERCHANT_PATH) -> set[str]:
    if not path.exists():
        return set()
    return {w.lower() for line in path.read_text(encoding="utf-8").splitlines()
            for w in line.split("#", 1)[0].split()}


_NON_MERCHANT = _load_non_merchant()

_TOKEN_RE = re.compile(r"[a-z0-9&]+")


def _load_dictionary() -> set[str]:
    """Load the system English wordlist (used to drop common item/context words)."""
    for p in WORDLIST_PATHS:
        path = Path(p)
        if path.exists():
            words = set()
            with open(path, encoding="utf-8", errors="ignore") as f:
                for w in f:
                    w = w.strip().lower()
                    if w:
                        words.add(w)
            return words
    return set()  # no dictionary → filter is a no-op (still safe, just noisier)


def tokenize(descriptor: str) -> list[str]:
    """Normalized merchant-candidate tokens from a descriptor (order preserved)."""
    norm = normalize(descriptor)
    out = []
    for t in _TOKEN_RE.findall(norm):
        if len(t) < MIN_TOKEN_LEN:
            continue
        if t.isdigit():
            continue
        if t in _STOP or t in GATEWAYS or t in _NON_MERCHANT:
            continue
        out.append(t)
    return out


def _candidate(token: str, dictionary: set[str]) -> bool:
    """True if token is brand-like (survives the dictionary filter)."""
    if "&" in token:        # "h&m", "at&t" — keep, never a dict word
        return True
    return token not in dictionary


def build_merchant_memory(train_path: Path = TRAIN_PATH) -> dict:
    """Build {token: {category, category_uid, support, dominance, examples}} from train."""
    if not train_path.exists():
        print(f"ERROR: {train_path} not found. Run 'make golden' first.", file=sys.stderr)
        sys.exit(1)

    dictionary = _load_dictionary()

    # token -> Counter[(category, category_uid)] ; count once per transaction
    tok_cat: dict[str, Counter] = defaultdict(Counter)
    tok_examples: dict[str, list[str]] = defaultdict(list)

    total = 0
    with open(train_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            descriptor = (rec.get("descriptor") or "").strip()
            category = rec.get("category") or ""
            category_uid = rec.get("category_uid") or ""
            if not descriptor or not category:
                continue
            total += 1
            seen = set()
            for t in tokenize(descriptor):
                if not _candidate(t, dictionary):
                    continue
                if t in seen:
                    continue
                seen.add(t)
                tok_cat[t][(category, category_uid)] += 1
                if len(tok_examples[t]) < 3 and descriptor.lower() not in tok_examples[t]:
                    tok_examples[t].append(descriptor.lower())

    resolver = build_category_resolver(train_path) if PREFER_LEAF else {}

    memory: dict[str, dict] = {}
    for token, counter in tok_cat.items():
        support = sum(counter.values())
        if support < MIN_SUPPORT:
            continue
        # most-frequent category; tie-break alphabetically by name (deterministic)
        (category, category_uid), top_n = sorted(
            counter.items(), key=lambda kv: (-kv[1], kv[0][0])
        )[0]
        dominance = top_n / support
        if dominance < MIN_DOMINANCE:
            continue
        leaf_preferred = False
        # If a category is literally named after this merchant token (e.g. "Zepto"),
        # prefer that leaf over the statistical majority (e.g. its Groceries parent).
        if PREFER_LEAF and token in resolver and resolver[token][0] != category:
            category, category_uid = resolver[token]
            leaf_preferred = True
        memory[token] = {
            "category": category,
            "category_uid": category_uid or None,
            "support": support,
            "dominance": round(dominance, 3),
            "leaf_preferred": leaf_preferred,
            "examples": tok_examples[token],
        }

    return {
        "_meta": {
            "source": str(train_path),
            "total_records": total,
            "tokens": len(memory),
            "min_support": MIN_SUPPORT,
            "min_dominance": MIN_DOMINANCE,
            "dictionary_filtered": bool(dictionary),
        },
        "tokens": dict(sorted(memory.items(), key=lambda kv: (-kv[1]["support"], kv[0]))),
    }


def save_merchant_memory(memory: dict, out_path: Path = MEMORY_OUT) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(memory, f, indent=2, ensure_ascii=False)


def load_merchant_memory(path: Path = MEMORY_OUT) -> dict:
    if not path.exists():
        return {"tokens": {}}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class MerchantMemory:
    """Match a descriptor against the train-derived merchant-token memory."""

    def __init__(self, path: Path = MEMORY_OUT):
        self._tokens: dict[str, dict] = load_merchant_memory(path).get("tokens", {})

    def __len__(self) -> int:
        return len(self._tokens)

    def classify(self, descriptor: str) -> Optional[dict]:
        """
        Return a categorization if the descriptor contains a known brand token.

        When several brand tokens are present, the most specific wins:
        rank by (support * dominance) desc, then token alpha (deterministic).
        """
        hits = [(t, self._tokens[t]) for t in tokenize(descriptor) if t in self._tokens]
        if not hits:
            return None
        token, entry = sorted(
            hits, key=lambda te: (-(te[1]["support"] * te[1]["dominance"]), te[0])
        )[0]
        confidence = round(min(MATCH_CONFIDENCE, entry["dominance"]), 3)
        return {
            "category": entry["category"],
            "category_uid": entry["category_uid"],
            "tier": "merchant",
            "confidence": confidence,
            "rationale": f"merchant_token:{token} (n={entry['support']} share={entry['dominance']})",
            "provenance": {
                "token": token,
                "support": entry["support"],
                "dominance": entry["dominance"],
                "examples": entry.get("examples", []),
            },
        }


ALIASES_PATH = PROJECT_ROOT / "config" / "merchant_aliases.yaml"


def build_category_resolver(train_path: Path = TRAIN_PATH) -> dict:
    """
    Map a fuzzy category name (e.g. "streaming", "apparel") -> (canonical_name, uid).

    Several MM categories can share a display name (two "Snacks", two "Apparel").
    We resolve to the UID you ACTUALLY use most in train, so an alias commits under
    the same category your history already uses. Derived from train only.
    """
    from collections import Counter

    name_counts: dict[str, Counter] = defaultdict(Counter)
    if train_path.exists():
        with open(train_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cat = rec.get("category")
                uid = rec.get("category_uid")
                if not cat or not uid:
                    continue
                key = re.sub(r"[^a-z0-9]", "", cat.lower())
                if key:
                    name_counts[key][(cat, uid)] += 1

    resolver: dict[str, tuple[str, str]] = {}
    for key, counter in name_counts.items():
        (cat, uid), _ = counter.most_common(1)[0]
        resolver[key] = (cat, uid)
    return resolver


class MerchantAliases:
    """
    USER-CURATED merchant token -> category overrides (config/merchant_aliases.yaml).

    For cryptic bank-only tokens that never appear in your MM history (so they can't
    be learned from train) — e.g. "RAZ*CAFE MERIDIAN" -> Eating out. These are YOUR
    domain knowledge, authoritative, and checked BEFORE every other tier so you keep
    final say. Category names are resolved to the UID you use most in train.

    Eval integrity: user-authoritative, NOT derived from the blind holdout. They are
    excluded from holdout generalization claims (see docs/design.md, Eval integrity).
    """

    def __init__(self, path: Path = ALIASES_PATH, train_path: Path = TRAIN_PATH):
        self._aliases: list[dict] = []
        self._version = 0
        resolver = build_category_resolver(train_path)
        if not path.exists():
            return
        import yaml
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        self._version = data.get("version", 0)
        for entry in data.get("aliases", []):
            token = str(entry.get("token", "")).strip().lower()
            cat_name = str(entry.get("category", "")).strip()
            if not token or not cat_name:
                continue
            key = re.sub(r"[^a-z0-9]", "", cat_name.lower())
            canonical, uid = resolver.get(key, (cat_name, entry.get("category_uid")))
            self._aliases.append({
                "token": token,
                "category": canonical,
                "category_uid": uid,
                "note": entry.get("note", ""),
            })

    def __len__(self) -> int:
        return len(self._aliases)

    def classify(self, descriptor: str) -> Optional[dict]:
        """Return a categorization if the descriptor contains a user-aliased token."""
        norm = normalize(descriptor)
        for a in self._aliases:
            # token-contains: alias "meridian" matches "raz*cafe meridian"
            if a["token"] in norm:
                return {
                    "category": a["category"],
                    "category_uid": a["category_uid"],
                    "tier": "merchant_alias",
                    "confidence": 0.95,
                    "rationale": f"user_alias:{a['token']}→{a['category']}",
                    "provenance": {"token": a["token"], "source": "user", "note": a["note"]},
                }
        return None


if __name__ == "__main__":
    print(f"Building merchant memory from {TRAIN_PATH} ...")
    mem = build_merchant_memory()
    save_merchant_memory(mem)
    m = mem["_meta"]
    print("Done.")
    print(f"  Records processed : {m['total_records']}")
    print(f"  Merchant tokens   : {m['tokens']}")
    print(f"  Dictionary filter : {'on' if m['dictionary_filtered'] else 'OFF (no wordlist)'}")
    print(f"  Written to        : {MEMORY_OUT}")
