"""
core/memory.py — Build merchant→category memory from the TRAIN golden set.

Memory construction:
  1. Normalize each descriptor: lowercase, collapse whitespace, strip common
     card-prefix noise (e.g. "POS ", "UPI-", "NFS*", etc.).
  2. Count (normalized_descriptor → category) pairs.
  3. Most-frequent category wins; ties broken alphabetically by category name
     (deterministic).
  4. Also index leaf sub-category names as aliases (e.g. "uber", "blinkit").

Persists to data/memory.json (keys sorted for reproducibility/diff-friendliness).

Usage:
  python -m core.memory
  # or via Makefile: make memory
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
# The combined training corpus = MM-history notes ∪ bank statement descriptors
# (built by core.statement_golden.build_combined_train). Falls back to the MM-only
# train.jsonl if the combined file hasn't been built yet.
_COMBINED_TRAIN = PROJECT_ROOT / "data" / "golden" / "combined_train.jsonl"
_MM_TRAIN = PROJECT_ROOT / "data" / "golden" / "train.jsonl"
TRAIN_PATH = _COMBINED_TRAIN if _COMBINED_TRAIN.exists() else _MM_TRAIN
MEMORY_OUT = PROJECT_ROOT / "data" / "memory.json"

# ---------------------------------------------------------------------------
# Noise patterns to strip from descriptors before building memory.
# These are common prefixes added by banks / UPI rails that don't carry
# merchant signal. Expand as you encounter new patterns.
# ---------------------------------------------------------------------------
_STRIP_PREFIXES = re.compile(
    r"^(?:"
    r"pos[ *-]?"
    r"|upi[ /-]?"
    r"|nfs[ *]?"
    r"|imps[ /-]?"
    r"|neft[ /-]?"
    r"|ach[ /-]?"
    r"|nach[ /-]?"
    r"|trf[ /-]?"
    r"|transfer[ /-]?"
    r"|pytm[ /-]?"       # Paytm prefix on some banks
    r"|phonepe[ /-]?"
    r"|gpay[ /-]?"
    r")",
    re.IGNORECASE,
)

_WHITESPACE = re.compile(r"\s+")

# Card-number / ref-number suffixes — strip trailing numeric noise
_TRAILING_NOISE = re.compile(r"[\s\-_/\\]+\d{4,}$")


def normalize(descriptor: str) -> str:
    """Normalize a raw descriptor for memory lookup."""
    s = descriptor.strip().lower()
    # Strip leading bank/UPI prefixes
    s = _STRIP_PREFIXES.sub("", s).strip()
    # Strip trailing numeric noise (card digits, ref numbers)
    s = _TRAILING_NOISE.sub("", s).strip()
    # Collapse whitespace
    s = _WHITESPACE.sub(" ", s)
    return s


def build_memory(train_path: Path = TRAIN_PATH) -> dict:
    """
    Read train.jsonl and build the memory dict.

    Returns a dict with two sections:
      "descriptor_to_category": {normalized_descriptor: {category, category_uid, count}}
      "alias_to_category":      {lower_category_name:   {category, category_uid}}
    """
    if not train_path.exists():
        print(f"ERROR: {train_path} not found. Run 'make golden' first.", file=sys.stderr)
        sys.exit(1)

    # -----------------------------------------------------------------------
    # Pass 1: count (normalized_descriptor, category, category_uid) triples
    # -----------------------------------------------------------------------
    # descriptor → Counter of (category, category_uid) tuples
    counts: dict[str, Counter] = defaultdict(Counter)
    # category_uid → category_name (for alias building)
    uid_to_name: dict[str, str] = {}

    skipped = 0
    total = 0

    with open(train_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            total += 1

            descriptor = rec.get("descriptor", "").strip()
            category = rec.get("category") or ""
            category_uid = rec.get("category_uid") or ""

            if not descriptor:
                skipped += 1
                continue
            if not category:
                skipped += 1
                continue

            norm = normalize(descriptor)
            if not norm:
                skipped += 1
                continue

            key = (category, category_uid)
            counts[norm][key] += 1

            if category_uid and category_uid not in uid_to_name:
                uid_to_name[category_uid] = category

    # -----------------------------------------------------------------------
    # Pass 2: resolve to most-frequent category (ties → alphabetical by name)
    # -----------------------------------------------------------------------
    descriptor_to_category: dict[str, dict] = {}
    for norm_desc, counter in counts.items():
        # Sort: primary key = -count, secondary = category_name (alpha, deterministic)
        best = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0][0]))[0]
        (category, category_uid), count = best
        descriptor_to_category[norm_desc] = {
            "category": category,
            "category_uid": category_uid,
            "count": count,
        }

    # -----------------------------------------------------------------------
    # Pass 3: build alias index from category names themselves
    # e.g. "uber" → Uber, "blinkit" → Blinkit
    # -----------------------------------------------------------------------
    alias_to_category: dict[str, dict] = {}
    for uid, name in uid_to_name.items():
        alias = normalize(name)  # lowercase, strip noise
        if alias and alias not in alias_to_category:
            alias_to_category[alias] = {
                "category": name,
                "category_uid": uid,
            }

    memory = {
        "_meta": {
            "source": str(train_path),
            "total_records": total,
            "skipped": skipped,
            "unique_descriptors": len(descriptor_to_category),
            "aliases": len(alias_to_category),
        },
        "descriptor_to_category": dict(sorted(descriptor_to_category.items())),
        "alias_to_category": dict(sorted(alias_to_category.items())),
    }
    return memory


def save_memory(memory: dict, out_path: Path = MEMORY_OUT) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(memory, f, indent=2, ensure_ascii=False, sort_keys=False)


def load_memory(path: Path = MEMORY_OUT) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Memory file not found at {path}. Run 'make memory' first."
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    print(f"Building memory from {TRAIN_PATH} ...")
    mem = build_memory()
    save_memory(mem)
    m = mem["_meta"]
    print(f"Done.")
    print(f"  Records processed : {m['total_records']}")
    print(f"  Skipped           : {m['skipped']}")
    print(f"  Unique descriptors: {m['unique_descriptors']}")
    print(f"  Aliases           : {m['aliases']}")
    print(f"  Written to        : {MEMORY_OUT}")
