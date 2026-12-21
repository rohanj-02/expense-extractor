"""
core/taxonomy.py — MM category hierarchy helpers (leaf → parent rollup).

Money Manager categories are 2-level: a parent (e.g. 🚖 Transport, 🍜 Food) with
merchant/leaf children (Uber, Rapido / Eating out, Ordering In). The golden records
carry both `category` (leaf) and `category_parent` (its parent name, resolved from
ZCATEGORY.ZPUID), so we can build a leaf→parent map straight from the train-side
golden — no MM-DB coupling, no holdout read.

Two uses:
  - Eval: a "parent-level" accuracy that counts a prediction correct when it lands in
    the right PARENT family (Uber↔Rapido, Eating-out↔Ordering-in), since the human
    picks the exact leaf at sign-off.
  - Review/stage: when leaf confidence is low, propose the PARENT (a safe, broad
    bucket) and let the human narrow it — better than a confident-but-wrong leaf.

Deterministic: first parent seen for a category wins; map is built from a fixed,
sorted set of train-side sources.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).parent.parent
from core.mmdb import backup_path  # noqa: E402


# Train-side taxonomy sources (NEVER the holdout). combined_train.jsonl already unions
# the MM-history notes with the bank descriptors; train.jsonl is the fallback.
_DEFAULT_SOURCES = [
    PROJECT_ROOT / "data" / "golden" / "combined_train.jsonl",
    PROJECT_ROOT / "data" / "golden" / "train.jsonl",
    PROJECT_ROOT / "data" / "golden" / "statement_train.jsonl",
]


def load_rollup_map(sources: Optional[list[Path]] = None) -> dict[str, str]:
    """
    Return {category_leaf: parent_name} for every category that HAS a parent in the
    train-side golden. Categories that are themselves parents (or top-level) are absent
    — `rollup()` maps those to themselves.
    """
    if sources is None:
        sources = _DEFAULT_SOURCES
    m: dict[str, str] = {}
    for src in sources:
        if not src.exists():
            continue
        with open(src, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cat = rec.get("category")
                parent = rec.get("category_parent")
                if cat and parent and cat not in m:
                    m[cat] = parent
    return m


def rollup(category: Optional[str], rollup_map: dict[str, str]) -> str:
    """
    Roll a leaf category up to its parent family. A parent/top-level category (or an
    unknown one) rolls up to itself. `None`/empty → "Uncategorized".
    """
    if not category:
        return "Uncategorized"
    return rollup_map.get(category, category)


_DEFAULT_DB = backup_path(PROJECT_ROOT / "data")


def load_parent_uid_map(db_path: Optional[Path] = None) -> dict[str, dict]:
    """
    Read the MM category hierarchy (read-only) and return
        {leaf_category_uid: {"parent_uid": <ZPUID>, "parent_name": <parent ZNAME>}}
    for every category that HAS a parent (ZPUID set and resolvable). Used by staging to
    roll a low-confidence leaf prediction up to its parent (with a real, commit-able
    UID) so the human can narrow it at sign-off. The `.mmbak` is opened read-only.
    """
    import sqlite3

    if db_path is None:
        import glob
        cands = sorted(glob.glob(str(PROJECT_ROOT / "data" / "*.mmbak")))
        if not cands:
            return {}
        db_path = Path(cands[0])
    if not db_path.exists():
        return {}

    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT ZUID, ZNAME, ZPUID FROM ZCATEGORY").fetchall()
    except sqlite3.Error:
        return {}
    finally:
        con.close()

    name_by_uid = {r[0]: (r[1] or "") for r in rows if r[0]}
    out: dict[str, dict] = {}
    for uid, _name, puid in rows:
        if uid and puid and puid in name_by_uid:
            out[uid] = {"parent_uid": puid, "parent_name": name_by_uid[puid]}
    return out
