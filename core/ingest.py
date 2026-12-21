"""
core/ingest.py — Content-addressed raw cache for emails and statement files.

Emails are keyed by sha1(Message-ID) and persisted to:
  data/raw/emails/<sha1>.json         — normalized message dict (no binary blobs)
  data/raw/attachments/<sha1>/        — attachment bytes (written by gmail connector)

Statement files dropped into data/raw/statements_in/ are keyed by sha1(file contents)
and recorded in the same index.

Index: data/raw/index.json — maps sha1 → metadata; stable sorted keys.

Idempotency guarantee: re-ingesting the same Message-ID or statement file is a no-op
(existing entries are detected by sha1 key and skipped). The function returns the
count of newly added entries.

Usage:
  from core.ingest import ingest_emails, ingest_statements, load_index
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
EMAIL_CACHE_DIR = RAW_DIR / "emails"
ATTACHMENT_DIR = RAW_DIR / "attachments"
STATEMENTS_IN_DIR = RAW_DIR / "statements_in"
INDEX_PATH = RAW_DIR / "index.json"


# ---------------------------------------------------------------------------
# Index helpers
# ---------------------------------------------------------------------------

def _load_index() -> dict:
    """Load the raw index from disk, returning an empty dict if absent."""
    if INDEX_PATH.exists():
        with open(INDEX_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_index(index: dict) -> None:
    """Persist the index with sorted keys for deterministic diffs."""
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(dict(sorted(index.items())), f, indent=2, ensure_ascii=False)


def load_index() -> dict:
    """Public: load and return the current raw index."""
    return _load_index()


# ---------------------------------------------------------------------------
# Email ingestion
# ---------------------------------------------------------------------------

def _sha1_of_message_id(message_id: str) -> str:
    return hashlib.sha1(message_id.encode()).hexdigest()


def ingest_emails(messages: list[dict]) -> int:
    """
    Persist normalized email message dicts to the content-addressed cache.

    Args:
        messages: list of dicts from connectors.gmail.fetch_messages().

    Returns:
        Count of newly ingested messages (already-seen messages are skipped).
    """
    EMAIL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    index = _load_index()
    new_count = 0

    for msg in messages:
        message_id = msg.get("message_id", "")
        if not message_id:
            continue

        sha1 = _sha1_of_message_id(message_id)

        # Idempotency: skip if already present
        if sha1 in index and (EMAIL_CACHE_DIR / f"{sha1}.json").exists():
            continue

        # Write the message dict (without attachment bytes — those are in bytes_path)
        out_path = EMAIL_CACHE_DIR / f"{sha1}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(msg, f, indent=2, ensure_ascii=False)

        try:
            rel_path = str(out_path.relative_to(PROJECT_ROOT))
        except ValueError:
            rel_path = str(out_path)

        index[sha1] = {
            "type": "email",
            "message_id": message_id,
            "sha1": sha1,
            "date_iso": msg.get("date_iso", ""),
            "from_addr": msg.get("from_addr", ""),
            "subject": msg.get("subject", ""),
            "path": rel_path,
        }
        new_count += 1

    _save_index(index)
    return new_count


# ---------------------------------------------------------------------------
# Statement file ingestion
# ---------------------------------------------------------------------------

def _sha1_of_file(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ingest_statements(
    statements_in_dir: Optional[Path] = None,
) -> int:
    """
    Scan data/raw/statements_in/ for statement files (CSV, PDF) and record
    each in the content-addressed index, keyed by sha1(file bytes).

    Already-indexed files (same sha1) are skipped (idempotent).

    Returns:
        Count of newly indexed statement files.
    """
    if statements_in_dir is None:
        statements_in_dir = STATEMENTS_IN_DIR

    statements_in_dir.mkdir(parents=True, exist_ok=True)
    index = _load_index()
    new_count = 0

    for fpath in sorted(statements_in_dir.iterdir()):
        if not fpath.is_file():
            continue
        suffix = fpath.suffix.lower()
        if suffix not in {".csv", ".pdf", ".xlsx", ".xls"}:
            continue

        sha1 = _sha1_of_file(fpath)

        if sha1 in index:
            continue  # idempotent skip

        try:
            rel_path = str(fpath.relative_to(PROJECT_ROOT))
        except ValueError:
            rel_path = str(fpath)

        index[sha1] = {
            "type": "statement",
            "sha1": sha1,
            "original_name": fpath.name,
            "suffix": suffix,
            "path": rel_path,
        }
        new_count += 1

    _save_index(index)
    return new_count


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(PROJECT_ROOT))

    from connectors.gmail import fetch_messages, is_fixture_mode

    mode = "fixture" if is_fixture_mode() else "live"
    print(f"==> Ingesting emails (mode={mode}) ...")
    messages = fetch_messages()
    new_emails = ingest_emails(messages)
    print(f"    Emails fetched     : {len(messages)}")
    print(f"    Newly ingested     : {new_emails}")
    print(f"    (re-runs are no-op)")

    print(f"==> Indexing statements from {STATEMENTS_IN_DIR} ...")
    new_stmts = ingest_statements()
    print(f"    Newly indexed      : {new_stmts}")

    idx = load_index()
    print(f"    Total index entries: {len(idx)}")
    print(f"    Index written to   : {INDEX_PATH}")
