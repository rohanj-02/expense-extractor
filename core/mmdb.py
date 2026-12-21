"""
core/mmdb.py — Locate the Money Manager backup (.mmbak, a SQLite file).

Order: env MM_BACKUP, else the newest data/*.mmbak. The backup is only ever opened
read-only; staging works on a copy (see core/stage.py).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

PLACEHOLDER_NAME = "money_manager.mmbak"


def find_backup(data_dir: Path) -> Optional[Path]:
    env = os.environ.get("MM_BACKUP", "").strip()
    if env:
        return Path(env)
    found = sorted(Path(data_dir).glob("*.mmbak"), key=lambda p: (p.stat().st_mtime, p.name))
    return found[-1] if found else None


def backup_path(data_dir: Path) -> Path:
    """find_backup(), or the conventional placeholder path when none exists yet."""
    return find_backup(data_dir) or Path(data_dir) / PLACEHOLDER_NAME
