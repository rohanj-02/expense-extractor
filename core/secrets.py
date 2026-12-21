"""
core/secrets.py — local-only secrets, never committed.

Currently holds the passwords used to decrypt bank-statement PDFs that arrive as
email attachments (most banks password-protect these). Reads config/secrets.yaml
(gitignored); absent file ⇒ no passwords (encrypted statements are then skipped
with a warning rather than crashing). Nothing here leaves the machine.

config/secrets.yaml shape:
    pdf_passwords:
      "<account-uid-or-name-or-label>": "<password>"
      _default: "<password used for any account not listed>"
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml

PROJECT_ROOT = Path(__file__).parent.parent
SECRETS_PATH = PROJECT_ROOT / "config" / "secrets.yaml"


def _load() -> dict:
    if not SECRETS_PATH.exists():
        return {}
    with open(SECRETS_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def pdf_password_for(account_uid: Optional[str] = None,
                     account_name: Optional[str] = None) -> Optional[str]:
    """The configured password for a specific account, else the `_default`, else None."""
    pw = _load().get("pdf_passwords", {}) or {}
    for k in (account_uid, account_name):
        if k and str(k) in pw:
            return pw[str(k)]
    return pw.get("_default")


def candidate_passwords() -> list[str]:
    """
    All known passwords, empty-first. Used when a statement is encrypted but its
    account isn't known yet — we must decrypt before we can read the account from
    the text, so we try each candidate until one opens the PDF.
    """
    pw = _load().get("pdf_passwords", {}) or {}
    out: list[str] = [""]            # try as-if-unencrypted first
    seen = {""}
    for v in pw.values():
        if v and v not in seen:
            out.append(v)
            seen.add(v)
    return out
