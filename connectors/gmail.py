"""
connectors/gmail.py — Gmail connector (Phase 1).

Backends (auto-selected; override with GMAIL_AUTH_MODE=oauth|imap|fixture):
  - oauth   : Gmail API with OAuth read-only scope (gmail.readonly) — PREFERRED.
              Server-enforced read-only. See connectors/google_auth.py; authorize
              once with `make auth`.
  - imap    : IMAP + App Password (fallback). GMAIL_USER / GMAIL_APP_PASSWORD.
  - fixture : reads .eml files from tests/fixtures/emails/ (no network/credentials).

Incremental fetch uses a stored cursor (data/cursor.json): IMAP UID for the imap
backend, max message internalDate for the oauth backend. Importing this module
NEVER requires the network, credentials, or the google/imap libraries — all are
imported lazily inside the relevant backend.
"""

from __future__ import annotations

import email
import email.policy
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from email.header import decode_header as _decode_header
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).parent.parent
CURSOR_PATH = PROJECT_ROOT / "data" / "cursor.json"
ACCOUNTS_PATH = PROJECT_ROOT / "config" / "accounts.yaml"
FIXTURE_DIR = PROJECT_ROOT / "tests" / "fixtures" / "emails"

IMAP_HOST = "imap.gmail.com"
IMAP_PORT = 993
DEFAULT_LABEL = "Expenses"


# ---------------------------------------------------------------------------
# Header decoding helpers
# ---------------------------------------------------------------------------

def _decode_str(raw: Optional[str]) -> str:
    """Decode an RFC 2047-encoded header value to a plain string."""
    if not raw:
        return ""
    parts = _decode_header(raw)
    out = []
    for fragment, charset in parts:
        if isinstance(fragment, bytes):
            # Normalize charset: unknown-8bit, unknown, None → utf-8 fallback
            cs = charset or "utf-8"
            if cs.lower() in ("unknown-8bit", "unknown", "x-unknown"):
                cs = "utf-8"
            try:
                out.append(fragment.decode(cs, errors="replace"))
            except (LookupError, ValueError):
                out.append(fragment.decode("utf-8", errors="replace"))
        else:
            out.append(fragment)
    return "".join(out).strip()


def _parse_date_iso(date_str: str) -> str:
    """Parse an RFC 2822 date string to ISO 8601 (YYYY-MM-DD). Returns '' on failure."""
    if not date_str:
        return ""
    try:
        # email.utils.parsedate_to_datetime requires Python 3.3+
        from email.utils import parsedate_to_datetime
        dt = parsedate_to_datetime(date_str)
        return dt.astimezone(timezone.utc).date().isoformat()
    except Exception:
        return date_str[:10] if len(date_str) >= 10 else date_str


# ---------------------------------------------------------------------------
# Message normalization — shared by live and fixture paths
# ---------------------------------------------------------------------------

def _extract_body(msg: email.message.Message) -> tuple[str, str]:
    """Return (body_text, body_html) extracted from a parsed email.Message."""
    body_text = ""
    body_html = ""
    if msg.is_multipart():
        for part in msg.walk():
            ct = part.get_content_type()
            cd = part.get("Content-Disposition", "")
            if "attachment" in cd:
                continue
            if ct == "text/plain" and not body_text:
                payload = part.get_payload(decode=True)
                charset = part.get_content_charset() or "utf-8"
                body_text = payload.decode(charset, errors="replace") if payload else ""
            elif ct == "text/html" and not body_html:
                payload = part.get_payload(decode=True)
                charset = part.get_content_charset() or "utf-8"
                body_html = payload.decode(charset, errors="replace") if payload else ""
    else:
        ct = msg.get_content_type()
        payload = msg.get_payload(decode=True)
        charset = msg.get_content_charset() or "utf-8"
        text = payload.decode(charset, errors="replace") if payload else ""
        if ct == "text/html":
            body_html = text
        else:
            body_text = text
    return body_text, body_html


def _extract_attachments(
    msg: email.message.Message,
    attachment_dir: Path,
    msg_hash: str,
) -> list[dict]:
    """
    Save attachment bytes under attachment_dir/<msg_hash>/<filename> and return
    a list of {filename, content_type, bytes_path} dicts.
    """
    attachments = []
    if not msg.is_multipart():
        return attachments

    for part in msg.walk():
        cd = part.get("Content-Disposition", "")
        if "attachment" not in cd:
            continue
        raw_fname = part.get_filename() or "attachment"
        filename = _decode_str(raw_fname)
        content_type = part.get_content_type()
        payload = part.get_payload(decode=True)
        if payload is None:
            continue

        out_dir = attachment_dir / msg_hash
        out_dir.mkdir(parents=True, exist_ok=True)
        # Sanitize filename for filesystem
        safe_name = re.sub(r"[^\w.\-]", "_", filename)
        out_path = out_dir / safe_name
        out_path.write_bytes(payload)
        attachments.append(
            {
                "filename": filename,
                "content_type": content_type,
                "bytes_path": str(out_path),
            }
        )
    return attachments


def _message_to_dict(
    msg: email.message.Message,
    uid: int,
    attachment_dir: Path,
) -> dict:
    """Convert a parsed email.Message to the normalized message dict."""
    message_id = _decode_str(msg.get("Message-ID", ""))
    if not message_id:
        # Fallback: hash the subject + date + from
        raw = (msg.get("Subject", "") + msg.get("Date", "") + msg.get("From", "")).encode()
        message_id = f"<generated-{hashlib.sha1(raw).hexdigest()[:16]}@fixture>"

    msg_hash = hashlib.sha1(message_id.encode()).hexdigest()
    body_text, body_html = _extract_body(msg)
    attachments = _extract_attachments(msg, attachment_dir, msg_hash)

    return {
        "message_id": message_id,
        "uid": uid,
        "date_iso": _parse_date_iso(msg.get("Date", "")),
        "from_addr": _decode_str(msg.get("From", "")),
        "subject": _decode_str(msg.get("Subject", "")),
        "body_text": body_text,
        "body_html": body_html,
        "attachments": attachments,
    }


# ---------------------------------------------------------------------------
# Cursor (incremental fetch state)
# ---------------------------------------------------------------------------

def _load_cursor(label: str) -> int:
    """Return the highest UID seen for this label, or 0 if never fetched."""
    if CURSOR_PATH.exists():
        with open(CURSOR_PATH, encoding="utf-8") as f:
            data = json.load(f)
        return int(data.get(label, 0))
    return 0


def _save_cursor(label: str, uid: int) -> None:
    """Persist the highest UID seen for this label."""
    CURSOR_PATH.parent.mkdir(parents=True, exist_ok=True)
    data: dict = {}
    if CURSOR_PATH.exists():
        with open(CURSOR_PATH, encoding="utf-8") as f:
            data = json.load(f)
    data[label] = uid
    with open(CURSOR_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)


# ---------------------------------------------------------------------------
# Fixture mode
# ---------------------------------------------------------------------------

def _fetch_fixture_messages(attachment_dir: Path) -> list[dict]:
    """
    Read all .eml files from FIXTURE_DIR and return normalized message dicts.
    UIDs are assigned as sequential integers (1-indexed, sorted by filename).
    """
    if not FIXTURE_DIR.exists():
        return []

    eml_files = sorted(FIXTURE_DIR.glob("*.eml"))
    messages = []
    for uid, eml_path in enumerate(eml_files, start=1):
        raw = eml_path.read_bytes()
        msg = email.message_from_bytes(raw, policy=email.policy.compat32)
        d = _message_to_dict(msg, uid=uid, attachment_dir=attachment_dir)
        messages.append(d)
    return messages


# ---------------------------------------------------------------------------
# Live IMAP mode
# ---------------------------------------------------------------------------

def _fetch_live_messages(
    user: str,
    password: str,
    label: str,
    attachment_dir: Path,
) -> list[dict]:
    """
    Connect to Gmail IMAP, fetch messages since the stored cursor UID,
    return normalized message dicts, and advance the cursor.
    """
    import imapclient  # type: ignore

    since_uid = _load_cursor(label)
    messages = []

    with imapclient.IMAPClient(IMAP_HOST, port=IMAP_PORT, ssl=True) as client:
        client.login(user, password)
        client.select_folder(label, readonly=True)

        # Fetch UIDs greater than cursor
        if since_uid > 0:
            uids = client.search([b"UID", f"{since_uid + 1}:*".encode()])
        else:
            uids = client.search([b"ALL"])

        if not uids:
            return []

        # Fetch full RFC 822 body for each UID
        fetch_data = client.fetch(uids, [b"RFC822", b"UID"])
        max_uid = since_uid

        for uid_int, data in sorted(fetch_data.items()):
            raw = data.get(b"RFC822", b"")
            if not raw:
                continue
            msg = email.message_from_bytes(raw, policy=email.policy.compat32)
            d = _message_to_dict(msg, uid=int(uid_int), attachment_dir=attachment_dir)
            messages.append(d)
            if int(uid_int) > max_uid:
                max_uid = int(uid_int)

        if max_uid > since_uid:
            _save_cursor(label, max_uid)

    return messages


# ---------------------------------------------------------------------------
# Live OAuth mode (Gmail API, read-only gmail.readonly)
# ---------------------------------------------------------------------------

def _build_query() -> str:
    """
    Build the Gmail search query that scopes what the tool may read.

    Priority: env GMAIL_QUERY → from:(configured senders) → "" (ALL mail).
    No 'Expenses' label is required. When the allowlist is set it IS the privacy
    boundary; when it is empty, all mail is read (gmail.readonly grants this).
    """
    override = os.environ.get("GMAIL_QUERY", "").strip()
    if override:
        return override

    senders: set[str] = set()
    try:
        import yaml  # type: ignore

        with open(ACCOUNTS_PATH, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        g = cfg.get("gmail", {}) or {}
        for s in (g.get("alert_sender_allowlist") or []):
            s = str(s).strip()
            if s and "todo" not in s.lower():
                senders.add(s)
        for acct in (cfg.get("accounts") or []):
            ss = ((acct.get("statement_source") or {}) or {}).get("email_sender")
            if ss and "todo" not in str(ss).lower():
                senders.add(str(ss).strip())
            for s in (acct.get("alert_senders") or []):
                s = str(s).strip()
                if s and "todo" not in s.lower():
                    senders.add(s)
    except Exception:
        pass

    if senders:
        return "from:(" + " OR ".join(sorted(senders)) + ")"
    # No allowlist configured → read ALL mail. Narrow later via the allowlist or
    # GMAIL_QUERY; cap a first all-mail pull with GMAIL_MAX_MESSAGES if needed.
    return ""


def _fetch_oauth_messages(attachment_dir: Path) -> list[dict]:
    """
    Fetch via the Gmail API using OAuth read-only credentials.

    Lists message ids (scoped by _build_query + 'after:<cursor>'), fetches each as
    raw RFC822, and parses through the shared _message_to_dict so the output is
    identical to the other backends. Advances the cursor by max internalDate.
    Idempotent downstream (the content-addressed cache dedupes by Message-ID).
    """
    import base64

    from connectors import google_auth

    creds = google_auth.load_credentials(interactive=False)
    service = google_auth.build_gmail_service(creds)

    cursor_key = "oauth"
    since_epoch = _load_cursor(cursor_key)  # seconds since epoch
    query = _build_query()
    if since_epoch > 0:
        query = f"{query} after:{since_epoch}".strip()

    # Optional safety cap for a first all-mail pull (0 = unlimited).
    max_messages = int(os.environ.get("GMAIL_MAX_MESSAGES", "0") or "0")

    # List matching message ids (paginated)
    ids: list[str] = []
    page_token = None
    while True:
        resp = (
            service.users()
            .messages()
            .list(userId="me", q=query, pageToken=page_token, maxResults=100)
            .execute()
        )
        ids.extend(m["id"] for m in resp.get("messages", []))
        page_token = resp.get("nextPageToken")
        if not page_token or (max_messages and len(ids) >= max_messages):
            break
    if max_messages:
        ids = ids[:max_messages]

    messages: list[dict] = []
    max_internal = since_epoch
    for mid in ids:
        full = (
            service.users()
            .messages()
            .get(userId="me", id=mid, format="raw")
            .execute()
        )
        raw = base64.urlsafe_b64decode(full["raw"].encode("ASCII"))
        internal = int(full.get("internalDate", "0")) // 1000  # ms → s
        msg = email.message_from_bytes(raw, policy=email.policy.compat32)
        d = _message_to_dict(msg, uid=internal, attachment_dir=attachment_dir)
        messages.append(d)
        if internal > max_internal:
            max_internal = internal

    if max_internal > since_epoch:
        _save_cursor(cursor_key, max_internal)
    return messages


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _auth_mode() -> str:
    """Return the active backend: 'fixture' | 'oauth' | 'imap'."""
    if os.environ.get("EXPENSE_FIXTURE_MODE", "").strip() == "1":
        return "fixture"
    forced = os.environ.get("GMAIL_AUTH_MODE", "").strip().lower()
    if forced in ("fixture", "oauth", "imap"):
        return forced
    # auto-detect: prefer OAuth (server-enforced read-only) if a client secret exists
    try:
        from connectors import google_auth

        if google_auth.oauth_configured():
            return "oauth"
    except Exception:
        pass
    if os.environ.get("GMAIL_USER", "").strip() and os.environ.get("GMAIL_APP_PASSWORD", "").strip():
        return "imap"
    return "fixture"


def is_fixture_mode() -> bool:
    """Return True if running in fixture/offline mode (no network/credentials)."""
    return _auth_mode() == "fixture"


def fetch_messages(
    label: str = DEFAULT_LABEL,
    attachment_dir: Optional[Path] = None,
) -> list[dict]:
    """
    Fetch normalized email message dicts.

    Backend is auto-selected (override with GMAIL_AUTH_MODE):
      - fixture: reads .eml files from tests/fixtures/emails/.
      - oauth:   Gmail API with read-only gmail.readonly token (preferred).
      - imap:    IMAP + App Password (fallback).

    Each message dict:
      {message_id, uid, date_iso, from_addr, subject, body_text, body_html,
       attachments: [{filename, content_type, bytes_path}]}
    """
    if attachment_dir is None:
        attachment_dir = PROJECT_ROOT / "data" / "raw" / "attachments"

    mode = _auth_mode()
    if mode == "fixture":
        return _fetch_fixture_messages(attachment_dir)
    if mode == "oauth":
        return _fetch_oauth_messages(attachment_dir)

    user = os.environ.get("GMAIL_USER", "").strip()
    pw = os.environ.get("GMAIL_APP_PASSWORD", "").strip()
    return _fetch_live_messages(user, pw, label, attachment_dir)
