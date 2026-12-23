#!/usr/bin/env python3
"""
scripts/check_private_data.py — Pre-commit privacy guard. Exit 1 if any given file
looks like personal financial data or a secret. Prints the rule and the file, never
the matched value.

Blocks: anything under data/ (history, memories, runs), data file types
(.mmbak/.db/.sqlite/.pdf/.xlsx/.mbox/.eml/.csv), .env files, OAuth tokens/credentials, secrets.yaml, private keys, API keys and tokens, 13–19 digit
card-like numbers, masked card numbers with real leading digits, Indian PAN and mobile
numbers, UPI IDs, and personal-provider email addresses.
Allows: synthetic fixtures whose sha256 is listed in tests/fixtures/SYNTHETIC_MANIFEST.txt,
.env.example, placeholders (user@example.com, card tail 0000, 9000000000).

    python scripts/check_private_data.py $(git ls-files)
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "tests" / "fixtures" / "SYNTHETIC_MANIFEST.txt"

BLOCKED_SUFFIXES = {".mmbak", ".db", ".sqlite", ".sqlite3", ".pdf", ".xlsx", ".xls", ".mbox",
                    ".eml", ".csv", ".pem", ".key", ".p12"}
BLOCKED_NAMES = {"token.json", "credentials.json", "secrets.yaml", ".env"}
PLACEHOLDER_EMAILS = re.compile(r"^(your|you|user|someone|test|me|name|example)@", re.I)

CONTENT_RULES: list[tuple[str, re.Pattern]] = [
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("Google API key", re.compile(r"AIza[0-9A-Za-z_\-]{35}")),
    ("OAuth client secret", re.compile(r"GOCSPX-[A-Za-z0-9_\-]{10,}")),
    ("OAuth token", re.compile(r"\bya29\.[A-Za-z0-9_\-]{20,}|\b1//0[A-Za-z0-9_\-]{20,}")),
    ("API token", re.compile(r"\b(?:sk-[A-Za-z0-9_\-]{20,}|gh[pousr]_[A-Za-z0-9]{30,})")),
    ("card-like number", re.compile(r"(?<![\d.])\d{13,19}(?![\d.])")),
    ("masked card number", re.compile(r"(?<![\d])(?!0+X)\d{4,9}X{4,}\d{2,4}")),
    ("PAN-like id", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("mobile number", re.compile(r"(?<!\d)(?!9000000000)[6-9]\d{9}(?!\d)")),
    ("UPI id", re.compile(r"\b(?!9000000000|payee)[a-z0-9.\-_]{3,}@(?:ok[a-z]+|ybl|ibl|axl|paytm|apl|upi)\b", re.I)),
]
EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@(?:gmail|googlemail|yahoo|outlook|hotmail|icloud|proton)\.[a-z.]+", re.I)


def load_manifest() -> set[str]:
    if not MANIFEST.exists():
        return set()
    return {line.split()[0] for line in MANIFEST.read_text().splitlines()
            if line.strip() and not line.startswith("#")}


def scan_file(path: Path, manifest: set[str]) -> list[str]:
    """Return findings for one file (rule names only, never values)."""
    if not path.is_file():
        return []
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() in manifest:
        return []
    name = path.name.lower()
    findings = []
    if (ROOT / "data") in path.resolve().parents:
        findings.append("file under data/, which is built from your own expenses")
    if name in BLOCKED_NAMES or (name.startswith(".env") and name != ".env.example"):
        findings.append("secrets file")
    if path.suffix.lower() in BLOCKED_SUFFIXES:
        findings.append(f"data file type {path.suffix.lower()} (not in the synthetic manifest)")
    if b"\x00" in data[:8192]:
        return findings
    text = data.decode("utf-8", errors="replace")
    text = re.sub(r"\b[0-9a-f]{32,}\b", "", text)  # drop sha256/sha1 hashes (lock files, manifest)
    for label, rx in CONTENT_RULES:
        if rx.search(text):
            findings.append(label)
    if any(not PLACEHOLDER_EMAILS.match(m.group(0)) for m in EMAIL.finditer(text)):
        findings.append("personal email address")
    return findings


def main(argv: list[str]) -> int:
    manifest = load_manifest()
    bad = 0
    for arg in argv:
        if Path(arg).name == "check_private_data.py":
            continue  # this file contains the patterns themselves
        for f in scan_file(Path(arg), manifest):
            print(f"BLOCKED {arg}: {f}")
            bad += 1
    if bad:
        print(f"{bad} finding(s). Move real data out of the repo, or regenerate synthetic fixtures "
              "with `python -m demo.synth`.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
