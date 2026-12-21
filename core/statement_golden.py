"""
core/statement_golden.py — Production-faithful golden built from statement↔MM pairs.

WHY THIS EXISTS (the problem it fixes)
--------------------------------------
The existing golden (core/golden.py) uses MM `ZCONTENT` — the HAND-TYPED note in the
expense app — as the descriptor. But that note is often BLANK (people pick a category
and skip the note) and never resembles the cryptic line that production input
actually carries. Production input is the BANK STATEMENT descriptor
("RAZ*CAFE MERIDIAN", "UPI-QUICKBITE-MKTPLACE", "POS 4411 GREENLEAF MART"). Scoring the categorizer on
`ZCONTENT` is therefore "backwards" — it grades text the model will never see.

This module builds an alternative, PRODUCTION-FAITHFUL golden of
`(bank_descriptor, MM_category)` pairs by:

  1. Parsing every PDF statement for the chosen year (decrypt → resolve account → parse rows).
  2. Loading that year's MM `ZINOUTCOME` rows (read-only) with their leaf+parent category.
  3. Matching each statement txn to a UNIQUE confident MM row
     (whole-rupee amount equality, ±3-day date window, same account).
  4. Emitting one golden record per confident match, with the BANK descriptor as
     `descriptor` and the MM category as the LABEL.

The split, canonicalization, and holdout-blindness rules are IDENTICAL to the
existing golden: we reuse `core.golden._is_holdout` and `core.golden._canonicalize`,
so a given MM ZUID always lands on the SAME side (train vs holdout) as it does in the
existing track — no cross-contamination.

Writes:
  data/golden/statement_train.jsonl   (bank-descriptor training rows, train side)
  eval/statement_holdout.jsonl         (the ONE eval set — production-faithful)
  data/golden/combined_train.jsonl     (MM-history notes ∪ bank descriptors — the
                                        combined training corpus the categorizer learns
                                        from; built by build_combined_train()).
The combined corpus feeds the categorizer's memory/kNN via `make memory`. The `.mmbak`
is opened read-only only.

EVAL INTEGRITY (docs/design.md, Eval integrity)
--------------------------------------
- The MM category is the LABEL ONLY. It is never fed to the categorizer/normalizer.
- The statement memory derives from `statement_train` ONLY; the eval runs blind on
  `statement_holdout`.
- Label canonicalization (`core.golden._canonicalize`, rules in
  config/label_canonicalization.yaml) is applied UNIFORMLY to every record BEFORE the split — never to the holdout alone.
- Account resolution uses `core.accounts.resolve_account` (statement title / own
  account number), NEVER card tails (card tails cross-reference between statements;
  see core/accounts.py docstring).

DETERMINISM (docs/design.md, Determinism)
--------------------------
- Source statement files are deduped by content sha1.
- Statement txns and MM rows are matched in a deterministic order; on any contention
  for a single MM ZUID the first by (date, amount, descriptor) wins.
- Output lines are sorted by (zuid) before writing.
- Same inputs → identical output, always.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

from core.accounts import load_accounts, resolve_account
from core.extract import _pdf_text_and_password, _sha1_of_file
from core.golden import _canonicalize, _is_holdout, _ts_to_iso, ZDO_TYPE_MAP
from core.golden import TRAIN_OUT as MM_TRAIN_OUT   # MM-history notes (train-side breadth)
from core.secrets import candidate_passwords

PROJECT_ROOT = Path(__file__).parent.parent
from core.mmdb import backup_path  # noqa: E402

DB_PATH = backup_path(PROJECT_ROOT / "data")

# Where to look for PDF statements.
STATEMENT_DIRS = [
    PROJECT_ROOT / "data" / "raw" / "attachments",
    PROJECT_ROOT / "data" / "sample_statements",
]

# Output files.
TRAIN_OUT = PROJECT_ROOT / "data" / "golden" / "statement_train.jsonl"
HOLDOUT_OUT = PROJECT_ROOT / "eval" / "statement_holdout.jsonl"
# The combined training corpus the live categorizer learns from = MM-history notes
# ∪ bank descriptors (both train-side ZUIDs → leakage-safe).
COMBINED_OUT = PROJECT_ROOT / "data" / "golden" / "combined_train.jsonl"

# Restrict the golden to one calendar year ("2025"); empty = every year.
YEAR = os.environ.get("GOLDEN_YEAR", "")

# Matching tolerances.
DATE_WINDOW_DAYS = 3

# Accounts excluded from the EVAL/golden split (NOT from the live pipeline).
# Some accounts are mostly cryptic person-to-person UPI payments that neither the
# statement nor any email can resolve. Scoring them would measure noise, not the
# categorizer, so they are handled at human sign-off instead ("unknown, tag me").
# Mark such an account with `exclude_from_eval: true` in config/accounts.yaml. The
# account still flows through autopilot and sign-off as usual.
def eval_excluded_accounts(accounts: list[dict]) -> dict[str, str]:
    """{account_uid: name} for accounts marked `exclude_from_eval: true`."""
    return {str(a["uid"]): str(a.get("name", a["uid"]))
            for a in accounts if a.get("exclude_from_eval")}


# ---------------------------------------------------------------------------
# Whole-rupee amount equality (INR — paise ignored), mirrors transfer_link
# ---------------------------------------------------------------------------

def _whole_rupee_equal(a: float, b: float) -> bool:
    """Round each side to nearest rupee and compare (12345.00 ≈ 12344.80)."""
    try:
        return round(float(a)) == round(float(b))
    except (TypeError, ValueError):
        return False


def _date_delta(d1: str, d2: str) -> Optional[int]:
    """Absolute calendar-day distance between two ISO dates, or None if unparseable."""
    from datetime import date as _date
    try:
        return abs((_date.fromisoformat(d1) - _date.fromisoformat(d2)).days)
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# Statement parsing
# ---------------------------------------------------------------------------

def parse_year_statements(
    statement_dirs: Optional[list[Path]] = None,
    accounts: Optional[list[dict]] = None,
    year: str = YEAR,
    verbose: bool = False,
) -> list[dict]:
    """
    Parse every PDF statement under `statement_dirs`, keep only `year` rows.

    For each PDF (deduped by content sha1):
      - decrypt by trying candidate_passwords()
      - resolve_account(text); SKIP if no account resolves (non-statement docs)
      - parse with PdfStatementParser, attach account_uid
      - keep only rows whose post_date_iso is in `year`

    Parse/encryption errors are caught and skipped with a warning (never crash).

    Returns a deterministically-sorted list of statement-tx dicts, each with:
      {zuidkey, account, account_uid, post_date_iso, amount, currency, type,
       raw_descriptor, source_ref}
    plus `source_file` (the basename, for debugging only).
    """
    from connectors.statements.pdf_parser import PdfStatementParser

    if statement_dirs is None:
        statement_dirs = STATEMENT_DIRS
    if accounts is None:
        accounts = load_accounts()

    parser = PdfStatementParser()
    passwords = candidate_passwords()

    pdf_paths: list[Path] = []
    for d in statement_dirs:
        if not d.exists():
            continue
        for ext in ("*.pdf", "*.PDF"):
            pdf_paths.extend(d.rglob(ext))
    pdf_paths = sorted(set(pdf_paths))

    seen_sha: set[str] = set()
    out: list[dict] = []
    n_files_parsed = 0
    n_skipped_enc = 0
    n_skipped_noacct = 0

    for p in pdf_paths:
        try:
            sha = _sha1_of_file(p)
        except Exception:
            continue
        if sha in seen_sha:
            continue  # identical statement already parsed
        seen_sha.add(sha)

        try:
            text, password = _pdf_text_and_password(p, passwords)
        except Exception as exc:
            n_skipped_enc += 1
            if verbose:
                print(f"  [stmt-golden] SKIP (encrypted/no-pw): {p.name}: {exc}",
                      file=sys.stderr)
            continue

        try:
            acct = resolve_account(text, accounts)
        except Exception as exc:  # ambiguous → refuse, skip
            n_skipped_noacct += 1
            if verbose:
                print(f"  [stmt-golden] SKIP (ambiguous account): {p.name}: {exc}",
                      file=sys.stderr)
            continue

        if acct is None:
            # Non-statement doc (LOR/university PDF) or account with no statement_match.
            n_skipped_noacct += 1
            continue

        try:
            rows = parser.parse(p, account=str(acct["name"]),
                                source_ref=sha, password=password)
        except Exception as exc:
            if verbose:
                print(f"  [stmt-golden] SKIP (parse error): {p.name}: {exc}",
                      file=sys.stderr)
            continue

        n_files_parsed += 1
        for r in rows:
            if not r.post_date_iso.startswith(year):
                continue
            r.account_uid = str(acct["uid"])
            d = r.as_dict()
            d["source_file"] = p.name
            out.append(d)

    # Deterministic order. Disambiguate genuinely-identical rows so two identical
    # charges on one day don't collapse to one zuidkey (mirrors core/extract.py).
    out.sort(key=lambda r: (r.get("account_uid") or "", r.get("post_date_iso", ""),
                            r.get("amount", 0), r.get("raw_descriptor", ""),
                            r.get("source_ref", "")))
    seen_keys: dict[str, int] = {}
    for r in out:
        k = r.get("zuidkey", "")
        seen_keys[k] = seen_keys.get(k, 0) + 1
        if seen_keys[k] > 1:
            r["zuidkey"] = f'{k}_{r.get("post_date_iso", "")}_{seen_keys[k] - 1}'

    if verbose:
        print(f"  [stmt-golden] files parsed={n_files_parsed} "
              f"skipped_enc={n_skipped_enc} skipped_noacct={n_skipped_noacct} "
              f"{year}_txns={len(out)}", file=sys.stderr)

    return out


# ---------------------------------------------------------------------------
# MM rows
# ---------------------------------------------------------------------------

MM_QUERY = """
SELECT
    t.ZUID,
    t.ZASSETUID,
    t.ZAMOUNT,
    t.ZDATE,
    t.ZDO_TYPE,
    t.ZCONTENT,
    t.ZCURRENCY,
    t.ZCATEGORYUID,
    c.ZNAME  AS category_name,
    c.ZPUID  AS category_parent_uid,
    p.ZNAME  AS category_parent_name
FROM ZINOUTCOME t
LEFT JOIN ZCATEGORY c ON t.ZCATEGORYUID = c.ZUID
LEFT JOIN ZCATEGORY p ON c.ZPUID = p.ZUID
WHERE t.ZISDEL = 0
ORDER BY t.ZDATE, t.ZUID
"""


def load_mm_rows(db_path: Path = DB_PATH, year: str = YEAR) -> list[dict]:
    """
    Load MM ZINOUTCOME rows for `year` (read-only). Returns dicts with:
      {zuid, account_uid, amount, date_iso, type, type_name, content,
       currency, category_uid, category, category_parent}
    """
    if not db_path.exists():
        raise FileNotFoundError(f"MM backup not found at {db_path}")

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    raw = conn.execute(MM_QUERY).fetchall()
    conn.close()

    out: list[dict] = []
    for r in raw:
        zuid = r["ZUID"] or ""
        if not zuid:
            continue
        date_iso = _ts_to_iso(r["ZDATE"]) if r["ZDATE"] else ""
        if not date_iso.startswith(year):
            continue
        dtype = (r["ZDO_TYPE"] or "").strip()
        out.append({
            "zuid": zuid,
            "account_uid": (r["ZASSETUID"] or "").strip(),
            "amount": r["ZAMOUNT"] or 0.0,
            "date_iso": date_iso,
            "type": dtype,
            "type_name": ZDO_TYPE_MAP.get(dtype, "unknown"),
            "content": (r["ZCONTENT"] or "").strip(),
            "currency": (r["ZCURRENCY"] or "INR").strip(),
            "category_uid": (r["ZCATEGORYUID"] or "").strip() or None,
            "category": (r["category_name"] or "").strip() or None,
            "category_parent": (r["category_parent_name"] or "").strip() or None,
        })
    return out


# ---------------------------------------------------------------------------
# Matching statement txns ↔ MM rows
# ---------------------------------------------------------------------------

def match_statement_to_mm(
    statement_txs: list[dict],
    mm_rows: list[dict],
    date_window: int = DATE_WINDOW_DAYS,
    return_unmatched: bool = False,
):
    """
    Match each statement txn to a UNIQUE confident MM row.

    A statement txn matches an MM row when:
      - amounts equal at WHOLE-RUPEE granularity (paise ignored, INR), AND
      - |stmt_date - mm_date| <= date_window calendar days, AND
      - if the statement row has an account_uid, it equals the MM ZASSETUID.

    Confidence requires UNIQUENESS: if 0 or >1 MM rows match a statement txn, it is
    SKIPPED (ambiguous labels corrupt the golden). Each MM ZUID is used at most once;
    on contention, the deterministic-first statement txn (by date, amount, descriptor)
    keeps the MM row.

    Returns (golden_records, stats). Each golden record carries the BANK descriptor as
    `descriptor` and the MM category as the LABEL. The category is canonicalized
    (Zepto/Blinkit Groceries→leaf) here, BEFORE the split (docs/design.md, Eval integrity).
    """
    # Deterministic processing order for statement txns.
    txs = sorted(
        statement_txs,
        key=lambda t: (t.get("post_date_iso", ""), round(float(t.get("amount", 0))),
                       t.get("raw_descriptor", ""), t.get("zuidkey", "")),
    )

    used_zuids: set[str] = set()
    golden: list[dict] = []
    unmatched_txns: list[dict] = []   # in statements but NOT in MM → backfill candidates

    n_unmatched = 0
    n_ambiguous = 0
    n_matched = 0

    for tx in txs:
        amount = tx.get("amount", 0)
        sdate = tx.get("post_date_iso", "")
        sacct = (tx.get("account_uid") or "").strip()

        candidates: list[dict] = []
        for m in mm_rows:
            if m["zuid"] in used_zuids:
                continue
            if not _whole_rupee_equal(amount, m["amount"]):
                continue
            delta = _date_delta(sdate, m["date_iso"])
            if delta is None or delta > date_window:
                continue
            if sacct and m["account_uid"] and sacct != m["account_uid"]:
                continue
            candidates.append(m)

        if len(candidates) == 0:
            n_unmatched += 1
            unmatched_txns.append(tx)
            continue
        if len(candidates) > 1:
            n_ambiguous += 1
            continue

        m = candidates[0]
        used_zuids.add(m["zuid"])
        n_matched += 1

        record = {
            "zuid": m["zuid"],
            "descriptor": (tx.get("raw_descriptor") or "").strip(),
            "memo": "",
            "amount": tx.get("amount", 0.0),
            "currency": (tx.get("currency") or m["currency"] or "INR"),
            "date_iso": m["date_iso"],
            "account_uid": m["account_uid"],
            "type": m["type"],
            "type_name": m["type_name"],
            "category": m["category"],
            "category_uid": m["category_uid"],
            "category_parent": m["category_parent"],
        }
        # Canonicalize ground-truth labels UNIFORMLY before the split (§8.2).
        _canonicalize(record)
        golden.append(record)

    stats = {
        "statement_txns": len(statement_txs),
        "matched": n_matched,
        "unmatched": n_unmatched,
        "ambiguous_skipped": n_ambiguous,
    }
    if return_unmatched:
        return golden, stats, unmatched_txns
    return golden, stats


# ---------------------------------------------------------------------------
# Split + write
# ---------------------------------------------------------------------------

def split_golden(golden: list[dict]) -> tuple[list[dict], list[dict]]:
    """
    Split golden records into (train, holdout) using the EXACT existing rule
    `core.golden._is_holdout(MM ZUID)` (sha1 mod 100 < 20 → holdout). A given MM ZUID
    therefore lands on the SAME side as the existing golden track (no leakage).
    """
    train, holdout = [], []
    for rec in golden:
        if _is_holdout(rec["zuid"]):
            holdout.append(rec)
        else:
            train.append(rec)
    return train, holdout


def _write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Deterministic line order, sorted by zuid.
    ordered = sorted(records, key=lambda r: r.get("zuid", ""))
    with open(path, "w", encoding="utf-8") as f:
        for rec in ordered:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Combined training corpus (MM-history notes ∪ bank descriptors)
# ---------------------------------------------------------------------------

def build_combined_train(
    mm_train: Path = MM_TRAIN_OUT,
    stmt_train: Path = TRAIN_OUT,
    out_path: Path = COMBINED_OUT,
) -> int:
    """
    Write the COMBINED training corpus = MM-history notes (mm_train) ∪ bank statement
    descriptors (stmt_train).

    Both sources are TRAIN-side ZUIDs only (disjoint from the statement holdout by the
    identical sha1 split), so the union is leakage-safe. Feeding both gives the
    categorizer production-faithful bank lines AND the breadth of the full MM answer
    key. A matched ZUID legitimately contributes BOTH representations (its note and its
    bank line) — that augmentation is intended, not a dedup bug.

    Deterministic: records sorted by (zuid, descriptor). Returns the count written.
    """
    records: list[dict] = []
    for src in (mm_train, stmt_train):
        if src.exists():
            with open(src, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
    records.sort(key=lambda r: (r.get("zuid", ""), r.get("descriptor", "")))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(records)


# ---------------------------------------------------------------------------
# Top-level build
# ---------------------------------------------------------------------------

def build_statement_golden(
    db_path: Path = DB_PATH,
    statement_dirs: Optional[list[Path]] = None,
    year: str = YEAR,
    write: bool = True,
    verbose: bool = True,
) -> dict:
    """
    End-to-end: parse statements → load MM → match → split → write + build memory.

    Returns a dict of counts/paths (the build report).
    """
    accounts = load_accounts()
    statement_txs = parse_year_statements(statement_dirs, accounts, year, verbose=verbose)
    mm_rows = load_mm_rows(db_path, year)

    # Keep EVAL-excluded accounts OUT of the golden/holdout split. They are handled
    # manually at sign-off, not scored — see eval_excluded_accounts().
    excluded = eval_excluded_accounts(accounts)
    n_before = len(statement_txs)
    statement_txs = [
        t for t in statement_txs
        if (t.get("account_uid") or "") not in excluded
    ]
    n_excluded = n_before - len(statement_txs)
    if verbose and n_excluded:
        names = ", ".join(sorted(excluded.values()))
        print(f"  [stmt-golden] excluded {n_excluded} txn(s) from eval-only accounts "
              f"({names}) — handled manually at sign-off", file=sys.stderr)

    golden, match_stats = match_statement_to_mm(statement_txs, mm_rows)
    train, holdout = split_golden(golden)

    # Per-account parsed breakdown (for the report).
    from core.accounts import uid_to_name
    u2n = uid_to_name(accounts)
    per_account: dict[str, int] = defaultdict(int)
    for tx in statement_txs:
        name = u2n.get((tx.get("account_uid") or ""), tx.get("account") or "?")
        per_account[name] += 1

    report = {
        "year": year,
        "statement_txns_parsed": len(statement_txs),
        "per_account_parsed": dict(sorted(per_account.items())),
        "mm_rows_year": len(mm_rows),
        **match_stats,
        "golden_total": len(golden),
        "train": len(train),
        "holdout": len(holdout),
    }

    if write:
        _write_jsonl(train, TRAIN_OUT)
        _write_jsonl(holdout, HOLDOUT_OUT)
        # The live model trains on the COMBINED corpus (MM notes ∪ bank descriptors);
        # `make memory` builds memory/merchant-memory from it. (statement_memory.json is
        # no longer produced — combined memory supersedes it.)
        combined_n = build_combined_train()
        report["combined_train"] = combined_n
        report["train_path"] = str(TRAIN_OUT)
        report["holdout_path"] = str(HOLDOUT_OUT)
        report["combined_path"] = str(COMBINED_OUT)

    return report


if __name__ == "__main__":
    print("Building statement-track golden from statements + MM (read-only) ...")
    rep = build_statement_golden(verbose=True)
    print("\nDone.")
    print(f"  Statement txns parsed      : {rep['statement_txns_parsed']}")
    for name, n in rep["per_account_parsed"].items():
        print(f"      {name}: {n}")
    print(f"  MM rows in range           : {rep['mm_rows_year']}")
    print(f"  Confidently matched        : {rep['matched']}")
    print(f"  Unmatched (0 MM rows)      : {rep['unmatched']}")
    print(f"  Ambiguous (>1 MM rows)     : {rep['ambiguous_skipped']}")
    print(f"  Golden total               : {rep['golden_total']}")
    print(f"  Train / Holdout            : {rep['train']} / {rep['holdout']}")
    print(f"  Combined train rows        : {rep.get('combined_train')}  (MM notes ∪ bank lines)")
    print(f"  Written:")
    print(f"    {rep.get('train_path')}")
    print(f"    {rep.get('holdout_path')}")
    print(f"    {rep.get('combined_path')}")
