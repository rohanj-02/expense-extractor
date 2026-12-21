"""
core/commit.py — Phase 3 commit.

Flushes APPROVED staged rows into the run's DB working copy AND exports a final
CSV import file for Money Manager. Both outputs are produced (locked decision #2).

Hard safety guarantees:
  - Writes ONLY to `<run>/staged.mmbak` (the copy made by `core.stage`). It refuses
    to open anything under data/ that looks like the original backup.
  - Inserts by CLONING an existing ZINOUTCOME row of the same ZDO_TYPE and overriding
    only the transaction fields — robust against the 53-column Core Data layout.
  - Maintains Core Data's `Z_PRIMARYKEY.Z_MAX` for entity InOutCome (11): each insert
    takes the next Z_PK and the max is bumped at the end. Without this MM could assign
    a colliding PK → corruption.
  - Dedups on ZUID: a row whose ZUID already exists in the copy is skipped.
  - Only rows the human marked `approved` are committed. `pending`/`rejected` are not.

Transfers are written as MM's NATIVE DOUBLE-ENTRY — two ZINOUTCOME rows per transfer:
an out-leg (ZDO_TYPE=3) on the source and an in-leg (ZDO_TYPE=4) on the destination,
sharing one ZTXUIDTRANS, with mirrored ZASSETUID/ZTOASSETUID, ZUIDs `<base>_<date>_3`
and `<base>_<date>_4`, and no category (MM keys transfers off the accounts). This needs
a known destination (autopay→card / broker→General-Investment resolve one); a transfer
with an unknown destination is left for sign-off rather than written half-formed.

Reads `<run>/decisions.json` if present (written by the review UI):
    { "<zuid>": {"decision": "approved"|"rejected", "category": "...", "category_uid": "..."} }
Decisions override the staged record's prediction (the human's final say).
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
import sqlite3
import sys
import time
import uuid
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).parent.parent
CORE_EPOCH = 978307200  # Core Data → unix offset
ZINOUTCOME_ENT = 11     # Z_ENT for InOutCome (from Z_PRIMARYKEY)


def _iso_to_core(date_iso: str) -> int:
    """YYYY-MM-DD → Core Data timestamp (noon, to avoid TZ/day-boundary drift)."""
    d = _dt.date.fromisoformat(date_iso)
    dt = _dt.datetime(d.year, d.month, d.day, 12, 0, 0)
    return int(dt.timestamp()) - CORE_EPOCH


def _deterministic_uuid(seed: str) -> str:
    """A stable upper-case UUID derived from `seed`, so a re-commit produces the SAME
    ZTXUIDTRANS for a given transfer (determinism — docs/design.md, Determinism). uuid5 is a namespaced
    hash, matching MM's upper-case UUID style."""
    return str(uuid.uuid5(uuid.NAMESPACE_OID, seed)).upper()


def _load_decisions(run_dir: Path) -> dict:
    path = run_dir / "decisions.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _resolve_account_uid(rec: dict, account_map: dict) -> Optional[str]:
    """Resolve a row's account to a ZASSETUID. Best-effort."""
    if rec.get("account_uid"):
        return rec["account_uid"]
    label = (rec.get("account") or "").strip().lower()
    return account_map.get(label)


def run_commit(
    run_dir: Path,
    account_map: Optional[dict] = None,
    export_only: bool = False,
) -> dict:
    """Commit approved rows. Returns a summary dict."""
    if account_map is None:
        # Default to the registry in accounts.yaml so label-only rows still resolve.
        try:
            from core.accounts import account_map as _load_account_map
            account_map = _load_account_map()
        except Exception:
            account_map = {}
    staged_path = run_dir / "staged.jsonl"
    if not staged_path.exists():
        print(f"ERROR: {staged_path} not found. Run 'make stage' first.", file=sys.stderr)
        return {"committed": 0}

    staged = [json.loads(l) for l in staged_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    decisions = _load_decisions(run_dir)

    # Apply human decisions (override prediction). Default: only explicitly-approved commit.
    approved: list[dict] = []
    for r in staged:
        d = decisions.get(r["zuid"], {})
        decision = d.get("decision", r.get("decision", "pending"))
        if decision != "approved":
            continue
        if d.get("category"):
            r["final_category"] = d["category"]
        if d.get("category_uid"):
            r["final_category_uid"] = d["category_uid"]
        approved.append(r)

    # ----- 1) Export final CSV import file (always; safe path into MM) -----
    stamp = _dt.datetime.now().strftime("%Y%m%d")
    csv_path = run_dir / f"mm_import_{stamp}.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        # Money Manager import columns (Realbyte): adjust headers to your import template.
        w.writerow(["Date", "Account", "Category", "Note", "Amount", "Income/Expense", "Currency"])
        for r in approved:
            io = "Income" if r.get("type") == "income" else (
                "Transfer" if "transfer" in (r.get("type") or "") else "Expense")
            w.writerow([r["date_iso"], r.get("account", ""), r.get("final_category", ""),
                        r.get("descriptor", ""), f'{r["amount"]:.2f}', io, r.get("currency", "INR")])

    if export_only:
        return {"committed": 0, "approved": len(approved), "csv": str(csv_path), "db_inserted": 0}

    # ----- 2) Insert approved rows into the DB working copy -----
    staged_db = run_dir / "staged.mmbak"
    if not staged_db.exists():
        print(f"ERROR: {staged_db} not found (run 'make stage'). CSV exported, DB skipped.", file=sys.stderr)
        return {"committed": 0, "approved": len(approved), "csv": str(csv_path), "db_inserted": 0}
    # Safety: never operate on the original backup.
    if staged_db.resolve().parent == (PROJECT_ROOT / "data").resolve():
        raise RuntimeError("Refusing to write: target looks like the original .mmbak, not a run copy.")

    con = sqlite3.connect(staged_db)
    inserted = 0
    transfers = 0
    skipped_dup = 0
    skipped_incomplete = 0
    try:
        cols = [r[1] for r in con.execute("PRAGMA table_info(ZINOUTCOME)")]
        existing = {r[0] for r in con.execute("SELECT ZUID FROM ZINOUTCOME WHERE ZUID IS NOT NULL")}
        z_max_row = con.execute(
            "SELECT Z_MAX FROM Z_PRIMARYKEY WHERE Z_ENT=?", (ZINOUTCOME_ENT,)
        ).fetchone()
        z_max = int(z_max_row[0]) if z_max_row else int(
            con.execute("SELECT COALESCE(MAX(Z_PK),0) FROM ZINOUTCOME").fetchone()[0])

        # Cache one template row per ZDO_TYPE
        templates: dict[str, dict] = {}

        def template_for(zdo: str) -> Optional[dict]:
            if zdo not in templates:
                row = con.execute(
                    "SELECT * FROM ZINOUTCOME WHERE ZDO_TYPE=? AND ZISDEL=0 LIMIT 1", (zdo,)
                ).fetchone()
                templates[zdo] = dict(zip(cols, row)) if row else None
            return templates[zdo]

        _insert_sql = (f"INSERT INTO ZINOUTCOME ({','.join(cols)}) "
                       f"VALUES ({','.join('?' for _ in cols)})")

        def insert_row(row_vals: dict) -> None:
            con.execute(_insert_sql, [row_vals.get(c) for c in cols])

        now_ms = int(time.time() * 1000)
        for r in approved:
            zuid = r["zuid"]
            date_iso = r.get("date_iso")
            amt = float(r["amount"]) if r.get("amount") is not None else None
            source_uid = _resolve_account_uid(r, account_map)

            # --- Transfer → MM double-entry: write BOTH legs (out=3, in=4) ---
            # One transfer = two rows sharing a ZTXUIDTRANS, mirrored ZASSETUID/
            # ZTOASSETUID, ZUIDs <base>_<date>_3 / _4, no category. Requires a known
            # destination; an unknown-dest transfer is left for sign-off.
            if r.get("is_transfer"):
                dest_uid = r.get("dest_account_uid")
                if (not source_uid or not dest_uid or not date_iso
                        or amt is None or source_uid == dest_uid):
                    skipped_incomplete += 1
                    continue
                out_zuid = f"{zuid}_{date_iso}_3"
                in_zuid = f"{zuid}_{date_iso}_4"
                if out_zuid in existing or in_zuid in existing:
                    skipped_dup += 1
                    continue
                t_out = template_for("3") or template_for("1")
                t_in = template_for("4") or t_out
                if t_out is None or t_in is None:
                    skipped_incomplete += 1
                    continue
                ztx = _deterministic_uuid(zuid)
                core_ts = _iso_to_core(date_iso)
                cat_uid = r.get("final_category_uid") or ""  # transfers are normally uncategorized
                for leg_zuid, tmpl, zdo, a_uid, to_uid in (
                    (out_zuid, t_out, "3", source_uid, dest_uid),
                    (in_zuid, t_in, "4", dest_uid, source_uid),
                ):
                    z_max += 1
                    row = dict(tmpl)
                    row.update({
                        "Z_PK": z_max,
                        "ZUID": leg_zuid,
                        "ZDATE": core_ts,
                        "ZTXDATESTR": date_iso,
                        "ZAMOUNT": amt,
                        "ZAMOUNTACCOUNT": amt,
                        "ZAMOUNTSUB": amt,
                        "ZCONTENT": r.get("descriptor", ""),
                        "ZASSETUID": a_uid,
                        "ZTOASSETUID": to_uid,
                        "ZCATEGORYUID": cat_uid,
                        "ZTXUIDTRANS": ztx,
                        "ZDO_TYPE": zdo,
                        "ZUTIME": now_ms,
                        "ZISDEL": 0,
                        "ZISSYNCED": 0,
                    })
                    insert_row(row)
                    existing.add(leg_zuid)
                inserted += 2
                transfers += 1
                continue

            # --- Expense / income → single row (requires a category) ---
            if zuid in existing:
                skipped_dup += 1
                continue
            cat_uid = r.get("final_category_uid")
            if not cat_uid or not source_uid or not date_iso:
                skipped_incomplete += 1
                continue
            zdo = r.get("zdo_type", "1")
            tmpl = template_for(zdo) or template_for("1")
            if tmpl is None:
                skipped_incomplete += 1
                continue

            z_max += 1
            row = dict(tmpl)
            core_ts = _iso_to_core(date_iso)
            row.update({
                "Z_PK": z_max,
                "ZUID": zuid,
                "ZDATE": core_ts,
                "ZTXDATESTR": date_iso,
                "ZAMOUNT": amt,
                "ZAMOUNTACCOUNT": amt,
                "ZAMOUNTSUB": amt,
                "ZCONTENT": r.get("descriptor", ""),
                "ZASSETUID": source_uid,
                "ZCATEGORYUID": cat_uid,
                "ZDO_TYPE": zdo,
                "ZUTIME": now_ms,
                "ZISDEL": 0,
                "ZISSYNCED": 0,
            })
            insert_row(row)
            existing.add(zuid)
            inserted += 1

        # Maintain Core Data PK bookkeeping
        con.execute("UPDATE Z_PRIMARYKEY SET Z_MAX=? WHERE Z_ENT=?", (z_max, ZINOUTCOME_ENT))
        con.commit()
    finally:
        con.close()

    return {
        "committed": inserted,
        "approved": len(approved),
        "db_inserted": inserted,
        "transfers": transfers,
        "skipped_duplicate": skipped_dup,
        "skipped_incomplete": skipped_incomplete,
        "csv": str(csv_path),
        "db": str(staged_db),
    }


def _latest_run() -> Optional[Path]:
    runs = sorted((PROJECT_ROOT / "data" / "runs").glob("*/"), reverse=True)
    return Path(runs[0]) if runs else None


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Phase 3 commit")
    ap.add_argument("--run", default=None, help="Run dir name (default: latest)")
    ap.add_argument("--export-only", action="store_true", help="Only write the CSV import file")
    args = ap.parse_args()

    run_dir = (PROJECT_ROOT / "data" / "runs" / args.run) if args.run else _latest_run()
    if run_dir is None:
        print("ERROR: no run dir.", file=sys.stderr)
        sys.exit(1)

    print(f"==> Committing approved rows: {run_dir}")
    s = run_commit(run_dir, export_only=args.export_only)
    print(f"    approved      : {s.get('approved',0)}")
    print(f"    db inserted   : {s.get('db_inserted',0)}  (transfers={s.get('transfers',0)}×2legs "
          f"dup={s.get('skipped_duplicate',0)} incomplete={s.get('skipped_incomplete',0)})")
    print(f"    CSV import    : {s.get('csv','')}")
    if s.get("db"):
        print(f"    DB copy       : {s['db']}")
