#!/usr/bin/env python3
"""
introspect_mm.py — Opens the Money Manager .mmbak file read-only,
verifies schema facts, and writes config/mm_schema.json.

Run: python scripts/introspect_mm.py
"""

import sqlite3
import json
import datetime
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from core.mmdb import backup_path  # noqa: E402

DB_PATH = backup_path(PROJECT_ROOT / "data")
OUT_PATH = PROJECT_ROOT / "config" / "mm_schema.json"

EPOCH_OFFSET = 978307200  # seconds between 2001-01-01 and 1970-01-01 (Core Data epoch)


def open_db(path: Path):
    uri = f"file:{path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def get_table_schema(conn, table: str) -> list[dict]:
    cursor = conn.execute(f"PRAGMA table_info({table})")
    return [{"cid": r["cid"], "name": r["name"], "type": r["type"]} for r in cursor]


def get_zasset_list(conn) -> list[dict]:
    cursor = conn.execute(
        "SELECT ZUID, ZNICNAME, ZCARD_ACCOUNT_NAME, ZTYPE, ZORDER "
        "FROM ZASSET WHERE ZISDEL=0 ORDER BY ZORDER"
    )
    rows = []
    for r in cursor:
        name = r["ZNICNAME"] or r["ZCARD_ACCOUNT_NAME"] or ""
        rows.append(
            {
                "uid": r["ZUID"],
                "name": name.strip(),
                "nicname": r["ZNICNAME"],
                "card_account_name": r["ZCARD_ACCOUNT_NAME"],
                "type": r["ZTYPE"],
            }
        )
    return rows


def get_category_tree(conn) -> dict:
    """Return flat list + nested tree of ZCATEGORY."""
    cursor = conn.execute(
        "SELECT ZUID, ZNAME, ZPUID, ZDOTYPE, ZISDEL FROM ZCATEGORY WHERE ZISDEL=0"
    )
    cats = [dict(r) for r in cursor]
    flat = []
    by_uid = {}
    for c in cats:
        entry = {
            "uid": c["ZUID"],
            "name": c["ZNAME"],
            "parent_uid": c["ZPUID"],
            "dotype": c["ZDOTYPE"],  # 1=expense, 0=income
        }
        flat.append(entry)
        by_uid[c["ZUID"]] = entry

    # Build tree
    roots = []
    children_by_parent: dict[str, list] = {}
    for e in flat:
        p = e["parent_uid"]
        if not p:
            roots.append(e)
        else:
            children_by_parent.setdefault(p, []).append(e)

    def attach_children(node):
        kids = children_by_parent.get(node["uid"], [])
        if kids:
            node["children"] = sorted(
                [attach_children(k) for k in kids], key=lambda x: x["name"]
            )
        return node

    tree = sorted(
        [attach_children(r) for r in roots], key=lambda x: x["name"]
    )
    return {"flat": flat, "tree": tree}


def get_stats(conn) -> dict:
    cur = conn.execute("SELECT COUNT(*) FROM ZINOUTCOME WHERE ZISDEL=0")
    total = cur.fetchone()[0]

    cur = conn.execute(
        "SELECT MIN(ZDATE), MAX(ZDATE) FROM ZINOUTCOME WHERE ZISDEL=0"
    )
    min_ts, max_ts = cur.fetchone()
    date_min = datetime.datetime.fromtimestamp(min_ts + EPOCH_OFFSET, datetime.timezone.utc).date().isoformat()
    date_max = datetime.datetime.fromtimestamp(max_ts + EPOCH_OFFSET, datetime.timezone.utc).date().isoformat()

    cur = conn.execute(
        "SELECT ZDO_TYPE, COUNT(*) FROM ZINOUTCOME WHERE ZISDEL=0 GROUP BY ZDO_TYPE ORDER BY ZDO_TYPE"
    )
    zdo_counts = {r[0]: r[1] for r in cur}

    cur = conn.execute("SELECT COUNT(*) FROM ZCATEGORY WHERE ZISDEL=0")
    cat_count = cur.fetchone()[0]

    cur = conn.execute("SELECT COUNT(*) FROM ZASSET WHERE ZISDEL=0")
    asset_count = cur.fetchone()[0]

    # Verify ZCATEGORY_NAME is always blank (denormalized field is unreliable)
    cur = conn.execute(
        "SELECT COUNT(*) FROM ZINOUTCOME "
        "WHERE ZISDEL=0 AND (ZCATEGORY_NAME IS NOT NULL AND ZCATEGORY_NAME != '')"
    )
    nonempty_cat_name = cur.fetchone()[0]

    return {
        "zinoutcome_non_deleted_rows": total,
        "date_range": {"min": date_min, "max": date_max},
        "zdo_type_counts": zdo_counts,
        "zcategory_non_deleted_rows": cat_count,
        "zasset_non_deleted_rows": asset_count,
        "zcategory_name_denorm_nonempty_count": nonempty_cat_name,
        "zcategory_name_denorm_trustworthy": nonempty_cat_name == 0,
    }


def main():
    if not DB_PATH.exists():
        print(f"ERROR: DB not found at {DB_PATH}", file=sys.stderr)
        sys.exit(1)

    print(f"Opening {DB_PATH} read-only...")
    conn = open_db(DB_PATH)

    print("Reading schema...")
    zinoutcome_schema = get_table_schema(conn, "ZINOUTCOME")
    zcategory_schema = get_table_schema(conn, "ZCATEGORY")
    zasset_schema = get_table_schema(conn, "ZASSET")

    print("Reading ZASSET list...")
    accounts = get_zasset_list(conn)

    print("Reading ZCATEGORY hierarchy...")
    categories = get_category_tree(conn)

    print("Computing stats...")
    stats = get_stats(conn)
    conn.close()

    schema = {
        "_meta": {
            "generated_by": "scripts/introspect_mm.py",
            "source_db": str(DB_PATH.name),
            "description": (
                "Verified column mapping and reference data for the Money Manager "
                "Core Data SQLite backup. Do not edit by hand; regenerate with "
                "'make introspect'."
            ),
        },
        "epoch_offset": {
            "value": EPOCH_OFFSET,
            "description": (
                "Add this to ZDATE (Core Data timestamp, seconds since 2001-01-01) "
                "to get a Unix epoch timestamp (seconds since 1970-01-01)."
            ),
            "formula": "unix_ts = ZDATE + 978307200",
        },
        "zdo_type_map": {
            "0": "income",
            "1": "expense",
            "3": "transfer_out",
            "4": "transfer_in",
            "description": (
                "ZDO_TYPE values in ZINOUTCOME. "
                "Transfer pairs (3+4) share ZTXUIDTRANS to link the two legs."
            ),
        },
        "zuid_format": {
            "description": (
                "Stable unique transaction ID. Format varies: some rows are plain UUIDs, "
                "others follow <UUID>_<YYYY-MM-DD>_<seq>. Used as the deduplication key."
            ),
            "example": "00000000-0000-0000-0000-000000000000_2024-01-01_1",
        },
        "canonical_field_map": {
            "description": (
                "Mapping from logical/canonical field names to actual ZINOUTCOME columns."
            ),
            "fields": {
                "uid": "ZUID",
                "amount_float": "ZAMOUNT",
                "amount_string": "ZMONEY",
                "timestamp_core_data": "ZDATE",
                "type": "ZDO_TYPE",
                "account_uid": "ZASSETUID",
                "account_name_denorm": "ZASSET_NAME",
                "category_uid": "ZCATEGORYUID",
                "category_name_denorm": {
                    "column": "ZCATEGORY_NAME",
                    "WARNING": (
                        "This column is ALWAYS blank in this backup — "
                        "always resolve via JOIN ZCATEGORY ON ZCATEGORYUID = ZCATEGORY.ZUID"
                    ),
                },
                "descriptor": "ZCONTENT",
                "memo": "ZMEMO",
                "soft_delete_flag": "ZISDEL",
                "to_account_uid": "ZTOASSETUID",
                "transfer_link_uid": "ZTXUIDTRANS",
                "currency": "ZCURRENCY",
                "currency_uid": "ZCURRENCYUID",
            },
        },
        "join_note": (
            "To resolve category name: "
            "SELECT c.ZNAME, parent.ZNAME "
            "FROM ZINOUTCOME t "
            "JOIN ZCATEGORY c ON t.ZCATEGORYUID = c.ZUID "
            "LEFT JOIN ZCATEGORY parent ON c.ZPUID = parent.ZUID"
        ),
        "filter_active": "WHERE ZISDEL=0",
        "verified_stats": stats,
        "table_schemas": {
            "ZINOUTCOME": zinoutcome_schema,
            "ZCATEGORY": zcategory_schema,
            "ZASSET": zasset_schema,
        },
        "accounts": accounts,
        "categories": categories,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2, ensure_ascii=False)

    print(f"\nWrote {OUT_PATH}")
    print("\n=== Verified Stats ===")
    print(f"  ZINOUTCOME non-deleted rows : {stats['zinoutcome_non_deleted_rows']}")
    print(f"  Date range                  : {stats['date_range']['min']} → {stats['date_range']['max']}")
    print(f"  ZCATEGORY rows              : {stats['zcategory_non_deleted_rows']}")
    print(f"  ZASSET rows                 : {stats['zasset_non_deleted_rows']}")
    print(f"  ZCATEGORY_NAME always blank : {stats['zcategory_name_denorm_trustworthy']}")
    print(f"  ZDO_TYPE counts             : {stats['zdo_type_counts']}")
    print(f"\n  Accounts ({len(accounts)}):")
    for a in accounts:
        print(f"    [{a['uid']}] {a['name']}")
    print(f"\n  Categories ({len(categories['flat'])} total)")
    print("\nDone.")


if __name__ == "__main__":
    main()
