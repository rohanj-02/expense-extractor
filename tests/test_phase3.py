"""
tests/test_phase3.py — staging + commit data layer.

Verifies the safety-critical guarantees:
  - commit inserts into the run's DB COPY, never the original .mmbak
  - Core Data Z_PRIMARYKEY.Z_MAX is bumped in lockstep with Z_PK
  - dedup on ZUID (re-commit does not double-insert)
  - only `approved` rows are committed; `pending`/`rejected` are not
  - the CSV import file is always produced
"""

import glob
import json
import sqlite3
from pathlib import Path

import pytest

from core.stage import run_stage
from core.commit import run_commit

PROJECT_ROOT = Path(__file__).parent.parent


_SYNTH_DB: "Path | None" = None


def _db_path() -> Path:
    """A synthetic Money Manager backup (demo/synth.py), built once per test session."""
    global _SYNTH_DB
    if _SYNTH_DB is None:
        import random
        import tempfile
        from demo.synth import _create_mm_db
        _SYNTH_DB = Path(tempfile.mkdtemp(prefix="synthetic-mm-")) / "synthetic.mmbak"
        _create_mm_db(_SYNTH_DB, random.Random(7))
    return _SYNTH_DB


def _a_valid_category_and_account(db: Path):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    cat = con.execute(
        "SELECT ZCATEGORYUID FROM ZINOUTCOME WHERE ZDO_TYPE='1' AND ZCATEGORYUID IS NOT NULL LIMIT 1"
    ).fetchone()[0]
    acct = con.execute(
        "SELECT ZASSETUID FROM ZINOUTCOME WHERE ZDO_TYPE='1' AND ZASSETUID IS NOT NULL LIMIT 1"
    ).fetchone()[0]
    con.close()
    return cat, acct


def _make_proposal(zuid, cat_uid, acct_uid):
    return {
        "zuid": zuid,
        "post_date_iso": "2026-06-20",
        "amount": 123.45,
        "currency": "INR",
        "type": "expense",
        "account": "testacct",
        "account_uid": acct_uid,
        "raw_descriptor": "PHASE3 TEST MERCHANT",
        "predicted_category": "TestCat",
        "predicted_category_uid": cat_uid,
        "prediction_tier": "merchant",
        "prediction_tier_abc": "B",
        "prediction_confidence": 0.78,
        "prediction_rationale": "test",
    }


def _row_count(db: Path) -> int:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    n = con.execute("SELECT COUNT(*) FROM ZINOUTCOME").fetchone()[0]
    con.close()
    return n


def test_stage_and_commit_inserts_into_copy_only(tmp_path):
    db = _db_path()
    cat_uid, acct_uid = _a_valid_category_and_account(db)
    original_count = _row_count(db)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    zuid = "PHASE3-TEST-ZUID-0001"
    (run_dir / "proposals.jsonl").write_text(
        json.dumps(_make_proposal(zuid, cat_uid, acct_uid)) + "\n", encoding="utf-8"
    )

    # Stage
    s = run_stage(run_dir, db_path=db)
    assert s["staged"] == 1
    assert (run_dir / "staged.mmbak").exists()
    assert (run_dir / "staged_review.csv").exists()
    # Original DB untouched by staging
    assert _row_count(db) == original_count

    # Approve the row
    (run_dir / "decisions.json").write_text(
        json.dumps({zuid: {"decision": "approved"}}), encoding="utf-8"
    )

    # Commit
    c = run_commit(run_dir)
    assert c["db_inserted"] == 1
    assert Path(c["csv"]).exists()

    # Copy got the row; ORIGINAL did not
    assert _row_count(run_dir / "staged.mmbak") == original_count + 1
    assert _row_count(db) == original_count

    # Z_PRIMARYKEY bumped to match the new max Z_PK
    con = sqlite3.connect(run_dir / "staged.mmbak")
    zmax = con.execute("SELECT Z_MAX FROM Z_PRIMARYKEY WHERE Z_ENT=11").fetchone()[0]
    pkmax = con.execute("SELECT MAX(Z_PK) FROM ZINOUTCOME").fetchone()[0]
    inserted = con.execute("SELECT ZCONTENT, ZCATEGORYUID FROM ZINOUTCOME WHERE ZUID=?", (zuid,)).fetchone()
    con.close()
    assert zmax == pkmax
    assert inserted == ("PHASE3 TEST MERCHANT", cat_uid)


def test_commit_dedups_on_rerun(tmp_path):
    db = _db_path()
    cat_uid, acct_uid = _a_valid_category_and_account(db)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    zuid = "PHASE3-TEST-ZUID-DEDUP"
    (run_dir / "proposals.jsonl").write_text(
        json.dumps(_make_proposal(zuid, cat_uid, acct_uid)) + "\n", encoding="utf-8"
    )
    run_stage(run_dir, db_path=db)
    (run_dir / "decisions.json").write_text(
        json.dumps({zuid: {"decision": "approved"}}), encoding="utf-8"
    )
    first = run_commit(run_dir)
    after_first = _row_count(run_dir / "staged.mmbak")
    second = run_commit(run_dir)  # re-run: must not double-insert
    after_second = _row_count(run_dir / "staged.mmbak")
    assert first["db_inserted"] == 1
    assert second["db_inserted"] == 0
    assert second["skipped_duplicate"] == 1
    assert after_first == after_second


def _make_unknown_proposal(zuid, acct_uid):
    """A cryptic txn the categorizer could not resolve (no category uid)."""
    return {
        "zuid": zuid,
        "post_date_iso": "2026-06-21",
        "amount": 70.0,
        "currency": "INR",
        "type": "expense",
        "account": "testacct",
        "account_uid": acct_uid,
        "raw_descriptor": "UPIOUT/123456789012/9000000000-2@axl/Sent vi/0000",
        "predicted_category": "Uncategorized",
        "predicted_category_uid": None,
        "prediction_tier": "uncategorized",
        "prediction_tier_abc": "C",
        "prediction_confidence": 0.0,
        "prediction_rationale": "no match",
        "is_transfer": False,
    }


def test_unknown_row_flagged_needs_review(tmp_path):
    """A cryptic uncategorizable txn stages as 'unknown' (needs_review), NOT a guess."""
    db = _db_path()
    _, acct_uid = _a_valid_category_and_account(db)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    zuid = "PHASE3-UNKNOWN-0001"
    (run_dir / "proposals.jsonl").write_text(
        json.dumps(_make_unknown_proposal(zuid, acct_uid)) + "\n", encoding="utf-8"
    )
    s = run_stage(run_dir, db_path=db)
    assert s["staged"] == 1
    assert s["needs_review"] == 1
    staged = [json.loads(l) for l in (run_dir / "staged.jsonl").read_text().splitlines() if l.strip()]
    assert staged[0]["needs_review"] is True
    assert staged[0]["final_category_uid"] is None


def test_unknown_row_not_committed_until_tagged(tmp_path):
    """Approving an UNKNOWN without a category must NOT commit (skipped_incomplete);
    tagging it (a category_uid) then commits it."""
    db = _db_path()
    cat_uid, acct_uid = _a_valid_category_and_account(db)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    zuid = "PHASE3-UNKNOWN-0002"
    (run_dir / "proposals.jsonl").write_text(
        json.dumps(_make_unknown_proposal(zuid, acct_uid)) + "\n", encoding="utf-8"
    )
    run_stage(run_dir, db_path=db)

    # 1) Approved but NOT tagged → skipped as incomplete, nothing inserted.
    (run_dir / "decisions.json").write_text(
        json.dumps({zuid: {"decision": "approved"}}), encoding="utf-8"
    )
    c = run_commit(run_dir)
    assert c["db_inserted"] == 0
    assert c["skipped_incomplete"] == 1

    # 2) Now the human TAGS it (picks a category) → it commits.
    (run_dir / "decisions.json").write_text(
        json.dumps({zuid: {"decision": "approved", "category": "Tagged",
                           "category_uid": cat_uid}}), encoding="utf-8"
    )
    c2 = run_commit(run_dir)
    assert c2["db_inserted"] == 1


def _two_distinct_assets(db: Path):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = [r[0] for r in con.execute(
        "SELECT DISTINCT ZASSETUID FROM ZINOUTCOME "
        "WHERE ZASSETUID IS NOT NULL AND ZASSETUID<>'' LIMIT 2"
    )]
    con.close()
    if len(rows) < 2:
        pytest.skip("need 2 distinct assets in the DB")
    return rows[0], rows[1]


def _make_transfer_proposal(zuid, src_uid, dest_uid):
    """A routed transfer (e.g. autopay→card) with a known destination account."""
    return {
        "zuid": zuid,
        "post_date_iso": "2026-06-22",
        "amount": 5000.0,
        "currency": "INR",
        "type": "transfer_out",
        "account": "srcacct",
        "account_uid": src_uid,
        "raw_descriptor": "AUTOPAY CC 0000 PHASE3 TRANSFER",
        "predicted_category": "Transfer",
        "predicted_category_uid": None,
        "prediction_tier": "transfer",
        "prediction_tier_abc": "A",
        "prediction_confidence": 0.95,
        "prediction_rationale": "transfer:test",
        "is_transfer": True,
        "dest_account_uid": dest_uid,
    }


def test_transfer_commits_two_linked_legs(tmp_path):
    """A transfer commits as MM's native double-entry: two rows (out=3 / in=4) sharing
    one ZTXUIDTRANS, mirrored ZASSETUID/ZTOASSETUID, and no category."""
    db = _db_path()
    src_uid, dest_uid = _two_distinct_assets(db)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    zuid = "PHASE3-XFER-0001"
    (run_dir / "proposals.jsonl").write_text(
        json.dumps(_make_transfer_proposal(zuid, src_uid, dest_uid)) + "\n", encoding="utf-8"
    )

    s = run_stage(run_dir, db_path=db)
    assert s["staged"] == 1
    staged = [json.loads(l) for l in (run_dir / "staged.jsonl").read_text().splitlines() if l.strip()]
    assert staged[0]["is_transfer"] is True
    assert staged[0]["dest_account_uid"] == dest_uid
    assert staged[0]["needs_review"] is False   # routed, not an "unknown"

    (run_dir / "decisions.json").write_text(
        json.dumps({zuid: {"decision": "approved"}}), encoding="utf-8"
    )
    c = run_commit(run_dir)
    assert c["db_inserted"] == 2
    assert c["transfers"] == 1

    con = sqlite3.connect(run_dir / "staged.mmbak")
    legs = con.execute(
        "SELECT ZDO_TYPE, ZASSETUID, ZTOASSETUID, ZTXUIDTRANS, ZCATEGORYUID, ZAMOUNT "
        "FROM ZINOUTCOME WHERE ZUID IN (?,?) ORDER BY ZDO_TYPE",
        (f"{zuid}_2026-06-22_3", f"{zuid}_2026-06-22_4"),
    ).fetchall()
    zmax = con.execute("SELECT Z_MAX FROM Z_PRIMARYKEY WHERE Z_ENT=11").fetchone()[0]
    pkmax = con.execute("SELECT MAX(Z_PK) FROM ZINOUTCOME").fetchone()[0]
    con.close()

    assert len(legs) == 2
    out_leg, in_leg = legs[0], legs[1]
    assert out_leg[0] == "3" and in_leg[0] == "4"
    assert out_leg[1] == src_uid and out_leg[2] == dest_uid          # out: source → dest
    assert in_leg[1] == dest_uid and in_leg[2] == src_uid            # in:  dest → source
    assert out_leg[3] and out_leg[3] == in_leg[3]                    # shared ZTXUIDTRANS
    assert (out_leg[4] or "") == "" and (in_leg[4] or "") == ""      # uncategorized
    assert out_leg[5] == in_leg[5] == 5000.0
    assert zmax == pkmax                                             # PK bookkeeping intact


def test_transfer_commit_dedups_on_rerun(tmp_path):
    db = _db_path()
    src_uid, dest_uid = _two_distinct_assets(db)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    zuid = "PHASE3-XFER-DEDUP"
    (run_dir / "proposals.jsonl").write_text(
        json.dumps(_make_transfer_proposal(zuid, src_uid, dest_uid)) + "\n", encoding="utf-8"
    )
    run_stage(run_dir, db_path=db)
    (run_dir / "decisions.json").write_text(
        json.dumps({zuid: {"decision": "approved"}}), encoding="utf-8"
    )
    first = run_commit(run_dir)
    second = run_commit(run_dir)   # re-run must not double-insert either leg
    assert first["db_inserted"] == 2
    assert second["db_inserted"] == 0
    assert second["skipped_duplicate"] == 1


def test_transfer_without_dest_is_not_committed(tmp_path):
    """A transfer whose destination is unknown can't form a clean pair → left for
    sign-off (skipped_incomplete), never written half-formed."""
    db = _db_path()
    src_uid, _ = _two_distinct_assets(db)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    zuid = "PHASE3-XFER-NODEST"
    (run_dir / "proposals.jsonl").write_text(
        json.dumps(_make_transfer_proposal(zuid, src_uid, None)) + "\n", encoding="utf-8"
    )
    run_stage(run_dir, db_path=db)
    (run_dir / "decisions.json").write_text(
        json.dumps({zuid: {"decision": "approved"}}), encoding="utf-8"
    )
    c = run_commit(run_dir)
    assert c["db_inserted"] == 0
    assert c["skipped_incomplete"] == 1


def test_pending_rows_not_committed(tmp_path):
    db = _db_path()
    cat_uid, acct_uid = _a_valid_category_and_account(db)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    zuid = "PHASE3-TEST-ZUID-PENDING"
    (run_dir / "proposals.jsonl").write_text(
        json.dumps(_make_proposal(zuid, cat_uid, acct_uid)) + "\n", encoding="utf-8"
    )
    run_stage(run_dir, db_path=db)
    # No decisions.json → default "pending" → must NOT commit
    c = run_commit(run_dir)
    assert c["db_inserted"] == 0
    assert c["approved"] == 0
