"""
tests/test_phase1.py — Phase 1 tests.

Tests cover:
  (a) Ingest idempotency — re-ingest produces no new files
  (b) Email signal extraction on each fixture
  (c) CSV statement parsing + reconciliation
  (d) Fixture-mode gmail returns the fixture emails
  (e) PDF statement parsing (if reportlab is available to generate fixtures)
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
FIXTURE_EMAILS_DIR = PROJECT_ROOT / "tests" / "fixtures" / "emails"
FIXTURE_STATEMENTS_DIR = PROJECT_ROOT / "tests" / "fixtures" / "statements"
ACCOUNTS_CONFIG = PROJECT_ROOT / "tests" / "fixtures" / "accounts.yaml"  # synthetic (demo/synth.py)


# ---------------------------------------------------------------------------
# Helper: isolated temp data dirs for tests that write to data/
# ---------------------------------------------------------------------------

@pytest.fixture()
def tmp_data(tmp_path: Path, monkeypatch):
    """
    Provide isolated data directories for tests that write to the cache.
    Monkeypatches core.ingest paths to point at tmp_path.
    """
    email_dir = tmp_path / "raw" / "emails"
    attach_dir = tmp_path / "raw" / "attachments"
    stmts_in_dir = tmp_path / "raw" / "statements_in"
    index_path = tmp_path / "raw" / "index.json"
    email_dir.mkdir(parents=True)
    attach_dir.mkdir(parents=True)
    stmts_in_dir.mkdir(parents=True)

    import core.ingest as ingest_mod
    monkeypatch.setattr(ingest_mod, "EMAIL_CACHE_DIR", email_dir)
    monkeypatch.setattr(ingest_mod, "ATTACHMENT_DIR", attach_dir)
    monkeypatch.setattr(ingest_mod, "STATEMENTS_IN_DIR", stmts_in_dir)
    monkeypatch.setattr(ingest_mod, "INDEX_PATH", index_path)

    return {
        "email_dir": email_dir,
        "attach_dir": attach_dir,
        "stmts_in_dir": stmts_in_dir,
        "index_path": index_path,
        "root": tmp_path,
    }


# ---------------------------------------------------------------------------
# (d) Fixture-mode Gmail connector
# ---------------------------------------------------------------------------

class TestGmailFixtureMode:
    def test_fixture_mode_when_no_creds(self, monkeypatch):
        """With no IMAP creds AND no OAuth credentials.json, is_fixture_mode() must be True."""
        monkeypatch.delenv("GMAIL_USER", raising=False)
        monkeypatch.delenv("GMAIL_APP_PASSWORD", raising=False)
        monkeypatch.delenv("EXPENSE_FIXTURE_MODE", raising=False)
        monkeypatch.delenv("GMAIL_AUTH_MODE", raising=False)
        # Isolate from any real OAuth client secret on the dev machine.
        monkeypatch.setenv("GOOGLE_CREDENTIALS_PATH", "/nonexistent/credentials.json")

        from connectors.gmail import is_fixture_mode
        assert is_fixture_mode() is True

    def test_fixture_mode_explicit_env(self, monkeypatch):
        """EXPENSE_FIXTURE_MODE=1 forces fixture mode regardless of creds."""
        monkeypatch.setenv("EXPENSE_FIXTURE_MODE", "1")
        monkeypatch.setenv("GMAIL_USER", "someone@gmail.com")
        monkeypatch.setenv("GMAIL_APP_PASSWORD", "xxxx-xxxx-xxxx-xxxx")

        from connectors.gmail import is_fixture_mode
        assert is_fixture_mode() is True

    def test_fetch_fixture_returns_emails(self, tmp_path, monkeypatch):
        """fetch_messages() in fixture mode returns one dict per .eml file."""
        monkeypatch.delenv("GMAIL_USER", raising=False)
        monkeypatch.delenv("GMAIL_APP_PASSWORD", raising=False)
        monkeypatch.delenv("EXPENSE_FIXTURE_MODE", raising=False)
        monkeypatch.delenv("GMAIL_AUTH_MODE", raising=False)
        # Isolate from any real OAuth client secret on the dev machine.
        monkeypatch.setenv("GOOGLE_CREDENTIALS_PATH", "/nonexistent/credentials.json")

        from connectors.gmail import fetch_messages
        messages = fetch_messages(attachment_dir=tmp_path / "attachments")

        eml_count = len(list(FIXTURE_EMAILS_DIR.glob("*.eml")))
        assert len(messages) == eml_count, (
            f"Expected {eml_count} messages, got {len(messages)}"
        )

    def test_fixture_messages_have_required_fields(self, tmp_path, monkeypatch):
        """Every fixture message dict has all required fields."""
        monkeypatch.delenv("GMAIL_USER", raising=False)
        monkeypatch.delenv("GMAIL_APP_PASSWORD", raising=False)

        from connectors.gmail import fetch_messages
        messages = fetch_messages(attachment_dir=tmp_path / "attachments")

        required = {"message_id", "uid", "date_iso", "from_addr", "subject",
                    "body_text", "body_html", "attachments"}
        for msg in messages:
            missing = required - set(msg.keys())
            assert not missing, f"Message {msg.get('subject')} missing fields: {missing}"
            assert msg["message_id"], "message_id must be non-empty"
            assert isinstance(msg["attachments"], list)

    def test_amazon_fixture_parsed(self, tmp_path, monkeypatch):
        """The Amazon order fixture is present and has non-empty body."""
        monkeypatch.delenv("GMAIL_USER", raising=False)
        monkeypatch.delenv("GMAIL_APP_PASSWORD", raising=False)

        from connectors.gmail import fetch_messages
        messages = fetch_messages(attachment_dir=tmp_path / "attachments")

        amazon_msgs = [m for m in messages if "amazon" in m.get("from_addr", "").lower()
                       or "amazon" in m.get("subject", "").lower()]
        assert len(amazon_msgs) >= 1, "Expected at least one Amazon fixture email"
        assert "1,299" in amazon_msgs[0]["body_text"] or "1299" in amazon_msgs[0]["body_text"]


# ---------------------------------------------------------------------------
# (a) Ingest idempotency
# ---------------------------------------------------------------------------

class TestIngestIdempotency:
    def test_email_ingest_is_idempotent(self, tmp_data, monkeypatch, tmp_path):
        """Re-ingesting the same messages must not create new cache files."""
        monkeypatch.delenv("GMAIL_USER", raising=False)
        monkeypatch.delenv("GMAIL_APP_PASSWORD", raising=False)

        from connectors.gmail import fetch_messages
        from core.ingest import ingest_emails

        messages = fetch_messages(attachment_dir=tmp_path / "attachments")
        assert messages, "Need at least one fixture message"

        # First ingest
        n1 = ingest_emails(messages)
        files_after_first = list(tmp_data["email_dir"].glob("*.json"))

        # Second ingest — must be a no-op
        n2 = ingest_emails(messages)
        files_after_second = list(tmp_data["email_dir"].glob("*.json"))

        assert n1 == len(messages), f"First ingest should have added {len(messages)} entries"
        assert n2 == 0, f"Second ingest should add 0 new entries, got {n2}"
        assert len(files_after_first) == len(files_after_second), (
            "Re-ingest must not create new files"
        )

    def test_statement_ingest_is_idempotent(self, tmp_data, monkeypatch):
        """Re-indexing the same statement file must not create new index entries."""
        # Copy sample CSV into the tmp statements_in dir
        src = FIXTURE_STATEMENTS_DIR / "sample.csv"
        dst = tmp_data["stmts_in_dir"] / "sample.csv"
        shutil.copy(src, dst)

        from core.ingest import ingest_statements

        n1 = ingest_statements(tmp_data["stmts_in_dir"])
        idx_after_first = json.loads(tmp_data["index_path"].read_text())

        n2 = ingest_statements(tmp_data["stmts_in_dir"])
        idx_after_second = json.loads(tmp_data["index_path"].read_text())

        assert n1 == 1
        assert n2 == 0, "Second ingest must be a no-op"
        assert idx_after_first == idx_after_second

    def test_ingest_keyed_by_message_id_hash(self, tmp_data, monkeypatch, tmp_path):
        """Cache files must be named by sha1(message_id)."""
        monkeypatch.delenv("GMAIL_USER", raising=False)
        monkeypatch.delenv("GMAIL_APP_PASSWORD", raising=False)

        from connectors.gmail import fetch_messages
        from core.ingest import ingest_emails

        messages = fetch_messages(attachment_dir=tmp_path / "attachments")
        ingest_emails(messages)

        for msg in messages:
            expected_sha1 = hashlib.sha1(msg["message_id"].encode()).hexdigest()
            expected_path = tmp_data["email_dir"] / f"{expected_sha1}.json"
            assert expected_path.exists(), f"Expected cache file {expected_path.name} missing"


# ---------------------------------------------------------------------------
# (b) Email signal extraction
# ---------------------------------------------------------------------------

class TestEmailSignalExtraction:
    def _get_signals(self, tmp_path, monkeypatch):
        """Helper: ingest fixtures and extract signals."""
        monkeypatch.delenv("GMAIL_USER", raising=False)
        monkeypatch.delenv("GMAIL_APP_PASSWORD", raising=False)

        from connectors.gmail import fetch_messages
        from core.ingest import ingest_emails
        from core.extract import extract_email_signals

        email_dir = tmp_path / "emails"
        attach_dir = tmp_path / "attachments"
        runs_dir = tmp_path / "runs"
        email_dir.mkdir(parents=True)
        runs_dir.mkdir(parents=True)

        import core.ingest as ingest_mod
        monkeypatch.setattr(ingest_mod, "EMAIL_CACHE_DIR", email_dir)
        monkeypatch.setattr(ingest_mod, "INDEX_PATH", tmp_path / "index.json")

        messages = fetch_messages(attachment_dir=attach_dir)
        ingest_emails(messages)

        import core.extract as extract_mod
        monkeypatch.setattr(extract_mod, "EMAIL_CACHE_DIR", email_dir)

        run_dir = runs_dir / "test_run"
        run_dir.mkdir()
        sig_path, n = extract_email_signals(run_dir)
        signals = [json.loads(line) for line in sig_path.read_text().splitlines() if line.strip()]
        return signals

    def test_signals_produced_for_all_fixtures(self, tmp_path, monkeypatch):
        """extract_email_signals produces one signal per cached email."""
        signals = self._get_signals(tmp_path, monkeypatch)
        eml_count = len(list(FIXTURE_EMAILS_DIR.glob("*.eml")))
        assert len(signals) == eml_count

    def test_amazon_signal_has_amount(self, tmp_path, monkeypatch):
        """Amazon fixture signal must contain ₹1299 as an extracted amount."""
        signals = self._get_signals(tmp_path, monkeypatch)
        amazon = next(
            (s for s in signals if "amazon" in s.get("from_addr", "").lower()
             or "amazon" in s.get("subject", "").lower()),
            None,
        )
        assert amazon is not None, "Amazon signal not found"
        assert 1299.0 in amazon["amounts"], (
            f"Expected 1299.0 in amounts, got {amazon['amounts']}"
        )
        assert amazon["merchant_guess"] is not None

    def test_bank_alert_signal(self, tmp_path, monkeypatch):
        """The bank alert signal carries the amount; the alert parser names the merchant."""
        from core.enrich import _is_bank_alert, _parse_bank_alert
        signals = self._get_signals(tmp_path, monkeypatch)
        alert = next((s for s in signals if "demobank" in s.get("from_addr", "").lower()), None)
        assert alert is not None, "bank alert signal not found"
        assert 1299.0 in alert["amounts"], f"Got amounts: {alert['amounts']}"
        body = (FIXTURE_EMAILS_DIR / "bank_alert.eml").read_text()
        assert _is_bank_alert(alert["from_addr"], alert["subject"], body)
        assert _parse_bank_alert(body) == {"merchant_raw": "AMAZON", "amount": 1299.0}

    def test_card_bill_payment_signal(self, tmp_path, monkeypatch):
        """A card bill-payment confirmation is a transfer, not an expense."""
        from core.enrich import _is_card_bill_payment
        signals = self._get_signals(tmp_path, monkeypatch)
        bill = next((s for s in signals if "paycard" in s.get("from_addr", "").lower()), None)
        assert bill is not None, "card bill payment signal not found"
        assert 12500.0 in bill["amounts"], f"Got amounts: {bill['amounts']}"
        body = (FIXTURE_EMAILS_DIR / "card_bill_payment.eml").read_text()
        assert _is_card_bill_payment(bill["subject"], body)
        # An electricity bill is not a card repayment, even though it is a "bill payment".
        assert not _is_card_bill_payment("Bill payment successful",
                                         "Your electricity bill payment of ₹1,800.00 was successful.")

    def test_swiggy_signal(self, tmp_path, monkeypatch):
        """Swiggy restaurant receipt signal must detect merchant=Swiggy and amount 1209."""
        signals = self._get_signals(tmp_path, monkeypatch)
        swiggy = next(
            (s for s in signals if "swiggy" in s.get("from_addr", "").lower()),
            None,
        )
        assert swiggy is not None, "Swiggy signal not found"
        assert 1209.0 in swiggy["amounts"], f"Got amounts: {swiggy['amounts']}"

    def test_signals_sorted_deterministically(self, tmp_path, monkeypatch):
        """Running extract_email_signals twice must produce identical output."""
        signals1 = self._get_signals(tmp_path, monkeypatch)

        # Re-extract in a fresh run_dir but with same cached data
        from core.extract import extract_email_signals
        import core.extract as extract_mod
        run_dir2 = tmp_path / "runs" / "test_run_2"
        run_dir2.mkdir(parents=True, exist_ok=True)

        email_dir = tmp_path / "emails"
        monkeypatch.setattr(extract_mod, "EMAIL_CACHE_DIR", email_dir)
        sig_path2, _ = extract_email_signals(run_dir2)
        signals2 = [json.loads(l) for l in sig_path2.read_text().splitlines() if l.strip()]

        assert signals1 == signals2, "Signals are not deterministic across runs"

    def test_order_id_extracted(self, tmp_path, monkeypatch):
        """Amazon fixture signal should extract order ID."""
        signals = self._get_signals(tmp_path, monkeypatch)
        amazon = next(
            (s for s in signals if "amazon" in s.get("from_addr", "").lower()
             or "amazon" in s.get("subject", "").lower()),
            None,
        )
        assert amazon is not None
        # Order #402-7654321-9876543 is in the body
        assert amazon.get("order_id") is not None, "Expected order_id to be extracted"


# ---------------------------------------------------------------------------
# (c) CSV statement parsing + reconciliation
# ---------------------------------------------------------------------------

class TestCsvParsing:
    def test_sample_csv_parses(self):
        """CSV fixture must parse to the expected number of rows."""
        from connectors.statements.csv_parser import CsvStatementParser

        parser = CsvStatementParser(ACCOUNTS_CONFIG)
        rows = parser.parse(
            FIXTURE_STATEMENTS_DIR / "sample.csv",
            account="fixture_card",
            source_ref="test-ref",
        )
        # 11 data rows in sample.csv; "Opening Balance" has no debit/credit so skips
        # rows with blank debit AND blank credit are skipped
        assert len(rows) > 0, "Expected at least one parsed row"
        # We know there are 10 non-opening rows with amounts
        assert len(rows) >= 9, f"Expected >=9 rows, got {len(rows)}"

    def test_amazon_row_present(self):
        """Amazon India transaction must be in parsed rows."""
        from connectors.statements.csv_parser import CsvStatementParser

        parser = CsvStatementParser(ACCOUNTS_CONFIG)
        rows = parser.parse(
            FIXTURE_STATEMENTS_DIR / "sample.csv",
            account="fixture_card",
            source_ref="test-ref",
        )
        amazon_rows = [r for r in rows if "amazon" in r.raw_descriptor.lower()]
        assert len(amazon_rows) == 1
        assert amazon_rows[0].amount == 1299.0
        assert amazon_rows[0].post_date_iso == "2024-06-10"
        assert amazon_rows[0].type == "expense"

    def test_swiggy_row_present(self):
        """Swiggy Order 87654321 row must be in parsed rows (sets up Phase 2 match)."""
        from connectors.statements.csv_parser import CsvStatementParser

        parser = CsvStatementParser(ACCOUNTS_CONFIG)
        rows = parser.parse(
            FIXTURE_STATEMENTS_DIR / "sample.csv",
            account="fixture_card",
            source_ref="test-ref",
        )
        swiggy_rows = [r for r in rows if "swiggy" in r.raw_descriptor.lower()]
        assert len(swiggy_rows) >= 1
        assert any(r.amount == 1209.0 for r in swiggy_rows), "Swiggy ₹1209 row not found"
        sw = next(r for r in swiggy_rows if r.amount == 1209.0)
        assert sw.post_date_iso == "2024-06-15"

    def test_salary_credit_is_income(self):
        """Salary credit row must be typed as income."""
        from connectors.statements.csv_parser import CsvStatementParser

        parser = CsvStatementParser(ACCOUNTS_CONFIG)
        rows = parser.parse(
            FIXTURE_STATEMENTS_DIR / "sample.csv",
            account="fixture_card",
            source_ref="test-ref",
        )
        salary = [r for r in rows if "salary" in r.raw_descriptor.lower()]
        assert len(salary) == 1
        assert salary[0].type == "income"
        assert salary[0].amount == 95000.0

    def test_zuids_are_deterministic(self):
        """Parsing the same CSV twice must produce identical ZUIDs."""
        from connectors.statements.csv_parser import CsvStatementParser

        parser = CsvStatementParser(ACCOUNTS_CONFIG)
        rows1 = parser.parse(
            FIXTURE_STATEMENTS_DIR / "sample.csv",
            account="fixture_card",
            source_ref="test-ref",
        )
        rows2 = parser.parse(
            FIXTURE_STATEMENTS_DIR / "sample.csv",
            account="fixture_card",
            source_ref="test-ref",
        )
        zuids1 = [r.zuidkey() for r in rows1]
        zuids2 = [r.zuidkey() for r in rows2]
        assert zuids1 == zuids2, "ZUIDs are not deterministic"
        assert len(set(zuids1)) == len(zuids1), "Duplicate ZUIDs detected"

    def test_unknown_account_raises(self):
        """Parsing with an unknown account uid must raise ValueError."""
        from connectors.statements.csv_parser import CsvStatementParser

        parser = CsvStatementParser(ACCOUNTS_CONFIG)
        with pytest.raises(ValueError, match="Unknown account"):
            parser.parse(
                FIXTURE_STATEMENTS_DIR / "sample.csv",
                account="nonexistent_account",
                source_ref="test-ref",
            )

    def test_account_without_col_map_raises(self):
        """Parsing an account with no csv_column_map must raise ValueError."""
        from connectors.statements.csv_parser import CsvStatementParser

        parser = CsvStatementParser(ACCOUNTS_CONFIG)
        with pytest.raises(ValueError, match="csv_column_map"):
            parser.parse(
                FIXTURE_STATEMENTS_DIR / "sample.csv",
                account="1",  # Cash account — no csv_column_map
                source_ref="test-ref",
            )

    def test_statement_tx_as_dict(self):
        """as_dict() must return all required keys."""
        from connectors.statements.csv_parser import CsvStatementParser

        parser = CsvStatementParser(ACCOUNTS_CONFIG)
        rows = parser.parse(
            FIXTURE_STATEMENTS_DIR / "sample.csv",
            account="fixture_card",
            source_ref="test-ref",
        )
        required_keys = {"zuidkey", "account", "post_date_iso", "amount", "currency",
                         "type", "raw_descriptor", "source_ref"}
        for r in rows:
            d = r.as_dict()
            missing = required_keys - set(d.keys())
            assert not missing, f"Missing keys: {missing}"


# ---------------------------------------------------------------------------
# PDF parsing (skipped if PDF fixture not found)
# ---------------------------------------------------------------------------

class TestPdfParsing:
    def test_sample_pdf_parses(self):
        """The committed mock card statement parses (see tests/test_pdf_statements.py)."""
        from connectors.statements.pdf_parser import PdfStatementParser

        pdf_path = PROJECT_ROOT / "demo" / "sample_data" / "statements" / "demo_card_2026-06.pdf"
        rows = PdfStatementParser().parse(pdf_path, account="Demo Card", source_ref="test-pdf-ref")
        assert len(rows) > 0, "PDF parser returned 0 rows"


# ---------------------------------------------------------------------------
# Full pipeline integration: ingest → extract
# ---------------------------------------------------------------------------

class TestPipelineIntegration:
    def test_statement_tx_jsonl_written(self, tmp_path):
        """extract_statements writes statement_tx.jsonl with the correct rows."""
        # Copy sample.csv into a fresh statements_in dir
        stmts_in = tmp_path / "statements_in"
        stmts_in.mkdir()
        shutil.copy(FIXTURE_STATEMENTS_DIR / "sample.csv", stmts_in / "sample.csv")

        run_dir = tmp_path / "run"
        run_dir.mkdir()

        from core.extract import extract_statements
        tx_path, n = extract_statements(run_dir, statements_in_dir=stmts_in, accounts_config=ACCOUNTS_CONFIG)

        assert n > 0, "Expected at least one statement_tx"
        assert tx_path.exists()
        lines = [l for l in tx_path.read_text().splitlines() if l.strip()]
        assert len(lines) == n
        # Verify JSON validity
        for line in lines:
            rec = json.loads(line)
            assert "post_date_iso" in rec
            assert "amount" in rec

    def test_extract_is_deterministic(self, tmp_path):
        """Calling extract_statements twice with same inputs produces same output."""
        stmts_in = tmp_path / "statements_in"
        stmts_in.mkdir()
        shutil.copy(FIXTURE_STATEMENTS_DIR / "sample.csv", stmts_in / "sample.csv")

        from core.extract import extract_statements

        run1 = tmp_path / "run1"
        run1.mkdir()
        tx1, n1 = extract_statements(run1, statements_in_dir=stmts_in, accounts_config=ACCOUNTS_CONFIG)
        content1 = tx1.read_text()

        run2 = tmp_path / "run2"
        run2.mkdir()
        tx2, n2 = extract_statements(run2, statements_in_dir=stmts_in, accounts_config=ACCOUNTS_CONFIG)
        content2 = tx2.read_text()

        assert n1 == n2
        assert content1 == content2, "extract_statements is not deterministic"

    def test_fixture_email_aligns_with_statement_row(self, tmp_path, monkeypatch):
        """
        Phase 2 setup: verify that fixtures are designed to match.
        Amazon fixture email (amount ₹1299, date 2024-06-10) should align with
        the Amazon statement row (amount 1299, date 2024-06-10).
        Swiggy fixture email (amount ₹1209, date 2024-06-15) should align with
        the Swiggy statement row (amount 1209, date 2024-06-15).
        """
        monkeypatch.delenv("GMAIL_USER", raising=False)
        monkeypatch.delenv("GMAIL_APP_PASSWORD", raising=False)

        from connectors.gmail import fetch_messages
        from connectors.statements.csv_parser import CsvStatementParser
        from core.extract import extract_email_signal

        messages = fetch_messages(attachment_dir=tmp_path / "attach")
        signals = [extract_email_signal(m) for m in messages]

        parser = CsvStatementParser(ACCOUNTS_CONFIG)
        stmt_rows = parser.parse(
            FIXTURE_STATEMENTS_DIR / "sample.csv",
            account="fixture_card",
            source_ref="test",
        )

        # Amazon ₹1299 on 2024-06-10
        amazon_signal = next(
            (s for s in signals if "amazon" in s.get("from_addr", "").lower()
             or "amazon" in s.get("subject", "").lower()),
            None,
        )
        assert amazon_signal is not None
        assert amazon_signal["date_iso"] == "2024-06-10"
        assert 1299.0 in amazon_signal["amounts"]

        amazon_tx = next(
            (r for r in stmt_rows if r.amount == 1299.0 and r.post_date_iso == "2024-06-10"),
            None,
        )
        assert amazon_tx is not None, "Amazon ₹1299 row not found in statement"

        # Swiggy ₹1209 on 2024-06-15
        swiggy_signal = next(
            (s for s in signals if "swiggy" in s.get("from_addr", "").lower()),
            None,
        )
        assert swiggy_signal is not None
        assert 1209.0 in swiggy_signal["amounts"]

        swiggy_tx = next(
            (r for r in stmt_rows if r.amount == 1209.0 and r.post_date_iso == "2024-06-15"),
            None,
        )
        assert swiggy_tx is not None, "Swiggy ₹1209 row not found in statement"
