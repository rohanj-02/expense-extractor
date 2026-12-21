"""
tests/test_pdf_statements.py — the mock statements in demo/sample_data/ and the PDF parser.

  - the committed PDFs are exactly what demo/statements.py renders (byte for byte)
  - the card statement goes to its issuer hook; credits are read from the font colour
  - parsed rows reconcile with the totals printed in the statement's summary box, and a
    parser that misreads a row FAILS instead of returning wrong numbers
  - the savings statement is password-protected and parsed by the generic table parser
"""
from __future__ import annotations

from pathlib import Path

import pytest

from connectors.statements import pdf_parser
from connectors.statements.pdf_parser import PdfStatementParser
from demo import synth

SAMPLES = Path(__file__).resolve().parent.parent / "demo" / "sample_data" / "statements"
CARD = SAMPLES / f"demo_card_{synth.YEAR}-06.pdf"
SAVINGS = SAMPLES / f"demo_savings_{synth.YEAR}-06.pdf"


def test_committed_pdfs_match_the_generator(tmp_path):
    from demo.statements import render_card_statement, render_savings_statement
    assert render_card_statement(tmp_path / "c.pdf").read_bytes() == CARD.read_bytes()
    assert (render_savings_statement(tmp_path / "s.pdf", password=synth.PDF_PASSWORD).read_bytes()
            == SAVINGS.read_bytes())


def test_card_statement_uses_its_issuer_hook():
    import pdfplumber
    with pdfplumber.open(CARD) as pdf:
        assert pdf_parser._detect_issuer(pdf) is pdf_parser._parse_demo_card
    with pdfplumber.open(SAVINGS, password=synth.PDF_PASSWORD) as pdf:
        assert pdf_parser._detect_issuer(pdf) is None   # → generic table parser


def test_card_statement_rows_and_colour_coded_credit():
    rows = PdfStatementParser().parse(CARD, account="Demo Card", source_ref="t")
    expected = synth.card_rows()
    assert [r.raw_descriptor for r in rows] == [d for _, d, _, _ in expected]
    assert [r.amount for r in rows] == [a for _, _, a, _ in expected]
    assert [r.type == "income" for r in rows] == [cr for _, _, _, cr in expected]
    assert rows[0].post_date_iso == f"{synth.YEAR}-06-02"


def test_reconciliation_catches_a_misread_row(monkeypatch):
    """If credits were not detected, debits would exceed the stated total: parsing must fail."""
    monkeypatch.setattr(pdf_parser, "_color_is_credit", lambda colors: False)
    with pytest.raises(ValueError, match="Reconciliation failed"):
        PdfStatementParser().parse(CARD, account="Demo Card", source_ref="t")


def test_savings_statement_needs_the_password():
    with pytest.raises(Exception):
        PdfStatementParser().parse(SAVINGS, account="Demo Savings", source_ref="t")
    rows = PdfStatementParser().parse(SAVINGS, account="Demo Savings", source_ref="t",
                                      password=synth.PDF_PASSWORD)
    assert [r.raw_descriptor for r in rows] == [n for _, n, _, _, _ in synth.SAVINGS_ROWS]
    assert [(r.type, r.amount) for r in rows] == [
        ("income", dep) if dep else ("expense", wdl) for _, _, wdl, dep, _ in synth.SAVINGS_ROWS]
