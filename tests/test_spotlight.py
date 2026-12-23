"""
tests/test_spotlight.py — what the sign-off screen says about a payment, and what it may never do.

web/spotlight.py turns a staged row into the words and colours on screen. The page itself only draws them,
so the promises are tested here: a suggestion is shown but not applied, a row that needs a person says so,
and nothing from an email or a statement can reach the page as markup.
"""

from __future__ import annotations

import json

import pytest

from web import spotlight as V

ROW = {"zuid": "Z1", "date_iso": "2026-06-23", "amount": 1500.0, "type": "expense", "account": "Demo Card",
       "descriptor": "UPI PAYEE 1187 TRANSFER", "final_category_uid": None, "final_category": "Uncategorized",
       "tier": "uncategorized", "tier_abc": "C", "confidence": 0.0, "rationale": "no_match",
       "needs_review": True, "already_in_mm": False, "email_matched": False, "decision": "pending"}
FOUND = {"status": "suggested", "category": "Movies", "category_uid": "U-MOV", "confidence": "high",
         "reason": "The email confirms this was a CineMax booking. It names the payee.", "model": "scripted",
         "evidence": [{"id": "E1", "kind": "email", "text": "2026-06-19 · CineMax Plaza <b@cinemax.example> · Booking confirmed",
                       "snippet": "Your share is ₹1,500.00. Please send it by UPI to PAYEE 1187."}],
         "steps": [{"tool": "first_look", "args": {}, "matches": 0},
                   {"tool": "search_past_expenses", "args": {"amount": 1500}, "matches": 2},
                   {"tool": "search_emails", "args": {"text": "PAYEE 1187"}, "matches": 1},
                   {"tool": "suggest_category", "args": {"category": "Cab"}, "matches": 0, "error": "rejected: no evidence"}]}
SORTED = {**ROW, "descriptor": "POS TANDOOR TALES HILLSIDE 4411", "final_category_uid": "U-EAT", "final_category": "Eating out",
          "tier": "memory", "tier_abc": "A", "confidence": 1.0, "rationale": "exact_memory:tandoor tales hillside",
          "needs_review": False}


def view(row, **extra):
    return V.payment({**row, **extra}, "card")


# --- colours ----------------------------------------------------------------

def _contrast(a: str, b: str) -> float:
    def light(c):
        parts = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, b_ = [p / 12.92 if p <= .03928 else ((p + .055) / 1.055) ** 2.4 for p in parts]
        return .2126 * r + .7152 * g + .0722 * b_
    hi, lo = sorted((light(a), light(b)), reverse=True)
    return (hi + .05) / (lo + .05)


def test_text_is_readable_on_every_category_colour():
    for bg, ink in V.PALETTE.values():
        assert _contrast(bg, ink) >= 4.5, (bg, ink)


def test_a_category_keeps_its_colour_and_an_unknown_one_gets_one():
    assert V.colours("Movies") == V.PALETTE["violet"] and V.colours("Eating out") == V.PALETTE["orange"]
    assert V.colours("Something of my own") == V.colours("Something of my own")
    assert V.colours("Something of my own") in V.PALETTE.values()
    assert V.colours(None) == V.PALETTE["blank"]


# --- words ------------------------------------------------------------------

@pytest.mark.parametrize("amount, shown", [(1500.0, "₹1,500"), (2264.3, "₹2,264.30"), (95000, "₹95,000"),
                                           (1234567.5, "₹12,34,567.50"), (99.0, "₹99")])
def test_amounts_use_indian_grouping_and_drop_empty_paise(amount, shown):
    assert V.money(amount) == shown


def test_the_words_a_line_shares_with_its_evidence_are_marked():
    line = "UPI PAYEE 1187 TRANSFER"
    a, b = V.shared_words(line, "Please send it by UPI to PAYEE 1187, who paid.")
    assert line[a:b] == "PAYEE 1187"
    assert V.shared_words(line, "A transfer by UPI") is None        # how money moved is not a clue
    assert V.shared_words("POS NOODLE NEST 42", "See you at 42") is None


# --- a payment that needs a person -------------------------------------------

def test_a_suggestion_is_shown_with_its_proof_but_the_row_still_waits_for_the_person():
    p = view(ROW, agent=FOUND)
    assert (p["state"], p["decision"]) == ("ask", "pending")
    assert p["category"] == {"uid": "U-MOV", "name": "Movies"} and p["sure"] == "The agent is very sure"
    assert p["title"] == "The email confirms this was a CineMax booking." and p["notes"] == ["It names the payee."]
    assert p["date"] == "Tuesday 23 June" and p["line"] == ["UPI ", "PAYEE 1187", " TRANSFER"]
    mail = p["mail"]
    assert (mail["from"], mail["subject"], mail["when"]) == ("CineMax Plaza", "Booking confirmed", "Friday 19 June, 4 days earlier")
    assert [t for t, marked in mail["body"] if marked] == ["₹1,500.00", "PAYEE 1187"]
    assert "".join(t for t, _ in mail["body"]) == FOUND["evidence"][0]["snippet"]


def test_it_shows_where_the_agent_looked_and_the_guess_that_was_turned_down():
    assert view(ROW, agent=FOUND)["looked"] == [
        ["Receipts and past expenses", "Nothing"], ["Past expenses of ₹1,500", "2 found"],
        ["Emails about “PAYEE 1187”", "1 found"], ["A first guess, Cab", "Not enough proof"]]


def test_no_suggestion_offers_no_category_and_says_why():
    p = view(ROW, agent={"status": "no_suggestion", "category": None, "category_uid": None, "confidence": None,
                         "reason": "Nothing matches.", "evidence": [], "steps": []})
    assert p["category"] is None and p["sure"] == "The agent would not guess" and "Nothing matches." in p["notes"]


def test_a_row_the_agent_has_not_seen_offers_to_send_it():
    assert view(ROW)["waiting"] and view(ROW)["category"] is None
    assert not view(ROW, agent=FOUND)["waiting"]
    assert view(ROW, agent={"status": "error", "reason": "timeout"})["waiting"]


def test_a_shop_filed_in_different_ways_always_waits_for_the_person():
    p = view(SORTED, contested=True)
    assert p["state"] == "ask" and "different ways" in p["title"] and p["category"]["name"] == "Eating out"


# --- a payment that was sorted -----------------------------------------------

@pytest.mark.parametrize("rationale, says", [
    ("exact_memory:tandoor tales hillside", "You filed this the same way before."),
    ("rule:cab_zipride", "One of your own rules covers this."),
    ("user_alias:freshkart→Quick commerce", "You told the app where Freshkart belongs."),
    ("merchant_token:shopsphere (n=9 share=1.0)", "All 9 earlier Shopsphere payments went here."),
    ("merchant_token:quickbite (n=10 share=0.8)", "8 of 10 earlier Quickbite payments went here."),
    ("email_merchant:Voltbox", "The email shows this was Voltbox."),
    ("knn_sim:0.923 voted:Salary", "It looks like payments you filed here before."),
    ("something_new:x", "Sorted by the app."),
])
def test_the_reason_for_a_sorted_row_is_in_plain_words(rationale, says):
    p = view(SORTED, rationale=rationale)
    assert (p["title"], p["state"], p["sure"]) == (says, "sorted", "Sorted for you")


def test_rows_already_logged_and_transfers_say_what_will_happen_to_them():
    logged = view(SORTED, already_in_mm=True)
    assert logged["state"] == "logged" and "not be added again" in logged["title"]
    moved = view(SORTED, is_transfer=True, final_category_uid=None, final_category="Transfer", dest_account_uid=None)
    assert moved["transfer"] and moved["state"] == "sorted" and moved["category"]["name"] == "Transfer"
    assert any("not be saved" in n for n in moved["notes"])                 # commit cannot write half a transfer
    assert view(SORTED, is_transfer=True, dest_account_uid="A2")["notes"] == []


def test_the_email_a_row_was_matched_to_is_shown():
    p = view(SORTED, email_matched=True, email_from="QuickBite <r@quickbite.example>", email_subject="Your receipt",
             email_date="2026-06-23", email_snippet="Grand Total: ₹1,500.00")
    assert (p["mail"]["from"], p["mail"]["when"]) == ("QuickBite", "Tuesday 23 June, the same day")
    assert ["₹1,500.00", True] in p["mail"]["body"]


@pytest.mark.parametrize("text, marked", [
    ("Rs.1500.00 spent at", "Rs.1500.00"), ("INR 1,500.00 spent", "INR 1,500.00"), ("Total ₹1,500", "₹1,500"),
    ("Total 21,500.00", None), ("Order 1500.001", None), ("Ref 15000", None)])
def test_the_amount_is_marked_however_the_sender_writes_it(text, marked):
    body = view(ROW, email_matched=True, email_from="X <x@x.example>", email_date="2026-06-23", email_snippet=text)["mail"]["body"]
    assert [t for t, on in body if on] == ([marked] if marked else [])


def test_saved_choices_come_back():
    done = view(ROW, agent=FOUND, decision="approved", final_category_uid="U-GIFT", final_category="Family › Gifts",
                signoff_comment="for Sam", feedback_flags=["add_rule"])
    assert done["category"] == {"uid": "U-GIFT", "name": "Gifts"} and done["sure"] == "Checked by you"
    assert (done["note"], done["flags"]) == ("for Sam", ["add_rule"])
    assert view(ROW, decision="rejected")["sure"] == "Left out by you"


def test_a_row_only_approved_with_the_rest_does_not_claim_it_was_checked():
    assert view(SORTED, decision="approved")["sure"] == "Approved by you"


def test_a_row_the_person_filed_is_no_longer_called_a_guess():
    gave_up = {"status": "no_suggestion", "reason": "Nothing matches.", "evidence": [], "steps": []}
    assert view(ROW, agent=gave_up)["title"] == "Nothing explains this one. Do you remember it?"
    filed = view(ROW, agent=gave_up, decision="approved", final_category_uid="U-EAT", final_category="Eating out")
    assert filed["title"] == "The agent found nothing, so you filed it yourself."


# --- pages -------------------------------------------------------------------

def test_text_from_a_statement_or_an_email_cannot_become_markup():
    evil = {**FOUND, "reason": "</script><script>alert(1)</script>"}
    page = V.spotlight_page("June statements", [{"id": "card", "account": "<img src=x>", "signed": False}],
                            [view(ROW, agent=evil, descriptor="POS <b>X</b>")], [], demo=True)
    assert "<script>alert(1)" not in page and "<img src=x>" not in page and "<b>X</b>" not in page
    data = page.split('id="data">')[1].split("</script>")[0]
    assert json.loads(data)["payments"][0]["title"].startswith("</script>")   # still intact for the page to show


def test_the_list_of_statements_leads_back_only_to_something_left_to_do():
    run = {"id": "june", "account": "Demo Card", "period": "June 2026", "payments": 3, "left": 1, "signed": False}
    assert "Back to payments" in V.statements_page([run], "", demo=False) and "1 needs you" in V.statements_page([run], "", demo=False)
    assert "Back to payments" not in V.statements_page([{**run, "left": 0, "signed": True}], "", demo=False)


def test_pages_load_nothing_from_the_internet():
    bench = {"rows": 2, "train_rows": 5, "correct_before": 1, "correct_after": 2, "model": "m",
             "by_kind": {"familiar": {"rows": 2, "right_before": 1, "right_after": 2}}}
    pages = [V.spotlight_page("June", [], [], [], demo=False), V.statements_page([], "", demo=False),
             V.results_page({"agent_benchmark": bench, "agent_first_benchmark": bench})]
    files = [(V.STATIC / name).read_text(encoding="utf-8") for name in V.FILES if name.endswith((".css", ".js"))]
    for text in pages + files:
        assert "http://" not in text and "https://" not in text and "//fonts" not in text


def test_results_are_always_called_synthetic_and_name_the_fairer_baseline():
    kinds = {"familiar": {"rows": 70, "right_before": 22, "right_after": 70}, "no evidence": {"rows": 30, "right_before": 0, "right_after": 25}}
    first = {"rows": 100, "train_rows": 289, "correct_before": 22, "correct_after": 95, "model": "m", "by_kind": kinds}
    page = V.results_page({"agent_first_benchmark": first, "agent_benchmark": {**first, "correct_before": 78, "correct_after": 97}})
    assert "Synthetic demo data" in page and "not a real-world score" in page
    assert ">22<" in page and ">95<" in page and "78" in page and "97" in page
    assert page.count('class="sq rules agent"') == 22 and page.count('class="sq agent"') == 73 and page.count('class="sq"') == 5
