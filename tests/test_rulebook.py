"""tests/test_rulebook.py — learned rules (core/rulebook.py), with scripted model replies and invented history."""
from __future__ import annotations

import json

from core.agent import Agent, ToolBox
from core.rulebook import _learner_tools, Learner, Rulebook, account_names

TODAY, ACC = "2026-07-01", {"A": "acct1"}
CATS = ["Movies", "Cab", "Transport"]


def past(line, category, day, amount=300.0, z=None):
    return {"zuid": z or f"{line}{day}", "descriptor": line, "category": category, "category_uid": "U", "amount": amount,
            "date_iso": day, "account_uid": "A", "type_name": "expense"}


HISTORY = [past(f"KESTREL {i}", "Movies", f"2026-0{i}-05") for i in range(1, 6)]
ROW = {"zuid": "Z", "descriptor": "RAZ*KESTREL OLDTOWN", "amount": 310.0, "date_iso": "2026-07-04", "type": "expense",
       "account_uid": "A"}


def call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]}


class Script:
    model = "scripted"

    def __init__(self, *messages):
        self.messages, self.seen = list(messages), []

    def chat(self, messages, tools, key="", step=0):
        self.seen.append(list(messages))
        return self.messages.pop(0) if self.messages else call("finish")


def test_a_rule_is_saved_only_if_it_held_on_past_rows():
    book = Rulebook()
    assert "saved" in book.propose({"words": ["kestrel"], "category": "movies"}, HISTORY, TODAY, CATS, ACC)
    assert "rejected" in book.propose({"words": ["kestrel"], "category": "Cab", "min_amount": 1}, HISTORY, TODAY, CATS, ACC)
    assert "rejected" in book.propose({"words": ["unseen"], "category": "Cab"}, HISTORY, TODAY, CATS, ACC)
    assert "error" in book.propose({"words": [], "category": "Cab"}, HISTORY, TODAY, CATS, ACC)
    assert "error" in book.propose({"words": ["kestrel"], "category": "Nope"}, HISTORY, TODAY, CATS, ACC)
    assert [r["category"] for r in book.matching(ROW)] == ["Movies"]


def test_the_latest_cases_decide_so_a_new_way_of_filing_can_win():
    old = [past("auto ride", "Transport", f"2025-{m:02d}-{d:02d}") for m in (9, 10) for d in range(1, 13)]
    new = [past("auto ride", "Cab", f"2026-06-{d:02d}") for d in range(1, 13)]
    assert "saved" in Rulebook().propose({"words": ["auto"], "category": "Cab"}, old + new, TODAY, CATS, ACC)
    assert "rejected" in Rulebook().propose({"words": ["auto"], "category": "Transport"}, old + new, TODAY, CATS, ACC)


def test_a_rule_that_stops_holding_is_retired():
    book = Rulebook()
    book.propose({"words": ["kestrel"], "category": "Movies"}, HISTORY, TODAY, CATS, ACC)
    assert book.feedback([{**ROW, "truth": "Movies"}]) == []
    assert book.feedback([{**ROW, "truth": "Cab"}, {**ROW, "truth": "Cab"}]) == ["R1"] and book.rules == []


def test_the_learner_writes_rules_and_survives_bad_calls(tmp_path):
    book = Rulebook(tmp_path / "book.json")
    model = Script(call("save_rule", words=["kestrel"], category="Movies"), call("save_rule", words=3), call("nonsense"))
    Learner(model, book).study(HISTORY, TODAY, HISTORY, account_names(HISTORY))
    assert [r["words"] for r in Rulebook(tmp_path / "book.json").rules] == [["kestrel"]]


def test_the_classifier_sees_matching_rules_and_can_only_leave_notes():
    book = Rulebook()
    book.propose({"words": ["kestrel"], "category": "Movies"}, HISTORY, TODAY, CATS, ACC)
    look = ToolBox(ROW, [], [], [ROW], book).first_look()
    assert look["learned_rules_that_apply"][0]["id"] == "R1"
    model = Script(call("note_pattern", note="KESTREL is a cinema"),
                   call("suggest_category", category="Movies", confidence="high", reason="r", evidence=["R1"]))
    got = Agent(model, HISTORY, [], [ROW], book=book).investigate(ROW)
    assert (got["category"], got["confidence"]) == ("Movies", "high")
    assert len(book.rules) == 1 and "KESTREL is a cinema" in book.notes[0]
    assert "note_pattern" not in str(ToolBox(ROW, [], [], [ROW]).call("note_pattern", {"note": "x"}).get("noted", ""))


def test_lessons_reach_the_classifier_and_must_not_cost_accuracy():
    row = {**ROW, "answer": "Cab", "truth": "Movies", "why": "it looked like a ride"}
    lesson = "Cinemas are Movies, also ones that were never seen before."
    for answers, kept in ((["Movies"], [lesson]), (["Cab"], [lesson])):
        book = Rulebook()
        model = Script(call("save_lesson", lesson=lesson), call("finish"))
        said = Learner(model, book, lessons=True).revise(HISTORY, TODAY, [row], ACC, refile=lambda rows: answers)
        assert [x["text"] for x in book.lessons] == kept and "replay" in said["check"]
    assert "MISTAKE: the classifier said Cab, because: it looked like a ride" in model.seen[0][1]["content"]
    book = Rulebook()
    was_right = {**row, "answer": "Movies"}
    Learner(Script(call("save_lesson", lesson=lesson), call("finish")), book, lessons=True).revise(
        HISTORY, TODAY, [was_right], ACC, refile=lambda rows: ["Cab"])
    assert book.lessons == []                                                 # it made things worse
    book.learn(lesson)
    model = Script(call("no_suggestion", reason="r"))
    Agent(model, HISTORY, [], [ROW], book=book).investigate(ROW)
    assert lesson in model.seen[0][0]["content"]


def test_without_lessons_the_learner_only_writes_tested_rules():
    row = {**ROW, "answer": "Cab", "truth": "Movies", "why": "it looked like a ride"}
    book, model = Rulebook(), Script(call("finish"))
    said = Learner(model, book).revise(HISTORY, TODAY, [row], ACC, refile=lambda rows: 1 / 0)      # never filed again
    assert said["check"] == "" and book.lessons == []
    assert "save_lesson" not in str(_learner_tools()) and "esson" not in model.seen[0][1]["content"]


def test_lessons_are_limited_and_can_be_replaced():
    book = Rulebook()
    for i in range(30):
        book.learn(f"A lesson about merchants, number {i}.")
    assert len(book.lessons) == 20 and "error" in book.learn("One more lesson that is too many.")
    assert "saved" in book.learn("A better version of the first lesson.", replaces=book.lessons[0]["id"])
    assert len(book.lessons) == 20


def test_learning_from_signed_off_statements_uses_each_row_once(tmp_path):
    run = tmp_path / "runs" / "june"
    run.mkdir(parents=True)
    line = {"zuid": "N1", "descriptor": "KESTREL MATINEE", "amount": 280.0, "date_iso": "2026-07-02", "type": "expense",
            "account_uid": "ACC", "agent": {"status": "suggested", "category": "Cab", "reason": "it looked like a ride"}}
    (run / "staged.jsonl").write_text(json.dumps(line) + "\n")
    (run / "decisions.json").write_text(json.dumps({"N1": {"decision": "approved", "category_uid": "U", "category": "Fun › Movies"}}))
    from core.rulebook import learn
    lesson = call("save_lesson", lesson="Kestrel is a cinema: file its lines as Movies.")
    book = Rulebook(tmp_path / "rulebook.json")
    book.propose({"words": ["kestrel"], "category": "Movies"}, HISTORY, "2026-07-01", ["Movies"], {})
    right = call("suggest_category", category="Movies", confidence="high", reason="r", evidence=["H1"])
    student = Script(lesson, call("finish"))
    out = learn(book, student, Script(right), HISTORY, [], tmp_path / "runs", [], "2026-07-05", lessons=True)
    assert "MISTAKE: the classifier said Cab" in student.seen[0][1]["content"]
    assert (out["new_rows"], out["lessons"], out["revised"]["check"]) == (1, 1, "replay 0 -> 1 of 1")
    again = Rulebook(tmp_path / "rulebook.json")
    assert again.used == ["N1"] and again.lessons == book.lessons
    assert learn(again, Script(), Script(), HISTORY, [], tmp_path / "runs", [], "2026-07-06")["new_rows"] == 0


def test_no_rule_is_written_from_one_row_or_one_day():
    once = [past("KESTREL", "Movies", "2026-05-05")]
    one_day = [past("KESTREL", "Movies", "2026-05-05", z=str(i)) for i in range(6)]
    for history in (once, one_day, HISTORY[:3]):
        assert "not a pattern" in Rulebook().propose({"words": ["kestrel"], "category": "Movies"}, history, TODAY, CATS, ACC)["rejected"]


LUNCH = [past("canteen", "Lunch", f"2026-06-{d:02d}", amount=a) for d, a in
         ((1, 102.0), (2, 142.0), (3, 102.0), (4, 142.0), (5, 102.0), (8, 102.0))]


def test_a_rule_can_be_a_fixed_set_of_amounts_on_working_days():
    book = Rulebook()
    rule = {"words": [], "amounts": [102, 142], "days": "Monday to Friday", "category": "Lunch"}
    assert "saved" in book.propose(rule, LUNCH + HISTORY, TODAY, [*CATS, "Lunch"], ACC)
    line = {"descriptor": "RAZ*QUILLFOODS", "amount": 142.0, "date_iso": "2026-07-02", "type": "expense", "account_uid": "B"}
    assert [r["id"] for r in book.matching(line)] == ["R1"]
    assert book.matching({**line, "date_iso": "2026-07-04"}) == [] and book.matching({**line, "amount": 141.0}) == []
    assert "on Monday to Friday" in book.describe(book.rules[0])


def test_the_learner_is_shown_what_repeats_and_the_email_that_comes_with_it():
    fund = [past("FERNFUND SIP", "Investment", f"2026-0{m}-05", amount=5000.0) for m in range(1, 6)]
    mails = [{"from_addr": "Fern <no-reply@fernfund.example>", "date_iso": f"2026-0{m}-06", "amounts": [5000.0]} for m in range(1, 6)]
    model = Script()
    Learner(model, Rulebook()).study(fund + LUNCH + [past("ONCE ONLY", "Cab", "2026-06-03")], TODAY, [], ACC, mails)
    page = model.seen[0][1]["content"]
    assert "about once a month" in page and "5 came with an email from fernfund.example" in page
    assert "exactly 102 (expense): Lunch 4 of 4, on 4 days" in page and "once" not in page.split("Regular payments")[1].replace("about once", "")
