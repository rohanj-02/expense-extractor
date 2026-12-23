"""tests/test_decide.py — the optional second opinion (core/decide.py), with a scripted decision model."""
from __future__ import annotations

from core.agent import Agent
from core.decide import choose
from tests.test_agent import EMAILS, HISTORY, ROW, Script, call
from web.spotlight import payment


class Odds:
    model = "odds"

    def __init__(self, **odds):
        self.odds, self.asked = odds, []

    def ask(self, state, options):
        assert all(options.values()), "decision models refuse an option without a description"
        self.asked.append(list(options))
        return {c: self.odds.get(c, 0.001) for c in options}


def test_many_categories_are_asked_in_parts_and_the_best_meet_in_a_final_question():
    model, cats = Odds(C40=0.9, C3=0.5), {f"C{i}": "" for i in range(49)}
    assert choose(model, ROW, {"seen": "C48"}, cats) == {"category": "C40", "p": 0.9, "model": "odds"}
    assert model.asked[0][0] == "C48" and [len(x) for x in model.asked] == [24, 23, 2, 14]
    assert {"C40", "C3"} <= set(model.asked[-1])


def test_a_failing_second_model_changes_nothing():
    class Broken(Odds):
        def ask(self, state, options):
            raise OSError("down")
    res = Agent(Script(call("no_suggestion", reason="nothing")), HISTORY, EMAILS, [ROW], decider=Broken()).investigate(ROW)
    assert res["status"] == "no_suggestion" and "second" not in res


def _with(odds, *turns):
    return Agent(Script(*turns), HISTORY, EMAILS, [ROW], decider=odds).investigate(dict(ROW))


def test_it_offers_a_marked_guess_only_when_the_agent_has_nothing():
    res = _with(Odds(Cab=0.6), call("no_suggestion", reason="nothing found"))
    assert (res["status"], res["category"], res["category_uid"], res["confidence"]) == ("suggested", "Cab", "U-CAB", "low")
    assert res["reason"].startswith("Only a guess") and res["evidence"][0]["kind"] == "second opinion"
    assert _with(Odds(Cab=0.2), call("no_suggestion", reason="nothing"))["status"] == "no_suggestion"


def test_it_never_overrules_the_agent_but_a_sure_disagreement_lowers_the_confidence():
    movies = call("suggest_category", category="Movies", confidence="high", reason="r", evidence=["E1"])
    res = _with(Odds(Cab=0.97), movies)
    assert (res["category"], res["confidence"]) == ("Movies", "low") and ["A second model", "Cab, 97% sure"] in payment({**ROW, "agent": res}, "june")["looked"]
    res = _with(Odds(Movies=0.97), movies)
    assert res["confidence"] == "high" and ["A second model", "Agrees, 97% sure"] in payment({**ROW, "agent": res}, "june")["looked"]
