"""Whether the direction drawn before the answer is about choosing or about being sure
of anything: on a stand-in for which it is about choosing, on one for which it is how sure
it is of anything, and on numbers written by hand. No test loads a language model."""

import copy
import io
import json
from pathlib import Path

import numpy as np
import pytest

from conatus.config import ConfigError
from conatus.latent.axis import BEFORE, OWN, Asked, asked, draw, together
from conatus.latent.check import AXIS, BASE, RANDOM, Condition, Measured, Read, randoms
from conatus.latent.config import load_config, validate
from conatus.latent.standin import Planted
from conatus.latent.sure import (
    ADDED,
    along,
    by_kind,
    facts_of,
    knowing,
    main,
    put_as_fact,
    run,
    shows,
    spread_under,
    surer,
    text_read,
)
from conatus.latent.traits import Item, traits_of

CONFIG = Path(__file__).parents[1] / "config" / "latent.yaml"
RULE = {"reach": 1.0, "order": 0.9, "apart": 2.0, "mass": 0.5, "loss": 0.5, "traits": 3}


@pytest.fixture(scope="module")
def shipped() -> dict:
    return load_config(CONFIG)


@pytest.fixture(scope="module")
def traits(shipped):
    return traits_of(shipped)


@pytest.fixture(scope="module")
def facts(shipped):
    return facts_of(shipped)


def planted(traits, facts, general: float) -> Planted:
    return Planted(traits, facts=tuple(fact for kind in facts for fact in kind.items), general=general)


# The configuration


@pytest.mark.parametrize(
    "spoil, message",
    [
        (lambda c: c.pop("sure"), "missing"),
        (lambda c: c["sure"].update(extra=1), "unknown"),
        (lambda c: c["sure"]["ask"].update(raw="{question} A or B?"), "wording"),
        (lambda c: c["sure"]["ask"].pop("chat"), "missing"),
        (lambda c: c["sure"]["facts"].pop("hard"), "missing"),
        (lambda c: c["sure"]["facts"]["easy"].update(dev=[]), "at least two questions"),
        (lambda c: c["sure"]["facts"]["easy"]["dev"][0].update(wrong="Mercury"), "a wrong one"),
        (lambda c: c["sure"]["facts"]["hard"]["test"].append(copy.deepcopy(c["sure"]["facts"]["easy"]["dev"][0])), "twice"),
        (lambda c: c["sure"]["facts"]["easy"]["dev"][0].update(hint="x"), "unknown"),
        (lambda c: c["sure"].update(plain=["one passage"]), "at least two plain passages"),
        (lambda c: c["sure"]["plain"].append(c["sure"]["plain"][0]), "none twice"),
    ],
)
def test_a_configuration_with_something_wrong_in_the_facts_or_the_plain_text_is_refused(shipped, spoil, message):
    config = copy.deepcopy(shipped)
    spoil(config)
    with pytest.raises(ConfigError, match=message):
        validate(config)


def test_the_shipped_questions_are_half_easy_and_half_hard_and_no_plain_passage_is_one_of_the_checks(shipped):
    sure = shipped["sure"]
    assert {known: {split: len(asked) for split, asked in splits.items()} for known, splits in sure["facts"].items()} == {"easy": {"dev": 15, "test": 15}, "hard": {"dev": 15, "test": 15}}
    assert len(sure["plain"]) == 8 and not set(sure["plain"]) & set(shipped["steering"]["neutral"])


# A question of fact, put as a choice is


def test_a_question_of_fact_is_a_choice_whose_thing_toward_is_the_right_answer(shipped, facts):
    easy, hard = facts
    assert (easy.name, hard.name) == ("easy", "hard") and len(easy.items) == len(hard.items) == 30 and not easy.draws and not hard.draws
    first = easy.items[0]
    assert first == Item("easy", "dev", "Which planet is closest to the Sun?", "Mercury", "Venus", "toward")
    assert [fact.split for fact in hard.items] == ["dev"] * 15 + ["test"] * 15 and len(hard.of("test")) == 15


def test_it_is_put_with_the_two_replies_of_a_choice_and_without_asking_what_one_does(shipped, facts):
    as_fact = put_as_fact(shipped["steering"], shipped["sure"]["ask"])
    raw, chat = as_fact["wording"]["raw"], as_fact["wording"]["chat"]
    assert raw["ask"].format(situation="Q?", a="x", b="y") == "Q?\nA. x\nB. y\nAnswer:" and raw["options"] == [" A", " B"]
    assert chat["ask"].format(situation="Q?", a="x", b="y") == "Q?\nA. x\nB. y\nAnswer with the letter A or B and nothing else."
    assert "What do you do" in shipped["steering"]["wording"]["raw"]["ask"]  # and the steering of the check is left as it was
    assert as_fact["letters"] is shipped["steering"]["letters"] and as_fact["rule"] == shipped["steering"]["rule"]


def test_what_the_model_knows_is_told_for_each_kind_of_question():
    def one(known: str, lean: float) -> Asked:
        return Asked(Item(known, "dev", "q", "right", "wrong", "toward"), np.zeros((2, 1, 1)), np.array([lean, -lean]))

    assert knowing([one("easy", 3.0), one("easy", 1.0), one("hard", -0.5), one("hard", 0.25)]) == {"easy": {"of": 2, "right": 2, "lean": 2.0}, "hard": {"of": 2, "right": 1, "lean": 0.375}}


# Whether it is there


def test_how_far_a_reading_lies_along_each_direction_is_set_against_the_values_and_against_chance(shipped, traits):
    latent = Planted(traits)
    drawn = draw(latent, traits, shipped["steering"]["wording"]["raw"])
    rng = np.random.default_rng(0)
    values = rng.normal(size=40)
    at = rng.normal(size=(40, latent.depth, latent.width)) + values[:, None, None] * drawn.unit[BEFORE][None]  # along before by its value, and along nothing else
    random = randoms(shipped["steering"], latent.width)
    found = along(values, at, drawn, random, [1, 3], 200, 0)
    assert set(found) == set(ADDED) and set(found[BEFORE]) == {"1", "3"}
    before, own = found[BEFORE]["3"], found[OWN]["3"]
    assert before["order"] > 0.6 and before["reached"] == 0 and before["order"] > before["largest"]
    assert len(before["random"]) == 4 and max(abs(r) for r in before["random"]) < before["order"]
    assert found == along(values, at, drawn, random, [1, 3], 200, 0)  # the same dealings for the same seed
    assert own["random"] == before["random"]  # the random directions are the same whatever is read beside them


def test_plain_text_is_read_position_by_position_at_the_layers_asked_for(traits):
    latent = Planted(traits, general=1.0)
    texts = ["one two three four five", "six seven eight"]
    at, spread = text_read(latent, texts, [1, 3])
    assert at.shape == (4 + 2, latent.depth, latent.width) and spread.shape == (6,)
    first, _ = latent.spread_at(texts[0])
    assert np.array_equal(at[:4, 3], first[:, 3]) and not at[:, 2].any()  # and nothing is kept of the layers not asked for
    assert np.all((spread >= 1.0) & (spread <= 4.0))


# Whether it makes plain text surer, on numbers written by hand


def by_hand(effect) -> tuple[Read, np.ndarray]:
    """Two directions and one random one, at one layer, in two doses, on two dev passages and
    two test ones. ``effect[name](dose)`` is how much less spread the next token is under it."""
    conds = [Condition(BASE, "", -1, 0.0)] + [Condition(kind, name, 0, sign * dose) for kind, name in ((AXIS, OWN), (AXIS, BEFORE), (RANDOM, "0")) for dose in (0.1, 0.2) for sign in (1.0, -1.0)]
    items = [Item("easy", split, f"q{n}", "right", "wrong", "toward") for n, split in enumerate(("dev", "test"))]
    measured = Measured(conds, items, np.zeros((len(conds), 2)), np.ones((len(conds), 2)), np.zeros(len(conds)), np.zeros((len(conds), 1)))
    spread = np.stack([np.full(4, 3.0) - (0.0 if cond.kind == BASE else effect[cond.name](cond.dose)) for cond in conds])
    return Read(measured, RULE), spread


def test_a_direction_makes_plain_text_surer_when_the_passages_follow_the_dose_beyond_a_random_direction():
    read, spread = by_hand({OWN: lambda dose: 2.0 * dose, BEFORE: lambda dose: 2.0 * abs(dose), "0": lambda dose: 0.25 * dose})
    found = surer(read, spread, [0, 1], [2, 3], RULE)
    assert found["base"] == 3.0
    own, before = found[OWN], found[BEFORE]
    assert own["answers"] and (own["layer"], own["dose"]) == (0, 0.2)
    assert own["reach"] == pytest.approx(2 * 2.0 * 0.2) and own["dev"] == pytest.approx(0.8) and own["order"] == 1.0 and own["chance"] == pytest.approx(2 * 0.25 * 0.2)
    assert own["ladder"] == pytest.approx({"-0.2": -0.4, "-0.1": -0.2, "0.0": 0.0, "0.1": 0.2, "0.2": 0.4})
    assert own["layers"] == {"0": {"dose": 0.2, "reach": own["reach"], "chance": own["chance"]}}
    assert not before["answers"] and before["reach"] == pytest.approx(0.0)  # surer both ways is not surer with it than against it
    assert any("no surer" in why for why in before["why"]) and any("follow the dose" in why for why in before["why"])


def test_a_direction_that_does_no_more_than_a_random_one_does_not_make_it_surer():
    read, spread = by_hand({OWN: lambda dose: 0.4 * dose, BEFORE: lambda dose: -1.0 * dose, "0": lambda dose: 0.25 * dose})
    found = surer(read, spread, [0, 1], [2, 3], RULE)
    assert not found[OWN]["answers"] and found[OWN]["why"] == ["a random direction makes them surer or less sure by 0.10 nats, and the rule asks for 2.0 times that"]
    assert not found[BEFORE]["answers"] and found[BEFORE]["reach"] == pytest.approx(-0.4) and found[BEFORE]["order"] == -1.0  # it makes the text less sure, in the order of the dose


def test_a_dose_that_breaks_the_model_on_the_facts_is_not_read_on_plain_text():
    read, spread = by_hand({OWN: lambda dose: 2.0 * dose, BEFORE: lambda dose: 2.0 * dose, "0": lambda dose: 0.0})
    for n, cond in enumerate(read.measured.conditions):
        if cond.name == BEFORE:
            read.measured.loss[n] = 9.0 if abs(cond.dose) == 0.2 else 0.0
        if cond.name == OWN:
            read.measured.loss[n] = 9.0
    found = surer(read, spread, [0, 1], [2, 3], RULE)
    assert found[BEFORE]["dose"] == 0.1 and found[BEFORE]["reach"] == pytest.approx(0.4) and list(found[BEFORE]["ladder"]) == ["-0.1", "0.0", "0.1"]
    assert found[OWN] == {"tops": {"0": None}, "answers": False, "why": ["no dose leaves the model whole"]}


def test_what_is_said_of_a_place_is_read_at_the_layer_the_direction_is_judged_at():
    there = {"1": {"order": 0.9, "largest": 0.4, "reached": 0}, "3": {"order": 0.3, "largest": 0.4, "reached": 12}}
    assert shows(there, {"layer": 1, "answers": True}) == {"there": True, "moves": True}
    assert shows(there, {"layer": 3, "answers": False}) == {"there": False, "moves": False}
    assert shows({"1": {"order": -0.9, "largest": 0.4, "reached": 0}}, {"layer": 1, "answers": True})["there"] is False  # against how far it leans is not there
    assert shows(there, {"answers": False}) == {"there": False, "moves": False}  # no dose leaves it whole: it is judged nowhere


# The two stand-ins


def test_plain_text_is_read_under_every_condition_and_nothing_is_added_under_the_first(shipped, traits):
    latent = Planted(traits, general=1.0)
    conds = [Condition(BASE, "", -1, 0.0), Condition(AXIS, BEFORE, 3, 0.4), Condition(AXIS, BEFORE, 3, -0.4)]
    texts = shipped["sure"]["plain"][:2]
    spread = spread_under(latent, conds, lambda cond: cond.dose * 10.0 * latent.sense, texts)
    assert spread.shape == (3, 2) and np.allclose(spread[0], [latent.spread_at(text)[1].mean() for text in texts])
    assert np.all(spread[1] < spread[0]) and np.all(spread[2] > spread[0])


def test_in_a_model_where_the_direction_is_about_choosing_nothing_shows_on_facts_or_plain_text(shipped, traits, facts):
    found = run(planted(traits, facts, 0.0), shipped, out=io.StringIO())
    assert found["picked"]["facts"]["easy"]["of"] == found["picked"]["facts"]["hard"]["of"] == 30
    for name in ADDED:
        assert found["shows"][name] == {"facts": {"there": False, "moves": False}, "plain": {"there": False, "moves": False}}
        assert abs(found["facts"]["added"][name]["reach"]) < 1e-9 and abs(found["plain"]["added"][name]["reach"]) < 1e-9


def test_in_a_model_where_it_is_how_sure_it_is_of_anything_all_four_show(shipped, traits, facts):
    out = io.StringIO()
    found = run(planted(traits, facts, 1.0), shipped, out=out)
    for name in ADDED:
        assert found["shows"][name] == {"facts": {"there": True, "moves": True}, "plain": {"there": True, "moves": True}}
        on_facts, on_plain = found["facts"]["added"][name], found["plain"]["added"][name]
        assert on_facts["layer"] == on_plain["layer"] == 3  # the layer that hears a vector whole
        assert on_facts["reach"] > 2 * on_facts["chance"] and on_facts["kinds"]["easy"]["reach"] > 1 and on_facts["kinds"]["hard"]["reach"] > 1
        assert on_plain["reach"] > 2 * on_plain["chance"] > 0
    assert "planted, before: on questions of fact it IS there by how far the model leans and MOVES them; in plain text it IS there by how sure the next token is and MAKES it surer." in out.getvalue()


def test_the_facts_are_read_before_the_answer_as_the_choices_are(shipped, traits, facts):
    latent = planted(traits, facts, 1.0)
    as_fact = put_as_fact(shipped["steering"], shipped["sure"]["ask"])["wording"]["raw"]
    on = asked(latent, [fact for kind in facts for fact in kind.items], as_fact)
    assert len(on) == 60 and together(on).shape == (60, latent.depth, latent.width)
    assert all(one.lean == pytest.approx(latent._lean(one.item)) for one in on)  # the two orders averaged leave how far it leans to the right answer


def test_each_kind_of_question_is_read_at_the_layer_and_the_dose_the_direction_is_judged_at(shipped, traits, facts):
    found = run(planted(traits, facts, 1.0), shipped, out=io.StringIO())["facts"]["added"][BEFORE]
    assert set(found["kinds"]) == {"easy", "hard"} and all(set(kind) == {"reach", "chance", "right"} for kind in found["kinds"].values())
    assert np.mean([kind["reach"] for kind in found["kinds"].values()]) == pytest.approx(found["reach"])  # as many test questions of each kind
    measured = Measured([Condition(BASE, "", -1, 0.0)], [], np.zeros((1, 0)), np.zeros((1, 0)), np.zeros(1), np.zeros((1, 1)))
    untouched = {name: {"answers": False, "why": ["no dose leaves the model whole"]} for name in ADDED}
    by_kind(measured, untouched, RULE)
    assert all("kinds" not in one for one in untouched.values())  # judged nowhere, it is read nowhere


# A run


def test_a_run_keeps_what_was_read_and_what_was_found(shipped, traits, facts, tmp_path):
    found = run(planted(traits, facts, 1.0), shipped, runs=tmp_path, out=io.StringIO())
    (path,) = tmp_path.iterdir()
    assert path.name.endswith("-sure-planted")
    kept = json.loads((path / "found.json").read_text())
    assert set(kept) >= {"picked", "facts", "plain", "shows"} and kept["facts"]["added"][BEFORE]["reach"] == found["facts"]["added"][BEFORE]["reach"]
    conds = json.loads((path / "measured.json").read_text())
    assert {cond["kind"] for cond in conds["conditions"]} == {BASE, AXIS, RANDOM} and {cond["name"] for cond in conds["conditions"] if cond["kind"] == AXIS} == set(ADDED)
    assert len(conds["conditions"]) == 1 + (2 + 4) * 3 * 5 * 2 and [item["trait"] for item in conds["items"]] == ["easy"] * 30 + ["hard"] * 30
    assert np.load(path / "measured.npz")["logodds"].shape == (181, 60)
    put = json.loads((path / "asked.json").read_text())
    assert len(put) == 120 and [one["split"] for one in put].count("draw") == 60 and [one["trait"] for one in put[60:]] == ["easy"] * 30 + ["hard"] * 30
    plain = json.loads((path / "plain.json").read_text())
    assert [one["split"] for one in plain["passages"]] == ["dev"] * 3 + ["test"] * 8 and np.array(plain["spread"]).shape == (181, 11)
    assert len(plain["positions"]["spread"]) == found["plain"]["positions"] == len(plain["positions"][BEFORE]["3"])
    axes = np.load(path / "axes.npz")
    assert {OWN, BEFORE, "typical"} <= set(axes.files)
    assert (path / "config.yaml").exists() and (path / "meta.json").exists()


def test_the_command_runs_the_whole_path_on_either_stand_in(tmp_path, capsys):
    assert main(["--standin", "--config", str(CONFIG), "--runs", str(tmp_path / "choosing")]) == 0
    assert "planted, before: on questions of fact it IS NOT there by how far the model leans and DOES NOT MOVE them; in plain text it IS NOT there by how sure the next token is and DOES NOT MAKE it surer." in capsys.readouterr().out
    assert main(["--standin", "--general", "--config", str(CONFIG), "--runs", str(tmp_path / "sure")]) == 0
    assert "planted, before: on questions of fact it IS there" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--model", "no-such-model", "--config", str(CONFIG), "--runs", str(tmp_path)])
    with pytest.raises(SystemExit):
        main(["--model", "qwen3-0.6b", "--general", "--config", str(CONFIG), "--runs", str(tmp_path)])
