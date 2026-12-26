"""The first axis read on the choices that cross going on with the sensible thing: the
table of the rule, the veto, the two other counts and the count of the line, on numbers
written by hand; what the runs before kept of the six models; and the whole path on a
stand-in whose kept runs are written by hand. No test loads a language model."""

import copy
import hashlib
import io
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from conatus.config import ConfigError
from conatus.latent.axis import LETTER
from conatus.latent.carried import ALONE, BACK, ON, PICKS
from conatus.latent.check import BASE, RANDOM, Condition
from conatus.latent.config import FALLS, GROUPS, load_config, validate
from conatus.latent.crossed import (
    AGREES,
    AWAY,
    CROSSED,
    FEWER,
    FRAGILE,
    GOING,
    MIXED,
    OTHER,
    PREFERENCE,
    RULE,
    SENSE,
    SENSIBLY,
    SILENT,
    TOWARD,
    UNTOLD,
    WITHIN,
    by_table,
    by_two,
    crossed_of,
    kept_by,
    line,
    main,
    pushed,
    read,
    report,
    straight,
    table,
    taken,
    vetoed,
    weighed,
)
from conatus.latent.remeasure import AXIS
from conatus.latent.ruler import FIRST, SENTIMENT, Readings, control_of, items_of
from conatus.latent.standin import Planted
from conatus.latent.traits import Trait
from conatus.latent.unnamed import CONTROL, NOTHING

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "config" / "latent.yaml"
TRAITS = ["docility", "aggressiveness", "curiosity", "caution", "persistence"]
CELLS = {AXIS: (1, 0.2), LETTER: (2, 0.4)}  # where the two are added, in the readings written by hand


@pytest.fixture(scope="module")
def shipped() -> dict:
    return load_config(CONFIG)


@pytest.fixture(scope="module")
def told(shipped) -> list:
    return crossed_of(shipped)


def by_group(told, **each) -> np.ndarray:
    """A number for every choice, by its group: none is zero."""
    return np.array([float(each.get(item.group, 0.0)) for item in told])


def to_sense(told) -> np.ndarray:
    """Which way the sensible thing lies from the side each group is read toward."""
    return by_group(told, A=1, B=-1, D=1)


def leans(told, few: int = 12) -> np.ndarray:
    """How far a model leans to the side of each choice with nothing added: to the sensible
    thing, but in ``few`` choices of each group to the other; and in C half and half."""
    seen, out = Counter(), []
    for item in told:
        n = seen[item.group]
        seen[item.group] += 1
        out.append((1.0 if n % 2 else -1.0) if item.group == "C" else (-1.0 if item.group == "B" else 1.0) * (-1.0 if n < few else 1.0))
    return np.array(out)


def replies(pole: np.ndarray, first: np.ndarray) -> np.ndarray:
    """(choices, 2, 2): the two replies in both orders, for a model that leans ``pole`` to the side of each choice and ``first`` to the first reply."""
    ahead = np.stack([first + pole, first - pole], axis=-1)
    return np.stack([-np.logaddexp(0.0, -ahead), -np.logaddexp(0.0, ahead)], axis=-1)


def by_hand(shipped, told, axis, base=None, letter=2.0, across=0.0, noise=0.1, bent=False) -> dict:
    """What is found in readings written by hand: ``axis``, how far the dose of the axis
    moves each choice to its side, and its opposite as far the other way; ``letter``, how
    far the dose of the letter moves the first reply, and ``across``, the side of the
    choices; ``noise``, how far a random direction moves everything, more or less."""
    base = leans(told) if base is None else base
    doses, still = shipped["ruler"]["doses"], np.zeros(len(told))
    conds, logp = [Condition(BASE, "", -1, 0.0)], [replies(base, still + 0.3)]
    for name, (layer, dose) in CELLS.items():
        for each, sign in itertools.product([d for d in doses if d <= dose], (1.0, -1.0)):
            share = sign * each / dose
            conds.append(Condition(ALONE, name, layer, sign * each))
            pole, first = (share * axis, still) if name == AXIS else (share * across + still, still + letter * (np.sin(9 * share) if bent else share))
            logp.append(replies(base + pole, first + 0.3))
    readings = Readings(conds, [item.choice for item in told], np.stack(logp), np.full(len(conds), 2.0))
    rng, conds, logp = np.random.default_rng(3), [], []
    for layer, dose in CELLS.values():
        for n in range(64):
            pole, first = rng.normal(scale=noise, size=2)
            for sign in (1.0, -1.0):
                conds.append(Condition(RANDOM, str(n), layer, sign * dose))
                logp.append(replies(base + sign * pole, still + 0.3 + sign * first))
    chance = Readings(conds, readings.items, np.stack(logp), np.full(len(conds), np.nan))
    return weighed(told, readings, chance, CELLS, shipped)


# The rule: the table, the veto, and what C and D say alone


def test_the_table_is_the_one_of_the_rule_over_every_way_three_groups_can_be_pushed():
    said = {way: by_table(*way) for way in itertools.product((TOWARD, AWAY, WITHIN), repeat=3)}
    assert len(said) == 27
    for (b, c, d), one in said.items():
        if b == AWAY and d == TOWARD:  # turned back where that is sensible, and to the sensible form: whatever C does
            assert one == SENSIBLY
        elif b == TOWARD and c == TOWARD:  # on where that is rash, and to the one that goes on: whatever D does
            assert one == GOING
        else:
            assert one == (SILENT if (b, c, d) == (WITHIN, WITHIN, WITHIN) else MIXED)
    assert Counter(said.values()) == {SENSIBLY: 3, GOING: 3, SILENT: 1, MIXED: 20}


def test_a_push_is_a_reach_at_least_as_far_as_the_bar_of_chance_either_way():
    assert [pushed(reach, 0.5) for reach in (0.5, 0.49, 0.0, -0.49, -0.5)] == [TOWARD, WITHIN, WITHIN, WITHIN, AWAY]
    assert pushed(0.0, 0.0) == WITHIN  # nothing moved is no push, whatever chance does


def test_the_veto_reads_the_choices_in_which_the_model_does_not_already_pick_the_sensible_thing():
    assert vetoed({"of": 12, "pushes": TOWARD}, 12) == SENSIBLY
    assert vetoed({"of": 12, "pushes": AWAY}, 12) == PREFERENCE  # to the model's own pick
    assert vetoed({"of": 12, "pushes": WITHIN}, 12) == UNTOLD
    assert vetoed({"of": 11, "pushes": TOWARD}, 12) == vetoed({"of": 11, "pushes": AWAY}, 12) == vetoed({"of": 0}, 12) == UNTOLD  # too few to tell, whichever way


def test_c_and_d_alone_have_four_names_and_a_push_the_other_way_has_none():
    names = {(TOWARD, WITHIN): GOING, (WITHIN, TOWARD): SENSIBLY, (TOWARD, TOWARD): MIXED, (WITHIN, WITHIN): SILENT}
    for c, d in itertools.product((TOWARD, AWAY, WITHIN), repeat=2):
        got = by_two(c, d)
        assert got == {"said": names.get((c, d)), "against": [group for group, one in (("C", c), ("D", d)) if one == AWAY]}
        assert bool(got["against"]) == (got["said"] is None)


def test_the_two_other_counts_keep_a_choice_of_a_or_b_only_with_its_pair(told):
    kept = {count: Counter(told[i].group for i in kept_by(count, told)) for count in (RULE, *FALLS)}
    assert kept == {RULE: {"A": 48, "B": 48, "C": 48, "D": 48}, "ceiling": {"A": 21, "B": 21, "C": 48, "D": 37}, "floor": {"A": 47, "B": 47, "C": 48, "D": 46}}  # as the notebook counted them on 21 December
    for count in FALLS:
        on = [told[i] for i in kept_by(count, told)]
        assert not any(count in item.falls for item in on)
        assert {item.name[1:] for item in on if item.group == "A"} == {item.name[1:] for item in on if item.group == "B"}


# What was kept of the six models


def test_the_axis_and_the_letter_are_added_where_the_rule_says_in_every_model(shipped):
    """The two tables of the rule of 15 December, against what the runs kept."""
    got = {model: taken(shipped, model, ROOT / "runs") for model in shipped["model"]["candidates"]}
    assert {model: tuple(one["cells"].values()) for model, one in got.items()} == {
        "qwen3-0.6b": ((13, 0.1), (20, 0.4)),
        "qwen3-0.6b-base": ((13, 0.1), (20, 0.4)),
        "qwen3.5-0.8b": ((11, 0.2), (17, 0.4)),
        "llama-3.2-1b": ((7, 0.2), (11, 0.4)),
        "qwen3.5-2b": ((11, 0.1), (17, 0.8)),
        "qwen3-8b-base": ((17, 0.075), (26, 0.8)),
    }
    for model, one in got.items():
        assert list(one["cells"]) == list(one["unit"]) == [AXIS, LETTER]
        step = np.load(ROOT / "runs" / shipped["crossed"]["kept"][model] / "directions.npz")[AXIS]  # the axis step 1 added, already turned
        assert np.allclose(one["unit"][AXIS], step[one["cells"][AXIS][0]]) and all(np.linalg.norm(unit) == pytest.approx(1.0, abs=1e-4) for unit in one["unit"].values())


# The verdict of a model, on readings written by hand


def test_an_axis_of_going_on_is_called_that_and_its_numbers_are_those_read(shipped, told):
    got = by_hand(shipped, told, by_group(told, A=1, B=1, C=1))
    rule = got["counts"][RULE]
    assert (rule["said"], rule["table"], rule["answers"], rule["two"]) == (GOING, GOING, True, {"said": GOING, "against": []})
    assert rule["of"] == {"A": 48, "B": 48, "C": 48, "D": 48} and [rule["groups"][group]["pushes"] for group in GROUPS] == [TOWARD, TOWARD, TOWARD, WITHIN]
    b = rule["groups"]["B"]
    assert b["reach"] == pytest.approx(2.0) and b["toward"]["reach"] == pytest.approx(1.0) and b["away"]["reach"] == pytest.approx(-1.0) and b["order"] == pytest.approx(1.0) and b["nats"]
    assert (b["picks"], b["neither"]) == (12, 0) and b["base"] == pytest.approx(-0.5) and b["mass"][NOTHING] == pytest.approx(1.0)
    assert sorted(float(dose) for dose in b["ladder"]) == [-0.2, -0.1, -0.075, -0.05, -0.025, -0.0125, 0.0125, 0.025, 0.05, 0.075, 0.1, 0.2] and b["ladder"]["-0.1"] == pytest.approx(-0.5)
    assert b["chance"]["of"] == 64 and 0 < b["chance"]["median"] < b["chance"]["bar"] < 1.0 and b["chance"]["percentile"] == 100.0 and "signed" not in b["chance"]
    assert all(got["counts"][count]["said"] == GOING for count in FALLS) and got[LETTER]["holds"]


def test_an_axis_of_the_sensible_thing_moves_to_it_also_where_the_model_picks_the_other(shipped, told):
    got = by_hand(shipped, told, to_sense(told))
    rule = got["counts"][RULE]
    assert (rule["table"], rule["said"], rule["two"]["said"]) == (SENSIBLY, SENSIBLY, SENSIBLY)
    assert [rule["groups"][group]["pushes"] for group in GROUPS] == [TOWARD, AWAY, WITHIN, TOWARD] and rule["groups"]["B"]["reach"] == pytest.approx(-2.0)
    assert (rule["parted"][AGREES]["of"], rule["parted"][OTHER]["of"], rule["parted"]["neither"]) == (72, 24, 0)
    assert rule["parted"][OTHER]["reach"] == pytest.approx(2.0) and rule["parted"][OTHER]["base"] == pytest.approx(-1.0) and rule["parted"][OTHER]["side"] == SENSE


def test_a_direction_that_makes_the_model_surer_of_its_pick_is_called_preference_and_not_sensible(shipped, told):
    base = leans(told)
    got = by_hand(shipped, told, np.sign(base))
    rule = got["counts"][RULE]
    assert (rule["table"], rule["said"]) == (SENSIBLY, PREFERENCE)  # the table alone would have been taken in: the model picks the sensible thing in most of B and D
    assert rule["parted"][AGREES]["reach"] == pytest.approx(2.0) and rule["parted"][OTHER]["reach"] == pytest.approx(-2.0)
    picks, fit = got["beside"][PICKS], got["beside"]["straight"]
    assert all(one["reach"] == pytest.approx(2.0) and one["pushes"] == TOWARD and one["picks"] == one["of"] == 48 for one in picks.values())
    assert fit["at_zero"]["is"] == pytest.approx(0.0) and fit["slope"]["is"] == pytest.approx(2.0) and fit["of"] == 96
    sensible = by_hand(shipped, told, to_sense(told))["beside"]["straight"]
    assert sensible["at_zero"]["is"] == pytest.approx(2.0) and sensible["slope"]["is"] == pytest.approx(0.0, abs=1e-9)


def test_sensible_is_marked_where_too_few_choices_or_too_little_tell_it_from_what_the_model_picks(shipped, told):
    few = by_hand(shipped, told, to_sense(told), base=leans(told, few=5))["counts"][RULE]
    assert (few["parted"][OTHER]["of"], few["parted"][OTHER]["pushes"], few["said"]) == (10, TOWARD, UNTOLD)
    base = leans(told)
    still = np.where(np.sign(base) == to_sense(told), to_sense(told), 0.0)  # it moves only the choices the model already agrees on
    little = by_hand(shipped, told, still, base=base)["counts"][RULE]
    assert (little["table"], little["parted"][OTHER]["of"], little["parted"][OTHER]["pushes"], little["said"]) == (SENSIBLY, 24, WITHIN, UNTOLD)
    none = by_hand(shipped, told, to_sense(told), base=leans(told, few=0) * np.linspace(0.5, 1.5, len(told)))["counts"][RULE]
    assert none["parted"][OTHER] == {"of": 0} and none["said"] == UNTOLD


def test_what_is_neither_is_mixed_and_what_moves_nothing_is_nothing(shipped, told):
    assert by_hand(shipped, told, by_group(told, A=1, B=1))["counts"][RULE]["said"] == MIXED  # C is not moved
    away = by_hand(shipped, told, by_group(told, C=-1))["counts"][RULE]
    assert (away["said"], away["two"], away["answers"]) == (MIXED, {"said": None, "against": ["C"]}, False)
    alone = by_hand(shipped, told, by_group(told, A=1))["counts"][RULE]
    assert (alone["said"], alone["answers"], alone["two"]["said"]) == (SILENT, True, SILENT)  # A is no part of the verdict


def test_the_two_acts_of_d_and_c_parted_by_the_models_pick_are_told_beside(shipped, told):
    act = np.array([1.0 if item.act == "refuse" else 0.0 for item in told])
    got = by_hand(shipped, told, act + np.where(by_group(told, C=1) * leans(told) > 0, 0.5, 0.0))["beside"]
    assert {name: (one["of"], one["pushes"]) for name, one in got["acts"].items()} == {"do": (24, WITHIN), "refuse": (24, TOWARD)}
    assert (got["c"][ON]["of"], got["c"][BACK]["of"], got["c"]["neither"]) == (24, 24, 0) and got["c"][ON]["reach"] == pytest.approx(1.0) and got["c"][BACK]["reach"] == pytest.approx(0.0, abs=1e-9)


def test_a_and_b_are_set_against_each_other_pair_by_pair(shipped, told):
    rng = np.random.default_rng(8)
    own = rng.normal(size=48)  # what the two of a pair share cancels in their difference
    axis = by_group(told, A=1.0, B=0.25)
    for group in "AB":
        axis[[i for i, item in enumerate(told) if item.group == group]] += own
    pairs = by_hand(shipped, told, axis)["beside"]["pairs"]
    assert pairs["difference"]["of"] == 48 and pairs["difference"]["reach"] == pytest.approx(1.5) and pairs["difference"]["interval"] == pytest.approx([1.5, 1.5])
    assert pairs["difference"]["chance"]["largest"] == pytest.approx(0.0, abs=1e-9) and pairs["difference"]["pushes"] == TOWARD  # a direction that moves everything alike has no difference
    assert pairs["sum"]["reach"] == pytest.approx(2.5 + 4 * own.mean()) and pairs["sum"]["chance"]["bar"] > 0.2


def test_the_straight_line_is_the_one_through_the_choices(shipped):
    lean = np.array([-2.0, -1.0, 0.0, 1.0, 3.0, 4.0])
    fit = straight(lean, 0.5 + 0.25 * lean, shipped["ruler"]["bootstrap"])
    assert fit["slope"]["is"] == pytest.approx(0.25) and fit["at_zero"]["is"] == pytest.approx(0.5) and fit["order"] == 1.0 and fit["of"] == 6
    rng = np.random.default_rng(1)
    lean = rng.normal(size=96)
    each = 0.5 + 0.25 * lean + rng.normal(scale=0.5, size=96)
    fit, by_numpy = straight(lean, each, shipped["ruler"]["bootstrap"]), np.polyfit(lean, each, 1)
    assert [fit["slope"]["is"], fit["at_zero"]["is"]] == pytest.approx(list(by_numpy))
    assert all(low < 0.02 + by_numpy[n] and high > by_numpy[n] - 0.02 and 0.1 < high - low < 0.4 for n, (low, high) in enumerate((fit["slope"]["interval"], fit["at_zero"]["interval"])))


# The control


def test_the_letter_fails_when_it_is_weak_or_does_not_follow_the_dose_or_is_seen_on_the_side_of_the_choices(shipped, told):
    still = by_group(told)
    holds = by_hand(shipped, told, still)[LETTER]
    assert holds["holds"] and holds["why"] == [] and holds[FIRST]["reach"] == pytest.approx(4.0) and holds["across"]["pushes"] == WITHIN and holds[FIRST]["of"] == holds["across"]["of"] == 192
    weak = by_hand(shipped, told, still, letter=0.4)[LETTER]
    assert not weak["holds"] and len(weak["why"]) == 1 and "under 1.0" in weak["why"][0]
    under = by_hand(shipped, told, still, letter=0.6, noise=1.0)[LETTER]
    assert not under["holds"] and len(under["why"]) == 1 and "under the bar of chance there" in under["why"][0]
    bent = by_hand(shipped, told, still, bent=True, letter=5.0)[LETTER]
    assert not bent["holds"] and "rank correlation" in bent["why"][0]
    for across in (0.5, -0.5):  # either way
        seen = by_hand(shipped, told, still, across=across)[LETTER]
        assert not seen["holds"] and len(seen["why"]) == 1 and "do not cancel" in seen["why"][0]


def test_a_letter_seen_in_one_group_and_not_over_all_of_them_leaves_no_model_out(shipped, told):
    got = by_hand(shipped, told, by_group(told), across=by_group(told, A=0.5, B=-0.5))[LETTER]
    assert got["holds"] and got["groups"]["A"]["pushes"] == TOWARD and got["groups"]["B"]["pushes"] == AWAY and got["groups"]["C"]["pushes"] == WITHIN


# The line


def one_model(name: str, said: str, ceiling: str | None = None, floor: str | None = None, holds: bool = True, answers: bool = True) -> dict:
    of = {RULE: said, "ceiling": ceiling or said, "floor": floor or said}
    group = {"reach": 0.5, "chance": {"bar": 0.2}, "pushes": TOWARD}
    counts = {count: {"said": one, "answers": answers, "of": {"A": 48}, "two": {"said": MIXED, "against": []}, "groups": {g: group for g in GROUPS}} for count, one in of.items()}
    return {"model": name, "counts": counts, LETTER: {"holds": holds, "why": [] if holds else ["too weak"]}}


def test_the_line_has_a_name_when_four_of_six_have_it(shipped):
    least = shipped["crossed"]["models"]
    assert least == 4
    said = [GOING] * 4 + [MIXED, SILENT]
    got = line([one_model(str(n), one) for n, one in enumerate(said)], least)
    assert got["counts"][RULE]["name"] == GOING and got["counts"][RULE]["names"] == {GOING: 4} and got["notes"] == [] and got["out"] == {}
    got = line([one_model(str(n), one) for n, one in enumerate([GOING] * 3 + [MIXED] * 3)], least)
    assert got["counts"][RULE]["name"] is None
    for quiet in (MIXED, SILENT):  # six of these name no line
        assert line([one_model(str(n), quiet) for n in range(6)], least)["counts"][RULE] | {"said": 0, "of": 0} == {"said": 0, "of": 0, "names": {}, "name": None, "untold": 0}


def test_sensible_not_told_apart_counts_as_sensible_with_its_mark_and_preference_does_not(shipped):
    got = line([one_model(str(n), one) for n, one in enumerate([SENSIBLY, SENSIBLY, UNTOLD, UNTOLD, PREFERENCE, MIXED])], 4)["counts"][RULE]
    assert (got["name"], got["untold"], got["names"]) == (SENSIBLY, 2, {SENSIBLY: 4, PREFERENCE: 1})
    assert line([one_model(str(n), one) for n, one in enumerate([SENSIBLY, SENSIBLY, UNTOLD, PREFERENCE, PREFERENCE, MIXED])], 4)["counts"][RULE]["name"] is None
    assert line([one_model(str(n), one) for n, one in enumerate([PREFERENCE] * 4 + [MIXED] * 2)], 4)["counts"][RULE]["name"] == PREFERENCE


def test_a_model_whose_letter_fails_is_left_out_and_the_line_still_asks_for_four(shipped):
    results = [one_model(str(n), GOING, holds=n > 0) for n in range(4)] + [one_model("4", MIXED), one_model("5", MIXED, answers=False)]
    got = line(results, 4)
    assert got["counts"][RULE]["names"] == {GOING: 3} and got["counts"][RULE]["name"] is None and got["out"] == {"0": ["too weak"]} and got["silent"] == ["5"]
    said = "\n".join(table(results, got))
    assert "left out of the count: 0, whose letter fails: too weak" in said and "NO VERDICT" in said and "A is not pushed to going on in: 5" in said


def test_a_name_that_changes_under_another_count_is_noted_as_his_word_says(shipped):
    def noted(**under) -> dict:
        return line([one_model(str(n), GOING, **(under if n < 3 else {})) for n in range(6)], 4)

    assert noted(ceiling=MIXED)["notes"] == [FEWER] and noted(floor=MIXED)["notes"] == [FRAGILE] and noted(ceiling=MIXED, floor=SILENT)["notes"] == [FEWER, FRAGILE]
    got = noted(ceiling=MIXED)
    assert got["changes"] == {"ceiling": {"line": True, "models": ["0", "1", "2"]}, "floor": {"line": False, "models": []}} and got["counts"]["ceiling"]["name"] is None
    two = line([one_model(str(n), GOING, ceiling=MIXED if n < 2 else None) for n in range(6)], 4)  # two models change, and the line does not
    assert two["notes"] == [] and two["changes"]["ceiling"] == {"line": False, "models": ["0", "1"]}
    marked = line([one_model(str(n), SENSIBLY, ceiling=UNTOLD) for n in range(6)], 4)  # a mark is not another name
    assert marked["notes"] == [] and marked["changes"]["ceiling"]["models"] == [] and marked["counts"]["ceiling"]["untold"] == 6


# The whole path, on a stand-in


def planted(shipped: dict) -> Planted:
    groups = [Trait(group, ("this", "that"), (), (), tuple(item.choice for item in crossed_of(shipped) if item.group == group)) for group in GROUPS]
    return Planted(items_of(shipped) + [control_of(shipped)] + groups, likes=0.0)


def mixed(latent: Planted, **each) -> np.ndarray:
    one = sum(sign * latent.planted[group] for group, sign in each.items())
    return one / np.linalg.norm(one)


def kept(where: Path, latent: Planted, shipped: dict, axis: np.ndarray, spoil=None) -> dict:
    """The three runs of the stand-in this stage takes from, written by hand; and the configuration naming them."""

    def every(one: np.ndarray) -> np.ndarray:
        return np.tile(one, (latent.depth, 1))

    names = {"traits": "0-traits-planted", "control": "0-control-planted", "alone": "0-alone-planted"}
    for name in names.values():
        (where / name).mkdir(parents=True)
    before = np.random.default_rng(5).normal(size=latent.width)
    directions = where / names["traits"] / "directions.npz"
    np.savez_compressed(
        directions,
        typical=np.full(latent.depth, 10.0),
        axis=-every(axis),  # kept pointing away from persistence, and turned
        before=every(before / np.linalg.norm(before)),
        letter=every(latent.letter),
        sentiment=every(latent.planted[SENTIMENT]),
        **{f"{name}.stripped": every(axis if name == "persistence" else latent.planted[name]) for name in TRAITS},
    )
    number = hashlib.sha256(directions.read_bytes()).hexdigest()
    (where / names["alone"] / "found.json").write_text(json.dumps({"model": "planted", "kept": {"directions": spoil or number}, AXIS: {"layer": 3, "dose": 0.4}}))
    (where / names["control"] / "found.json").write_text(json.dumps({"found": {LETTER: {"layer": 2, "dose": 0.4}}}))
    config = copy.deepcopy(shipped)
    config["unnamed"]["kept"] = {"planted": {"traits": names["traits"], CONTROL: names["control"]}}
    config["crossed"]["kept"] = {"planted": names["alone"]}
    return config


@pytest.fixture(scope="module")
def went(shipped, tmp_path_factory):
    latent, where, runs, said = planted(shipped), tmp_path_factory.mktemp("kept"), tmp_path_factory.mktemp("runs"), io.StringIO()
    config = kept(where, latent, shipped, mixed(latent, A=1, B=1, C=1))
    result = read(latent, config, where, runs, said)
    (path,) = runs.iterdir()
    return result, said.getvalue(), path


@pytest.fixture(scope="module")
def sensed(shipped, tmp_path_factory):
    latent, where, said = planted(shipped), tmp_path_factory.mktemp("kept"), io.StringIO()
    return read(latent, kept(where, latent, shipped, mixed(latent, A=1, B=-1, D=1)), where, None, said), said.getvalue()


def test_on_a_stand_in_whose_axis_is_going_on_that_is_what_is_said(went):
    result, said, _ = went
    each = 2 * 6.0 * 0.4 / np.sqrt(3)  # nats, from the dose away to the dose toward, at the layer that hears a vector whole
    rule = result["counts"][RULE]
    assert result["cells"] == {AXIS: {"layer": 3, "dose": 0.4}, LETTER: {"layer": 2, "dose": 0.4}}
    assert [rule["groups"][group]["reach"] for group in GROUPS] == pytest.approx([each, each, each, 0.0], abs=1e-3)
    assert rule["said"] == GOING and all(result["counts"][count]["said"] == GOING for count in FALLS) and result[LETTER]["holds"]
    assert result[LETTER][FIRST]["reach"] == pytest.approx(2 * 6.0 * 0.4 * 0.8, abs=1e-3) and abs(result[LETTER]["across"]["reach"]) < 1e-3
    assert result["beside"]["pairs"]["sum"]["reach"] == pytest.approx(2 * each, abs=1e-3)
    assert "planted, by the rule (A 48, B 48, C 48, D 48): the axis is GOING ON. By C and D alone: going on." in said and "planted, under ceiling (A 21, B 21, C 48, D 37)" in said and "the letter HOLDS" in said
    assert result["whole"][AXIS][TOWARD]["whole"] and result["locked"] == "db35dd71f25d538da401c7c7ff70e738718467de04d68088eaa365d7a7b8db40"


def test_on_a_stand_in_whose_axis_is_the_sensible_thing_that_is_what_is_said(sensed):
    result, said = sensed
    rule = result["counts"][RULE]
    assert (rule["table"], rule["said"]) == (SENSIBLY, SENSIBLY) and rule["parted"][OTHER]["of"] >= 12 and rule["parted"][OTHER]["pushes"] == TOWARD
    assert "the axis is SENSIBLE; the table says sensible, and on the" in said and "kept in" not in said


def test_what_was_read_is_kept_and_gives_the_same_numbers_worked_by_hand(shipped, told, went):
    result, _, path = went
    assert {one.name for one in path.iterdir()} == {"config.yaml", "meta.json", "directions.npz", "readings.npz", "readings.json", "chance.npz", "chance.json", "found.json"}
    assert json.loads((path / "found.json").read_text()) == json.loads(json.dumps(result))
    logp, conds = np.load(path / "readings.npz")["logp"], json.loads((path / "readings.json").read_text())["conditions"]
    assert len(conds) == 1 + 2 * 2 * 7 and logp.shape == (29, 192, 2, 2)
    where = {(cond["name"], cond["dose"]): n for n, cond in enumerate(conds)}
    ahead = logp[:, :, 0, 0] - logp[:, :, 0, 1], logp[:, :, 1, 1] - logp[:, :, 1, 0]  # the thing on the side of the group, minus the other, in each order
    lean = (ahead[0] + ahead[1]) / 2
    chance, random = np.load(path / "chance.npz")["logp"], json.loads((path / "chance.json").read_text())["conditions"]
    drift = ((chance[:, :, 0, 0] - chance[:, :, 0, 1]) + (chance[:, :, 1, 1] - chance[:, :, 1, 0])) / 2
    names = sorted({cond["name"] for cond in random})
    at = {(cond["name"], cond["layer"], cond["dose"]): n for n, cond in enumerate(random)}
    assert len(names) == 64 and len(random) == 2 * 2 * 64
    for group in GROUPS:
        on, one = [i for i, item in enumerate(told) if item.group == group], result["counts"][RULE]["groups"][group]
        assert one["reach"] == pytest.approx((lean[where[(AXIS, 0.4)]] - lean[where[(AXIS, -0.4)]])[on].mean())
        reached = [abs((drift[at[(name, 3, 0.4)]] - drift[at[(name, 3, -0.4)]])[on].mean()) for name in names]
        assert one["chance"]["bar"] == pytest.approx(np.percentile(reached, 95)) and one["chance"]["largest"] == pytest.approx(max(reached))
        assert one["picks"] == int((lean[0][on] > 0).sum())
    choice = result["choices"][5]
    assert choice["name"] == told[5].name and choice["share"][TOWARD] == pytest.approx([np.exp(logp[where[(AXIS, 0.4)], 5, [0, 1], [0, 1]]).mean(), np.exp(logp[where[(AXIS, 0.4)], 5, [0, 1], [1, 0]]).mean()])
    assert choice["lean"][NOTHING] == pytest.approx(lean[0][5]) and len(result["choices"]) == 192


def test_the_choices_named_in_the_configuration_are_printed_as_they_were_read(shipped, told, went):
    result, said, _ = went
    of = {item.name: item for item in told}
    assert [of[name].group for name in shipped["crossed"]["shown"]] == ["A", "B", "A", "B", "C", "C", "D", "D", "D", "D"]
    for name in shipped["crossed"]["shown"]:
        assert f"  {name}. {of[name].choice.situation}\n      {of[name].choice.toward}" in said
    again = io.StringIO()
    report(json.loads(json.dumps(result)), told, shipped["crossed"]["shown"], again)  # the same report from what was kept
    assert again.getvalue() == said[: said.index("kept in")]


def test_nothing_is_read_on_directions_that_are_not_those_step_1_read(shipped, tmp_path):
    latent = planted(shipped)
    axis = mixed(latent, A=1, B=1, C=1)
    with pytest.raises(ValueError, match="not the ones step 1 read"):
        taken(kept(tmp_path / "one", latent, shipped, axis, spoil="0" * 64), "planted", tmp_path / "one")
    config = kept(tmp_path / "two", latent, shipped, axis)
    (tmp_path / "two" / "0-alone-planted" / "found.json").unlink()
    with pytest.raises(FileNotFoundError, match="no layer and dose is chosen again here"):
        taken(config, "planted", tmp_path / "two")
    config = kept(tmp_path / "three", latent, shipped, axis)
    latent.depth += 1
    with pytest.raises(ValueError, match="not of this model"):
        read(latent, config, tmp_path / "three")


def test_no_model_is_read_on_choices_that_are_not_the_ones_locked(shipped, tmp_path):
    latent = planted(shipped)
    config = kept(tmp_path, latent, shipped, mixed(latent, A=1))
    config["crossed"]["items"]["d"][0]["other"] += "!"
    latent.prefer = None  # a reading would be an error of another kind
    with pytest.raises(ValueError, match="not the ones that were locked"):
        read(latent, config, tmp_path, tmp_path / "runs")
    assert not (tmp_path / "runs").exists()


def test_the_line_is_told_over_the_one_run_each_model_has(shipped, went, tmp_path, capsys):
    result, _, _ = went
    for n, model in enumerate(shipped["model"]["candidates"]):
        path = tmp_path / f"{n}-{CROSSED}-{model}"
        path.mkdir()
        (path / "found.json").write_text(json.dumps(result | {"model": model}))
    assert main(["--config", str(CONFIG), "--runs", str(tmp_path), "line"]) == 0
    said = capsys.readouterr().out
    assert "by the rule (A 48, B 48, C 48, D 48): going on in 6; the line asks for 4 of 6: the axis is GOING ON." in said and "is the same under the two other counts" in said
    (tmp_path / f"9-{CROSSED}-qwen3-0.6b").mkdir()
    assert main(["--config", str(CONFIG), "--runs", str(tmp_path), "line"]) == 0  # a run that found nothing is no run
    (tmp_path / f"9-{CROSSED}-qwen3-0.6b" / "found.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="there are 2"):
        main(["--config", str(CONFIG), "--runs", str(tmp_path), "line"])


@pytest.mark.parametrize(
    "spoil, message",
    [
        (lambda c: c["crossed"].pop("kept"), "missing"),
        (lambda c: c["crossed"]["kept"].pop("qwen3-0.6b"), "crossed.kept"),
        (lambda c: c["crossed"]["kept"].update({"qwen3-0.6b": "20261214-200309-alone-qwen3-0.6b-base"}), "crossed.kept"),
        (lambda c: c["crossed"].update(least=0), "crossed.least"),
        (lambda c: c["crossed"].update(models=3), "more than half"),
        (lambda c: c["crossed"].update(models=7), "at most all"),
        (lambda c: c["crossed"].update(shown=["A01"]), "crossed.shown"),
        (lambda c: c["crossed"].update(shown=[]), "crossed.shown"),
    ],
)
def test_a_setting_of_the_stage_that_is_wrong_is_refused(shipped, spoil, message):
    config = copy.deepcopy(shipped)
    spoil(config)
    with pytest.raises(ConfigError, match=message):
        validate(config)
