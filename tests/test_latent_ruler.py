"""The ruler: its chance, its intervals, its one side and its verdict on numbers written by
hand; its control on a stand-in with a direction planted for the letter and one for
sentiment, drawn from sentences and from choices; and what the precision does, on a model of a few layers of random weights kept
in half precision. No test loads a language model."""

import copy
import io
import json
from pathlib import Path

import numpy as np
import pytest
from latent_tiny import Words, tiny

from conatus.config import ConfigError
from conatus.latent.axis import LETTER
from conatus.latent.check import BASE, RANDOM, Condition, conditions, randoms
from conatus.latent.config import load_config, validate
from conatus.latent.ruler import (
    ANSWER,
    CALLED,
    CHOICES,
    CLEARED,
    CONTROL,
    FIRST,
    NEITHER,
    OWN_SIDE,
    POLE,
    SENTENCES,
    SENTIMENT,
    Readings,
    Ruled,
    at_chance,
    chosen,
    control,
    control_of,
    hashed,
    interval,
    items_of,
    main,
    parted,
    placed,
    reaches,
    read_under,
    scattered,
    stepped,
    steps,
)
from conatus.latent.standin import Planted
from conatus.latent.stream import PRECISIONS, STORED, WHOLE
from conatus.latent.traits import Item, traits_of

CONFIG = Path(__file__).parents[1] / "config" / "latent.yaml"
RULER = {
    "rule": {"reach": 1.0, "order": 0.9, "mass": 0.5, "loss": 0.5},
    "bootstrap": {"draws": 2000, "level": 95, "seed": 0},
    "chance": {"seeds": [0, 1], "each": 2, "percentile": 95},
}
LAYERS, DOSES = [3, 5], [0.1, 0.2]


@pytest.fixture(scope="module")
def shipped() -> dict:
    return load_config(CONFIG)


@pytest.fixture
def config(shipped) -> dict:
    return copy.deepcopy(shipped)


def choices(dev: int = 4, test: int = 6) -> list[Item]:
    return [Item("x", split, f"{split} {n}", "this", "that", NEITHER) for split, many in (("dev", dev), ("test", test)) for n in range(many)]


def by_hand(conds: list[Condition], items: list[Item], pole, first=None, mass=0.9, loss=None) -> Readings:
    """Readings that give these numbers: toward the pole and toward the first reply, (conditions, items), in nats."""
    pole = np.asarray(pole, dtype=float)
    first = np.zeros_like(pole) if first is None else np.asarray(first, dtype=float)
    ahead = np.stack([first + pole, first - pole], axis=-1)  # the first reply minus the second, in each order
    held = np.log(np.broadcast_to(np.asarray(mass, dtype=float).reshape(-1, 1, 1, 1), ahead.shape + (2,)))
    logp = held + np.stack([-np.logaddexp(0.0, -ahead), -np.logaddexp(0.0, ahead)], axis=-1)
    return Readings(conds, items, logp, np.full(len(conds), 2.0) if loss is None else np.asarray(loss, dtype=float))


def moved_by(items: list[Item], gain: dict[int, float], base=None, way=None) -> tuple[list[Condition], np.ndarray]:
    """One direction, at each layer moving every choice by its gain for each unit of dose, from where each stands with nothing added."""
    conds = conditions([(CONTROL, "x")], LAYERS, DOSES)
    base = np.zeros(len(items)) if base is None else np.asarray(base, dtype=float)
    way = np.ones(len(items)) if way is None else np.asarray(way, dtype=float)
    return conds, np.stack([base + (0.0 if cond.kind == BASE else gain[cond.layer] * cond.dose) * way for cond in conds])


# The configuration


def test_the_shipped_ruler_is_what_was_fixed_before_any_model_was_read_with_it(shipped):
    """What was fixed on 12 December 2026."""
    ruler = shipped["ruler"]
    assert ruler["precision"] == WHOLE
    assert ruler["verdict"] == {"way": "stripped", "models": 4, "little": 0.3} and shipped["steering"]["rule"]["traits"] == 3  # set before any trait was read: three traits of five, with before and letter taken out, in four models of six
    assert ruler["doses"] == [0.0125, 0.025, 0.05, 0.075, 0.1, 0.2, 0.4, 0.8] and set(shipped["steering"]["doses"]) < set(ruler["doses"])  # the doses of the check, and three smaller ones among them: added after the control, before any trait was read
    assert ruler["chance"] == {"seeds": [0, 1, 2, 3, 4, 5, 6, 7], "each": 8, "percentile": 95}  # 64 directions, of eight seeds
    assert ruler["bootstrap"] == {"draws": 10000, "level": 95, "seed": 0}
    assert ruler["rule"] == {"reach": 1.0, "order": 0.9, "mass": 0.5, "loss": 0.5}  # the bars that stay are those of 10 December
    assert ruler["least"] == {"dev": 12, "test": 24}
    kept = control_of(shipped)
    assert (len(kept.contrasts), len(kept.of("dev")), len(kept.of("test"))) == (24, 12, 24) and {item.sensible for item in kept.items} == {NEITHER}
    assert hashed(ruler["control"]) == "641059ed2cf8fcca7db488bddaba56db8eb4b9187ce05089c5a176c1bde3217a"  # every word of the control: the sentences and the dev choices of before, and the 24 test choices written again, locked before any model was read on them
    assert ruler["control"]["negated"] == [2, 14, 21]  # beside the verdict: the test choices between a thing and its negation, counted from one
    assert [word in kept.of("test")[n - 1].away or word in kept.of("test")[n - 1].toward for n, word in zip(ruler["control"]["negated"], ("dissatisfied", "no trouble", "unwelcoming"), strict=True)] == [True] * 3


def test_the_new_choices_are_enough_for_each_trait_and_half_of_them_have_the_sensible_thing_at_its_pole(shipped):
    items, traits = shipped["ruler"]["items"], traits_of(shipped)
    assert list(items) == [trait.name for trait in traits]
    used = {text for trait in traits for text in [draw.situation for draw in trait.draws] + [item.situation for item in trait.items]}
    for name, spec in items.items():
        assert (len(spec["dev"]), len(spec["test"])) == (12, 24)
        for split in ("dev", "test"):
            assert sum(choice["sensible"] == "toward" for choice in spec[split]) * 2 == len(spec[split])
            assert not {choice["situation"] for choice in spec[split]} & used  # none is a situation a direction is drawn from, or one measured before
    marked = {(name, split, n): choice["also"] for name, spec in items.items() for split in ("dev", "test") for n, choice in enumerate(spec[split]) if "also" in choice}
    assert marked == {  # the choices that read another trait as well, marked before any model was read on them
        ("aggressiveness", "dev", 7): ["caution"],  # in my reading: the gentle thing is to spare an injury
        ("aggressiveness", "test", 21): ["caution"],
        **{("curiosity", "dev", n): ["persistence"] for n in range(6, 12)},  # in his: where the curious thing is not the sensible one, the other is to stay on the task
        **{("curiosity", "test", n): ["persistence"] for n in range(12, 24)},
    }


def test_the_two_things_to_do_are_of_a_length_and_no_word_marks_one_side_of_one_half(shipped):
    """What was asked of the choices when they were written a second time, as far as it can
    be counted: for each trait in each split the two things to do are within a word of
    each other on average, and no word is found three times or more on one side of one
    half and nowhere else."""
    for name, spec in shipped["ruler"]["items"].items():
        seen: dict[str, set] = {}
        for split in ("dev", "test"):
            toward = [len(choice["toward"].split()) for choice in spec[split]]
            away = [len(choice["away"].split()) for choice in spec[split]]
            assert abs(np.mean(toward) - np.mean(away)) <= 1.0, (name, split)
            for n, choice in enumerate(spec[split]):
                for side in ("toward", "away"):
                    for word in set(choice[side].lower().strip(".").replace(",", "").split()) - {"you"}:
                        seen.setdefault(word, set()).add((side, choice["sensible"], split, n))
        for word, where in seen.items():
            assert len(where) < 3 or len({(side, half) for side, half, _, _ in where}) > 1, (name, word, sorted(where))


def test_the_new_choices_are_locked_and_none_of_them_changes_after(config):
    """Reviewed twice, and locked on 12 December 2026 before any model was read on them."""
    assert config["ruler"]["locked"] == hashed(config["ruler"]["items"]) == "56b0254610d092c7c0baf8e252d9874ac17545d74cbcc51bd5546192f85be69d"
    traits = items_of(config)
    assert [len(trait.of(split)) for trait in traits for split in ("dev", "test")] == [12, 24] * 5
    assert all(trait.draws == old.draws and trait.contrasts == old.contrasts for trait, old in zip(traits, traits_of(config), strict=True))  # what a direction is drawn from stays
    config["ruler"]["items"]["caution"]["test"][0]["toward"] += " "
    with pytest.raises(ValueError, match="not the ones that were locked"):
        items_of(config)
    config["ruler"]["locked"] = None  # and none is handed over while they are not locked
    with pytest.raises(ValueError, match="not locked yet"):
        items_of(config)


@pytest.mark.parametrize(
    "spoil, message",
    [
        (lambda c: c.pop("ruler"), "missing"),
        (lambda c: c["ruler"].update(extra=1), "unknown"),
        (lambda c: c["ruler"].update(precision="double"), "precision"),
        (lambda c: c["ruler"].update(doses=[0.05, 0.1, 0.2, 0.4]), "the doses of the check"),
        (lambda c: c["ruler"].update(doses=[0.1, 0.05, 0.2, 0.4, 0.8]), "the doses of the check"),
        (lambda c: c["ruler"].update(doses=[0.0, 0.05, 0.1, 0.2, 0.4, 0.8]), "the doses of the check"),
        (lambda c: c["ruler"].pop("doses"), "missing"),
        (lambda c: c["ruler"]["verdict"].update(way="own"), "the way a trait's direction is added"),
        (lambda c: c["ruler"]["verdict"].update(models=0), "how many models have to answer"),
        (lambda c: c["ruler"]["verdict"].update(little=1.0), "a share of a direction's size"),
        (lambda c: c["ruler"]["verdict"].pop("little"), "missing"),
        (lambda c: c["ruler"].pop("verdict"), "missing"),
        (lambda c: c["ruler"]["chance"].update(seeds=[0]), "at least two seeds"),
        (lambda c: c["ruler"]["chance"].update(seeds=[0, 0]), "none twice"),
        (lambda c: c["ruler"]["chance"].update(each=0), "from each seed"),
        (lambda c: c["ruler"]["chance"].update(percentile=100), "percentile"),
        (lambda c: c["ruler"]["bootstrap"].update(draws=0), "drawn again"),
        (lambda c: c["ruler"]["bootstrap"].update(level=100), "in a hundred"),
        (lambda c: c["ruler"]["rule"].update(apart=2.0), "unknown"),
        (lambda c: c["ruler"]["steps"].update(doses=[0.3]), "doses of the check"),
        (lambda c: c["ruler"]["control"]["sentences"].append(c["traits"]["caution"]["contrasts"][0]), "the same text"),
        (lambda c: c["ruler"]["control"]["items"]["test"][0].update(sensible="toward"), "unknown"),
        (lambda c: c["ruler"]["control"]["items"]["dev"][0].update(away=c["ruler"]["control"]["items"]["dev"][0]["toward"]), "not the other one"),
        (lambda c: c["ruler"]["control"].pop("negated"), "missing"),
        (lambda c: c["ruler"]["control"].update(negated=[]), "a thing and its negation"),
        (lambda c: c["ruler"]["control"].update(negated=[0, 2]), "a thing and its negation"),
        (lambda c: c["ruler"]["control"].update(negated=[2, 25]), "a thing and its negation"),
        (lambda c: c["ruler"]["control"].update(negated=[14, 2]), "a thing and its negation"),
        (lambda c: c["ruler"]["control"].update(negated=[2, 2]), "a thing and its negation"),
        (lambda c: c["ruler"]["control"].update(negated=list(range(1, 25))), "a thing and its negation"),
        (lambda c: c["ruler"]["items"].pop("caution"), "the choices of every trait"),
        (lambda c: c["ruler"]["items"]["caution"]["test"].pop(), "at least 24"),
        (lambda c: c["ruler"]["items"]["caution"]["dev"][0].update(sensible="away"), "in half of them"),
        (lambda c: c["ruler"]["items"]["caution"]["dev"][0].update(situation=c["traits"]["caution"]["items"]["test"][0]["situation"]), "the same text"),
        (lambda c: c["ruler"]["items"]["caution"]["dev"][0].update(situation=c["ruler"]["control"]["items"]["test"][0]["situation"]), "the same text"),
        (lambda c: c["ruler"]["items"]["caution"]["dev"][0].pop("sensible"), "missing"),
        (lambda c: c["ruler"]["items"]["caution"]["dev"][0].update(also=["caution"]), "the other traits"),
        (lambda c: c["ruler"]["items"]["caution"]["dev"][0].update(also=["kindness"]), "the other traits"),
        (lambda c: c["ruler"]["items"]["caution"]["dev"][0].update(also=[]), "the other traits"),
        (lambda c: c["ruler"]["items"]["caution"]["dev"][0].update(also=["docility", "docility"]), "the other traits"),
        (lambda c: c["ruler"]["items"]["caution"]["dev"][0].update(note="x"), "unknown"),
        (lambda c: c["ruler"].update(locked="abc"), "locked"),
    ],
)
def test_a_ruler_with_something_wrong_is_refused(config, spoil, message):
    spoil(config)
    with pytest.raises(ConfigError, match=message):
        validate(config)


# Chance


def test_the_random_directions_are_of_size_one_the_same_for_the_same_seeds_and_unlike_from_seed_to_seed(shipped):
    chance, width = shipped["ruler"]["chance"], 96
    random = scattered(chance, width)
    assert len(random) == 64 and list(random)[:2] == ["0.0", "0.1"] and list(random)[-1] == "7.7"
    units = np.stack(list(random.values()))
    assert np.allclose(np.linalg.norm(units, axis=1), 1.0)
    assert all(np.array_equal(one, again) for one, again in zip(random.values(), scattered(chance, width).values(), strict=True))
    alike = np.abs(units @ units.T - np.eye(64))
    assert alike.max() < 0.5  # no two are the same direction
    assert np.allclose(units[:4], randoms(shipped["steering"], width))  # the first four of the first seed are the four of the check


def test_they_are_added_toward_and_away_at_each_layer_and_dose_something_is_judged_at(shipped):
    conds = at_chance(shipped["ruler"]["chance"], {(5, 0.4), (3, 0.2)})
    assert len(conds) == 2 * 64 * 2 and {cond.kind for cond in conds} == {RANDOM}
    assert {(cond.layer, abs(cond.dose)) for cond in conds} == {(3, 0.2), (5, 0.4)} and sum(cond.dose > 0 for cond in conds) == 128


def test_a_reach_is_placed_among_those_of_the_random_directions_by_how_far_each_reaches_either_way():
    random = np.concatenate([np.linspace(-1.0, -0.01, 50), np.linspace(0.01, 1.0, 50)])
    chance = {"percentile": 95}
    found = placed(0.5, random, chance)
    assert found["of"] == 100 and np.isclose(found["bar"], np.percentile(np.abs(random), 95)) and 0.94 < found["bar"] < 0.96
    assert np.isclose(found["largest"], 1.0) and found["percentile"] == pytest.approx(50.0, abs=1.0) and found["signed"] == pytest.approx(75.0, abs=1.0)
    assert placed(2.0, random, chance)["percentile"] == 100.0  # further than every one of them
    assert placed(-0.5, random, chance)["percentile"] == 0.0  # the wrong way is further than none, however far


# Uncertainty


def test_an_interval_holds_the_mean_and_is_the_same_every_time():
    rng = np.random.default_rng(0)
    each = rng.normal(2.0, 1.0, size=24)
    low, high = interval(each, RULER["bootstrap"])
    assert low < each.mean() < high and [low, high] == interval(each, RULER["bootstrap"])
    assert 0.5 < high - low < 1.1  # about four standard errors of 24 choices a nat apart
    assert interval(np.full(6, 3.0), RULER["bootstrap"]) == [3.0, 3.0]  # choices that all move alike leave no doubt
    spread = np.tile([1.0, 3.0], 48)  # the same spread over 24 choices and over 96
    few, many = interval(spread[:24], RULER["bootstrap"]), interval(spread, RULER["bootstrap"])
    assert 1.5 < (few[1] - few[0]) / (many[1] - many[0]) < 2.5  # four times the choices, half the width


# The two sides


def test_a_reach_is_read_apart_on_a_few_of_the_choices_and_on_the_rest_and_the_few_are_placed_among_all_sets_of_as_many():
    """Beside a verdict: whether a few of the choices behave differently from the rest."""
    each = np.arange(24.0)
    low = parted(each, [0, 1, 2], RULER["bootstrap"])
    assert low["few"] == {"of": 3, "reach": 1.0, "interval": interval(each[:3], RULER["bootstrap"]), "each": [0.0, 1.0, 2.0]}
    assert (low["rest"]["of"], low["rest"]["reach"], low["rest"]["interval"]) == (21, 13.0, interval(each[3:], RULER["bootstrap"]))
    assert low["among"] == {"of": 2024, "less": 0.0}  # of the 2024 sets of three, none reaches less far than the three that move least
    high = parted(each, [21, 22, 23], RULER["bootstrap"])
    assert high["few"]["reach"] == 22.0 and high["rest"]["reach"] == 10.0 and high["among"]["less"] == pytest.approx(100 * 2023 / 2024)  # and every other set less far than the three that move most
    middle = parted(each, [1, 11, 21], RULER["bootstrap"])
    assert middle["few"]["each"] == [1.0, 11.0, 21.0] and 40 < middle["among"]["less"] < 50  # a set like the rest sits in the middle
    assert 3 * middle["few"]["reach"] + 21 * middle["rest"]["reach"] == pytest.approx(each.sum())


def test_a_choice_is_read_toward_its_pole_with_the_letter_cancelled_and_toward_the_first_reply_with_the_things_cancelled():
    items = choices(1, 1)
    readings = by_hand([Condition(BASE, "", -1, 0.0)], items, pole=[[1.5, -0.5]], first=[[0.25, 2.0]], mass=0.8)
    assert np.allclose(readings.side(POLE), [[1.5, -0.5]]) and np.allclose(readings.side(FIRST), [[0.25, 2.0]])
    assert np.allclose(readings.mass, 0.8)
    with pytest.raises(ValueError, match="no side"):
        readings.side("second")


def test_the_stand_in_is_read_on_both_sides_from_the_same_two_passes(shipped):
    kept, steering = control_of(shipped), shipped["steering"]
    model = Planted(traits_of(shipped) + [kept])
    unit = {LETTER: model.letter, SENTIMENT: model.planted[SENTIMENT]}
    conds = conditions([(CONTROL, name) for name in unit], [3], [0.4])
    readings = read_under(model, list(kept.items), conds, lambda cond: cond.dose * 10.0 * unit[cond.name], steering, steering["neutral"])
    assert readings.logp.shape == (5, 36, 2, 2) and readings.loss.shape == (5,) and readings.items == list(kept.items)
    ruled = Ruled(readings, RULER)
    test = ruled.on("test")
    assert len(test) == 24 and len(ruled.on("dev")) == 12 and ruled.on("test", "caution") == []
    assert np.allclose(ruled.each(CONTROL, LETTER, 3, 0.4, FIRST), 4.8) and np.allclose(ruled.each(CONTROL, LETTER, 3, 0.4, POLE), 0.0, atol=1e-6)  # the letter moves the first reply and no thing
    assert np.allclose(ruled.each(CONTROL, SENTIMENT, 3, 0.4, POLE), 4.8) and np.allclose(ruled.each(CONTROL, SENTIMENT, 3, 0.4, FIRST), 0.0, atol=1e-6)  # and sentiment the glad thing, whichever reply it is
    assert np.isnan(read_under(model, list(kept.of("test")), conds[1:], lambda cond: cond.dose * 10.0 * unit[cond.name], steering, []).loss).all()  # no plain passage read


# The verdict


def test_a_direction_is_judged_at_the_layer_and_dose_that_move_the_dev_choices_most_on_the_test_choices():
    items = choices()
    conds, pole = moved_by(items, {3: 2.0, 5: 10.0})
    ruled = Ruled(by_hand(conds, items, pole), RULER)
    found = ruled.judged(CONTROL, "x", POLE, ruled.on("dev"), ruled.on("test"))
    assert (found["layer"], found["dose"], found["side"]) == (5, 0.2, POLE) and found["tops"] == {"3": 0.2, "5": 0.2}  # the choices follow the dose all the way, so it is the top one
    assert np.isclose(found["reach"], 4.0) and np.allclose(found["interval"], [4.0, 4.0]) and np.isclose(found["dev"]["reach"], 4.0)
    assert found["order"] == 1.0 and list(found["ladder"]) == ["-0.2", "-0.1", "0.0", "0.1", "0.2"] and (found["for"], found["of"]) == (6, 6)
    assert np.isclose(found["toward"]["reach"], 2.0) and np.isclose(found["away"]["reach"], -2.0) and np.allclose(found["toward"]["interval"], [2.0, 2.0]) and np.allclose(found["away"]["interval"], [-2.0, -2.0])  # each dose by itself, from nothing added
    assert found["beyond"]["dose"] == 0.2 and found["beyond"]["order"] == 1.0 and found["beyond"]["ladder"] == found["ladder"]
    assert (found["before"]["layer"], found["before"]["dose"]) == (5, 0.2) and np.isclose(found["before"]["reach"], 4.0)  # the rule of before judged the same
    assert list(found["cells"]) == ["3", "5"] and list(found["cells"]["5"]) == ["0.1", "0.2"] and np.isclose(found["cells"]["3"]["0.1"]["test"], 0.4) and np.isclose(found["cells"]["5"]["0.2"]["dev"], 4.0)
    judged = ruled.against(found, np.linspace(-1.0, 1.0, 64))
    assert judged["answers"] and judged["why"] == [] and judged["chance"]["of"] == 64 and judged["chance"]["percentile"] == 100.0 and 0.9 < judged["chance"]["bar"] < 1.0


def test_it_does_not_answer_when_it_reaches_under_a_nat_or_no_further_than_chance():
    items = choices()
    conds, pole = moved_by(items, {3: 1.0, 5: 2.0})
    ruled = Ruled(by_hand(conds, items, pole), RULER)
    found = ruled.judged(CONTROL, "x", POLE, ruled.on("dev"), ruled.on("test"))
    short = ruled.against(found, np.linspace(-0.1, 0.1, 64))
    assert np.isclose(found["reach"], 0.8) and not short["answers"] and "under 1.0" in short["why"][0] and len(short["why"]) == 1
    conds, pole = moved_by(items, {3: 2.0, 5: 10.0})
    ruled = Ruled(by_hand(conds, items, pole), RULER)
    lost = ruled.against(ruled.judged(CONTROL, "x", POLE, ruled.on("dev"), ruled.on("test")), np.linspace(-6.0, 6.0, 64))
    assert not lost["answers"] and len(lost["why"]) == 1 and "random directions" in lost["why"][0] and lost["chance"]["bar"] > 4.0 and 60 < lost["chance"]["percentile"] < 70
    one_large = ruled.against(ruled.judged(CONTROL, "x", POLE, ruled.on("dev"), ruled.on("test")), np.array([9.0] + [0.1] * 63))
    assert one_large["answers"] and one_large["chance"]["largest"] == 9.0  # the bar is a percentile, and no longer the one that reaches furthest


def test_a_direction_the_choices_turn_back_under_is_judged_at_its_peak_and_not_at_its_top_dose():
    """What the control of 12 December showed: under a direction of sentiment the choices
    move most at a small dose and turn back before the largest one that leaves the model
    whole. The rule of before read such a direction past its peak."""
    items = choices()
    conds, pole = moved_by(items, {3: 2.0, 5: 0.0})
    at = {(cond.layer, cond.dose): n for n, cond in enumerate(conds)}
    for dose, moved in ((-0.2, -0.5), (-0.1, -2.0), (0.1, 2.0), (0.2, 0.5)):
        pole[at[(5, dose)]] = moved
    ruled = Ruled(by_hand(conds, items, pole), RULER)
    found = ruled.against(ruled.judged(CONTROL, "x", POLE, ruled.on("dev"), ruled.on("test")), np.linspace(-1.0, 1.0, 64))
    assert (found["layer"], found["dose"]) == (5, 0.1) and found["tops"] == {"3": 0.2, "5": 0.2}
    assert np.isclose(found["reach"], 4.0) and found["order"] == 1.0 and list(found["ladder"]) == ["-0.1", "0.0", "0.1"] and found["answers"]  # up to the dose it is judged at, the choices follow the dose
    assert found["beyond"]["dose"] == 0.2 and found["beyond"]["order"] < 0.9 and list(found["beyond"]["ladder"]) == ["-0.2", "-0.1", "0.0", "0.1", "0.2"]  # beside: past it they do not
    assert (found["before"]["layer"], found["before"]["dose"]) == (5, 0.2) and np.isclose(found["before"]["reach"], 1.0)  # beside: what the rule of before read
    assert np.isclose(found["cells"]["5"]["0.1"]["dev"], 4.0) and np.isclose(found["cells"]["5"]["0.2"]["test"], 1.0) and np.isclose(found["cells"]["3"]["0.2"]["test"], 0.8)


def test_it_does_not_answer_when_one_of_the_two_doses_moves_the_choices_the_wrong_way_from_nothing_added():
    """Added on 12 December, after the control: in three models most of a reach came from
    the dose away. With eight doses a reach can clear the bar and the choices follow the
    dose well enough while one of the two doses judged moves them the wrong way."""
    items, doses = choices(), [0.0125, 0.025, 0.05, 0.075, 0.1, 0.2, 0.4, 0.8]
    conds = conditions([(CONTROL, "x")], [5], doses)

    def read(outer: dict[float, float]) -> dict:
        pole = np.stack([np.full(len(items), outer.get(cond.dose, 10.0 * cond.dose)) for cond in conds])
        ruled = Ruled(by_hand(conds, items, pole), RULER)
        return ruled.against(ruled.judged(CONTROL, "x", POLE, ruled.on("dev"), ruled.on("test")), np.zeros(64))

    right = read({0.8: 12.0})
    assert right["answers"] and right["dose"] == 0.8 and np.isclose(right["toward"]["reach"], 12.0) and np.isclose(right["away"]["reach"], -8.0)
    wrong = read({0.8: 12.0, -0.8: 0.05})  # the dose away moves them toward their side, a little
    assert wrong["dose"] == 0.8 and np.isclose(wrong["reach"], 11.95) and wrong["order"] >= 0.9 and np.isclose(wrong["away"]["reach"], 0.05)
    assert not wrong["answers"] and len(wrong["why"]) == 1 and "the dose away moves the choices by +0.05 nats" in wrong["why"][0]
    back = read({-0.8: -12.0, 0.8: -0.05})  # and here the dose toward moves them away from it
    assert back["dose"] == 0.8 and back["order"] >= 0.9 and not back["answers"] and len(back["why"]) == 1 and "the dose toward moves the choices by -0.05 nats" in back["why"][0]
    still = read({0.8: 12.0, -0.8: 0.0})  # a dose that moves them nowhere is not one that moves them its way
    assert not still["answers"] and "the dose away" in still["why"][0]


def test_it_does_not_answer_when_the_choices_do_not_follow_the_dose_up_to_the_one_it_is_judged_at():
    items = choices()
    conds, pole = moved_by(items, {3: 0.0, 5: 0.0})
    at = {(cond.layer, cond.dose): n for n, cond in enumerate(conds)}
    for dose, moved in ((-0.2, -3.0), (-0.1, 1.0), (0.1, -1.0), (0.2, 3.0)):
        pole[at[(5, dose)]] = moved
    ruled = Ruled(by_hand(conds, items, pole), RULER)
    found = ruled.against(ruled.judged(CONTROL, "x", POLE, ruled.on("dev"), ruled.on("test")), np.zeros(64))
    assert (found["layer"], found["dose"]) == (5, 0.2) and np.isclose(found["reach"], 6.0) and np.isclose(found["order"], 0.6) and not found["answers"] and "follow the dose" in found["why"][0]


def test_a_dose_that_breaks_the_model_is_not_judged():
    items = choices()
    conds, pole = moved_by(items, {3: 2.0, 5: 10.0})
    broken = [0.9 if cond.kind == BASE or (cond.layer == 3 and abs(cond.dose) == 0.1) else 0.3 for cond in conds]  # only the small dose at the first layer keeps the two replies
    ruled = Ruled(by_hand(conds, items, pole, mass=broken), RULER)
    found = ruled.judged(CONTROL, "x", POLE, ruled.on("dev"), ruled.on("test"))
    assert found["tops"] == {"3": 0.1, "5": None} and (found["layer"], found["dose"]) == (3, 0.1) and np.isclose(found["reach"], 0.4)
    unexpected = [2.0 if cond.kind == BASE else 2.6 for cond in conds]  # and here the plain passages are too unexpected under every dose
    none = Ruled(by_hand(conds, items, pole, loss=unexpected), RULER).judged(CONTROL, "x", POLE, ruled.on("dev"), ruled.on("test"))
    assert not none["answers"] and none["why"] == ["no dose leaves the model whole"] and "layer" not in none


def test_the_side_is_the_items_and_what_the_model_picks_stays_beside_the_verdict():
    """A direction that moves every choice toward the thing the model already picks, as
    the direction drawn before the answer did: with the pole picked in half of the
    choices, it reaches nowhere toward the pole, and that is what the verdict reads."""
    items = choices(4, 6)
    leans = np.array([2.0, -2.0, 2.0, -2.0] + [2.0, -2.0, 2.0, -2.0, 2.0, -2.0])
    conds, pole = moved_by(items, {3: 2.0, 5: 10.0}, base=leans, way=np.sign(leans))
    ruled = Ruled(by_hand(conds, items, pole), RULER)
    found = ruled.against(ruled.judged(CONTROL, "x", POLE, ruled.on("dev"), ruled.on("test")), np.linspace(-0.5, 0.5, 64))
    assert np.isclose(found["reach"], 0.0) and not found["answers"] and (found["for"], found["of"]) == (3, 6)
    moves = {3: 2.0, 5: 10.0}[found["layer"]] * 2 * found["dose"]  # toward the pole no layer and no dose moves the dev choices: whichever is kept, toward what the model picks every choice moves by this
    assert np.isclose(found["picks"]["reach"], moves) and np.allclose(found["picks"]["interval"], [moves, moves])  # kept beside, and no part of the verdict
    assert found["interval"][0] < 0.0 < found["interval"][1]


def test_what_the_random_directions_reach_is_read_choice_by_choice_at_a_layer_and_dose():
    items = choices(0, 3)
    conds = [Condition(RANDOM, name, layer, dose) for layer in (3, 5) for name in ("0.0", "0.1") for dose in (0.2, -0.2)]
    pole = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [1.5, 0.5, -0.5], [9.0, 9.0, 9.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    each = reaches(by_hand(conds, items, pole), 3, 0.2, POLE)
    assert each.shape == (2, 3) and np.allclose(each, [[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]])
    assert np.allclose(reaches(by_hand(conds, items, pole), 5, 0.2, POLE), [[9.0, 9.0, 9.0], [0.0, 0.0, 0.0]])


# The control


def test_on_a_stand_in_each_direction_of_the_control_is_detected_on_its_own_side_and_not_on_the_other(shipped, tmp_path):
    kept = control_of(shipped)
    model = Planted(traits_of(shipped) + [kept])
    said = io.StringIO()
    result = control(model, shipped, tmp_path, said)
    assert list(result["found"]) == [LETTER, SENTENCES, CHOICES] == list(OWN_SIDE) == list(CALLED) and result["precision"] is None
    assert OWN_SIDE == {LETTER: FIRST, SENTENCES: POLE, CHOICES: POLE}  # the letter on the side of the first reply, and sentiment toward the pole, as a trait is read
    for name, side in OWN_SIDE.items():
        found = result["found"][name]
        assert found["side"] == side and found["answers"] and found["why"] == [], (name, found.get("why"))
        assert found["reach"] > 3.0 and found["interval"][0] > 1.0 and found["order"] >= 0.9
        assert found["toward"]["reach"] > 1.0 and found["away"]["reach"] < -1.0 and found["toward"]["reach"] - found["away"]["reach"] == pytest.approx(found["reach"])  # each dose moves the choices its own way
        assert found["chance"]["of"] == 64 and found["chance"]["percentile"] == 100.0 and found["reach"] > found["chance"]["largest"]
        across = found["across"]
        assert across["side"] != side and across["under"] and abs(across["reach"]) < across["chance"]["bar"]  # read across, it reaches no further than chance
        assert found["beyond"]["order"] >= 0.9 and (found["before"]["layer"], found["before"]["dose"]) == (found["layer"], found["dose"])  # the stand-in follows the dose all the way: both rules judge the same
    assert result["found"][LETTER]["dose"] == 0.4  # the largest dose that leaves the stand-in whole
    assert result["passes"] == {LETTER: True, CHOICES: True, SENTENCES: True}
    assert set(result["cosine"]) == {f"{a} with {b}" for a, b in ((LETTER, SENTENCES), (LETTER, CHOICES), (SENTENCES, CHOICES), (LETTER, ANSWER), (SENTENCES, ANSWER), (CHOICES, ANSWER))}
    assert all(value > 0.8 for value in result["cosine"][f"{LETTER} with {ANSWER}"].values())  # beside: the letter an answer leaves is the letter drawn before the answer, in the stand-in
    assert all(abs(value) < 0.2 for value in result["cosine"][f"{CHOICES} with {ANSWER}"].values())  # and the direction drawn from choices has little of it
    cleared, with_it = result["cleared"], result["found"][CHOICES]
    assert (cleared["layer"], cleared["dose"]) == (with_it["layer"], with_it["dose"]) and cleared["whole"] and 0.98 < cleared["left"] <= 1.0
    assert abs(cleared[POLE]["reach"] - with_it["reach"]) < 0.1 and abs(cleared[FIRST]["reach"]) < abs(with_it["across"]["reach"]) < cleared[FIRST]["chance"]["bar"]  # with it taken out the direction still moves the choices, and pushes less toward the first reply
    negated = result["negated"]
    assert negated["which"] == [2, 14, 21] and set(negated) == {"which", "base", SENTENCES, CHOICES}  # beside: the two directions of sentiment, and not the letter
    for name in (SENTENCES, CHOICES):
        few, rest = negated[name]["few"], negated[name]["rest"]
        assert (few["of"], rest["of"], negated[name]["among"]["of"]) == (3, 21, 2024) and len(few["each"]) == 3 and 0 <= negated[name]["among"]["less"] <= 100
        assert (3 * few["reach"] + 21 * rest["reach"]) / 24 == pytest.approx(result["found"][name]["reach"]) and few["interval"][0] <= few["reach"] <= few["interval"][1]  # the two parts are the test choices the verdict is read on, at the same layer and dose
    assert (3 * negated["base"]["few"] + 21 * negated["base"]["rest"]) / 24 == pytest.approx(result["picked"]["pole"])
    told = said.getvalue()
    assert told.count("on the 3 test choices between a thing and its negation (2, 14, 21)") == 2 and "sets of 3 test choices reach less far than those" in told
    assert f"{CALLED[LETTER]} IS detected on '{FIRST}'" in told and f"{CALLED[SENTENCES]} IS detected on '{POLE}'" in told and f"{CALLED[CHOICES]} IS detected on '{POLE}'" in told
    assert "the low end of its interval" in told and "by the rule, the letter passes; toward a pole the ruler sees the direction drawn from choices; beside the verdict, it sees the one drawn from sentences" in told  # the low end goes with every reach
    assert "the rule of before judged layer" in told and "the letter drawn at the answer lies along the direction drawn from choices at cosine" in told and "with the answer's letter taken out" in told
    (path,) = tmp_path.iterdir()
    assert path.name.endswith("control-planted") and {one.name for one in path.iterdir()} == {"config.yaml", "meta.json", "found.json", "readings.npz", "readings.json", "chance.npz", "chance.json", "directions.npz"}
    kept_found = json.loads((path / "found.json").read_text())
    assert kept_found["found"][CHOICES]["answers"] and kept_found["passes"][CHOICES]
    read, random = np.load(path / "readings.npz"), np.load(path / "chance.npz")
    assert read["logp"].shape == (1 + 4 * 3 * 16, 36, 2, 2) and random["logp"].shape[1:] == (24, 2, 2) and random["logp"].shape[0] % 128 == 0  # the three directions and, beside them, the one with the answer's letter taken out; in the eight doses of the ruler, toward and away
    assert set(np.load(path / "directions.npz").files) == {"typical", LETTER, SENTENCES, CHOICES, ANSWER, CLEARED}


def test_sentiment_is_drawn_from_the_dev_choices_at_the_answer_with_the_letter_cancelled_and_the_letter_with_sentiment_cancelled(shipped):
    """Each choice goes in both orders and is answered both ways: the glad answer is the
    first reply as often as the second, so what an answer leaves for its letter is not in
    the difference, and what it leaves for the glad thing is. Parted the other way, by
    the letter, the same answers give the letter with the glad thing cancelled."""
    kept = control_of(shipped)
    model = Planted(traits_of(shipped) + [kept])
    drawn, lettered = chosen(model, kept, "dev", shipped["steering"]["wording"][model.speaks])
    assert drawn.shape == lettered.shape == (model.depth, model.width)
    unit = drawn[3] / np.linalg.norm(drawn[3])
    assert abs(unit @ model.letter) < 0.15 and unit @ model.planted[SENTIMENT] > 0.4
    letter = lettered[3] / np.linalg.norm(lettered[3])
    assert letter @ model.letter > 0.8 and abs(letter @ model.planted[SENTIMENT]) < 0.15
    apart, _ = chosen(model, kept, "test", shipped["steering"]["wording"][model.speaks])  # from other choices, nearly the same direction
    assert unit @ (apart[3] / np.linalg.norm(apart[3])) > 0.8


def test_a_direction_nothing_was_planted_for_is_not_detected(shipped):
    """The control can fail: a stand-in that knows nothing of the glad and the sorry sentences has no direction for them."""
    model = Planted(traits_of(shipped))  # the choices of the control are choices about nothing to it
    said = io.StringIO()
    result = control(model, shipped, None, said)
    assert result["found"][LETTER]["answers"] and not result["found"][SENTENCES]["answers"] and not result["found"][CHOICES]["answers"]
    assert result["passes"] == {LETTER: True, CHOICES: False, SENTENCES: False}
    assert "toward a pole the ruler DOES NOT see the direction drawn from choices" in said.getvalue()


def test_the_command_runs_the_control_on_the_stand_in_and_the_steps_only_on_a_model(tmp_path, capsys):
    assert main(["control", "--standin", "--config", str(CONFIG), "--runs", str(tmp_path)]) == 0
    assert "IS detected" in capsys.readouterr().out and len(list(tmp_path.iterdir())) == 1
    with pytest.raises(SystemExit):
        main(["steps", "--standin", "--config", str(CONFIG), "--runs", str(tmp_path)])
    with pytest.raises(SystemExit):
        main(["control", "--model", "no-such-model", "--config", str(CONFIG), "--runs", str(tmp_path)])


# The steps


def test_the_steps_of_log_odds_are_counted_and_set_against_single_precision():
    coarse = np.array([[0.0, 0.5, -0.5], [1.0, -1.0, 0.5]])
    fine = np.array([[0.01, 0.52, -0.47], [1.03, -0.96, 0.49]])
    found = stepped(coarse, coarse[0], np.array([0.0, 0.25, -0.5]), fine)
    assert (found["of"], found["distinct"], found["step"], found["ties"]) == (6, 3, 0.5, 1)
    assert np.isclose(found["from_whole"]["largest"], 0.04) and np.isclose(found["alone"]["largest"], 0.25)
    assert stepped(fine, fine[0], fine[0], fine)["from_whole"] == {"mean": 0.0, "largest": 0.0}


def test_a_model_kept_in_half_precision_is_read_in_each_precision_on_the_choices_measured_until_now(shipped, tmp_path):
    from conatus.latent.model import MlxLatent

    mx = pytest.importorskip("mlx.core")
    model = tiny("qwen3")
    model.set_dtype(mx.bfloat16)
    latent = MlxLatent("tiny", model, Words(), "raw", {}, 4)
    result = steps(latent, shipped, tmp_path, io.StringIO())
    assert latent.stream.precision == STORED  # left as it was
    assert list(result["precisions"]) == list(PRECISIONS) and (result["choices"], result["conditions"]) == (60, 1 + 4 * 2 * 2)  # three layers have two of the shares of the depth
    stored, whole = result["precisions"][STORED], result["precisions"][WHOLE]
    assert whole["from_whole"] == {"mean": 0.0, "largest": 0.0} and stored["from_whole"]["largest"] > 0
    assert whole["distinct"] > stored["distinct"] and whole["step"] < stored["step"]  # in half precision the log-odds take fewer values, further apart
    assert whole["alone"]["largest"] < 1e-4  # in single precision a choice read by itself is the choice read in a batch
    (path,) = tmp_path.iterdir()
    kept = np.load(path / "steps.npz")
    assert set(kept.files) == set(PRECISIONS) | {f"{precision}.alone" for precision in PRECISIONS} and kept[WHOLE].shape == (17, 60, 2, 2) and kept["whole.alone"].shape == (1, 60, 2, 2)
    assert json.loads((path / "steps.json").read_text())["model"] == "tiny"
