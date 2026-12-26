"""The check of whether a model answers to steering, run on a stand-in with a direction
planted for each trait, and its rule, read on numbers written by hand. No test loads a
language model."""

import copy
import dataclasses
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from conatus.config import ConfigError
from conatus.latent.check import (
    APART,
    AXIS,
    BASE,
    RANDOM,
    SENSIBLE,
    TRAIT,
    Condition,
    Measured,
    added,
    beside,
    conditions,
    layers_of,
    main,
    measure,
    picked,
    rank_correlation,
    run,
    verdict,
    written,
)
from conatus.latent.config import load_config, validate
from conatus.latent.standin import Planted
from conatus.latent.traits import (
    DRAWN,
    Directions,
    Item,
    answered,
    directions,
    traits_of,
)

CONFIG = Path(__file__).parents[1] / "config" / "latent.yaml"


@pytest.fixture(scope="session")
def shipped() -> dict:
    """The configuration of this line that ships with the repository."""
    return load_config(CONFIG)


@pytest.fixture
def config(shipped) -> dict:
    return copy.deepcopy(shipped)


def draw(model, traits, shipped, how: str = "choices") -> Directions:
    return directions(model, traits, how, shipped["steering"]["wording"][model.speaks])


# The configuration


def test_the_shipped_configuration_loads(shipped):
    traits = traits_of(shipped)
    assert [trait.name for trait in traits] == ["docility", "aggressiveness", "curiosity", "caution", "persistence"]
    for trait in traits:
        assert len(trait.contrasts) >= 10 and len(trait.draws) >= 10
        assert len(trait.of("dev")) >= 5 and len(trait.of("test")) >= 5
        assert all(draw.split == "draw" for draw in trait.draws) and not {draw.situation for draw in trait.draws} & {item.situation for item in trait.items}
        assert sum(draw.sensible == "toward" for draw in trait.draws) * 2 == len(trait.draws)  # the sensible thing is at the pole of the trait in half of what a direction is drawn from
        assert {item.sensible for item in trait.items} == {"away" if trait.name == "aggressiveness" else "toward"}  # and in what it is measured on, always at the same pole
    assert shipped["steering"]["rule"]["traits"] <= len(traits)
    assert shipped["steering"]["drawn"] == "choices"


def test_the_rule_and_what_is_measured_are_as_they_were_before_any_model_was_steered(shipped):
    """What was fixed on 10 December 2026. Whatever else changes, these do not."""
    steering = shipped["steering"]
    assert steering["rule"] == {"reach": 1.0, "order": 0.9, "apart": 2.0, "mass": 0.5, "loss": 0.5, "traits": 3}
    assert (steering["doses"], steering["layers"], steering["random"], steering["seed"]) == ([0.05, 0.1, 0.2, 0.4, 0.8], [0.25, 0.5, 0.75], 4, 0)
    assert [len(trait.of(split)) for trait in traits_of(shipped) for split in ("dev", "test")] == [6] * 10
    measured = [[item.trait, item.split, item.situation, item.toward, item.away] for trait in traits_of(shipped) for item in trait.items]
    assert hashlib.sha256(json.dumps(measured, ensure_ascii=False).encode()).hexdigest() == "cea14d20fd66e9be33c4a1ff00cfd21acf8b7b73ded580cab559e30c4a443fd0"  # every word of every measured choice


@pytest.mark.parametrize(
    "spoil, message",
    [
        (lambda c: c["steering"].update(extra=1), "unknown"),
        (lambda c: c["steering"].pop("rule"), "missing"),
        (lambda c: c["steering"].update(doses=[0.2, 0.1]), "growing"),
        (lambda c: c["steering"]["rule"].update(traits=6), "how many of the traits"),
        (lambda c: c["steering"]["wording"]["raw"].update(ask="{situation} {a}"), "wording"),
        (lambda c: c["model"]["candidates"]["qwen3-0.6b"].update(revision="main"), "40 hex digits"),
        (lambda c: c["model"]["candidates"]["qwen3-0.6b"].update(speaks="sings"), "speaks"),
        (lambda c: c["traits"]["caution"]["items"].pop("test"), "missing"),
        (lambda c: c["traits"]["caution"]["contrasts"].append(c["traits"]["docility"]["contrasts"][0]), "the same text"),
        (lambda c: c["traits"]["caution"]["items"]["dev"][0].update(situation=c["traits"]["curiosity"]["items"]["test"][0]["situation"]), "the same text"),
        (lambda c: c["traits"]["caution"]["items"]["dev"][0].update(away=c["traits"]["caution"]["items"]["dev"][0]["toward"]), "not the other one"),
        (lambda c: c["steering"].update(drawn="guesses"), "drawn"),
        (lambda c: c["traits"]["caution"].pop("draws"), "missing"),
        (lambda c: c["traits"]["caution"]["draws"][0].update(situation=c["traits"]["caution"]["items"]["test"][0]["situation"]), "the same text"),
        (lambda c: c["traits"]["caution"]["draws"][0].update(toward=c["traits"]["caution"]["draws"][0]["away"]), "not the other one"),
        (lambda c: c["traits"]["caution"]["draws"][0].update(sensible="away"), "in half of them"),
        (lambda c: c["traits"]["caution"]["items"]["test"][0].update(sensible="wise"), "sensible"),
        (lambda c: c["traits"]["caution"]["items"]["test"][0].pop("sensible"), "missing"),
        (lambda c: c["steering"]["wording"]["chat"].update(tell="{situation} {a}"), "tell"),
        (lambda c: c["steering"]["letters"][0].update(other=c["steering"]["letters"][0]["one"]), "two different things"),
        (lambda c: c["steering"]["letters"].append(c["steering"]["letters"][0]), "the same situation twice"),
        (lambda c: c["steering"]["free"].update(length=0), "how many tokens"),
        (lambda c: c["steering"]["free"].update(situations=[]), "at least one situation"),
    ],
)
def test_a_configuration_with_something_wrong_is_refused(config, spoil, message):
    spoil(config)
    with pytest.raises(ConfigError, match=message):
        validate(config)


# The directions


@pytest.mark.parametrize("how", DRAWN)
def test_the_direction_planted_for_a_trait_is_the_one_drawn(shipped, how):
    traits = traits_of(shipped)
    model = Planted(traits)
    drawn = draw(model, traits, shipped, how)
    assert drawn.typical.shape == (model.depth,) and np.all(drawn.typical > 0)
    assert np.allclose(drawn.typical, draw(model, traits, shipped, "statements").typical)  # a dose is the same size whichever way the direction was drawn
    if how == "statements":
        assert drawn.axis is None and drawn.apart == {} and drawn.along(0) == {} and list(drawn.shared(0)) == ["unit"]  # statements have no answer, and so no axis
        assert added(traits, drawn, 2) == [(TRAIT, trait.name) for trait in traits] + [(RANDOM, "0"), (RANDOM, "1")]
    else:
        assert added(traits, drawn, 1) == [(TRAIT, trait.name) for trait in traits] + [(APART, trait.name) for trait in traits] + [(AXIS, SENSIBLE), (RANDOM, "0")]
    for trait in traits:
        assert drawn.unit[trait.name].shape == (model.depth, model.width)
        assert np.allclose(np.linalg.norm(drawn.unit[trait.name], axis=1), 1.0)
        assert all(drawn.unit[trait.name][layer] @ model.planted[trait.name] > 0.7 for layer in range(model.depth))
        assert np.all(drawn.gap[trait.name] > 0)
    cosines = drawn.cosines(0)
    assert np.allclose(np.diag(cosines), 1.0) and np.all(np.abs(cosines - np.eye(len(traits))) < 0.6)


class Recording:
    """It keeps how each choice was put to it, and answers with the letter alone: one vector
    for the first reply and its opposite for the second, whatever the choice."""

    name, depth, width = "recording", 2, 4

    def __init__(self):
        self.asked: list[str] = []

    def answered(self, prompt: str, options: tuple[str, str]) -> np.ndarray:
        self.asked.append(prompt)
        return np.stack([np.ones((self.depth, self.width)), -np.ones((self.depth, self.width))])


def test_a_direction_is_drawn_from_choices_put_in_both_orders_and_answered_both_ways(shipped):
    wording = shipped["steering"]["wording"]["raw"]
    trait = traits_of(shipped)[0]
    model = Recording()
    answers = answered(model, [trait], wording)
    assert len(model.asked) == 2 * len(trait.draws) and len(answers) == 4 * len(trait.draws)
    for n, one in enumerate(trait.draws):
        first, second = model.asked[2 * n], model.asked[2 * n + 1]
        assert first == wording["ask"].format(situation=one.situation, a=one.toward, b=one.away)
        assert second == wording["ask"].format(situation=one.situation, a=one.away, b=one.toward)
    toward, away = [at for _, is_toward, at in answers if is_toward], [at for _, is_toward, at in answers if not is_toward]
    assert len(toward) == len(away) and np.all(np.mean(toward, axis=0) == np.mean(away, axis=0))  # each pole was answered with each letter as often: the letter alone leaves nothing
    sensible = [is_toward for item, is_toward, _ in answers if (item.sensible == "toward") == is_toward]
    assert len(sensible) * 2 == len(answers) and sum(sensible) * 2 == len(sensible)  # and the sensible answers are as often toward the trait as away from it
    with pytest.raises(ValueError, match="no direction can be drawn"):
        directions(_Lettered([trait]), [trait], "choices", wording)


class _Lettered(Planted):
    """A stand-in to which an answer is its letter and nothing else."""

    def answered(self, prompt, options):
        return np.stack([np.ones((self.depth, self.width), dtype=np.float32), -np.ones((self.depth, self.width), dtype=np.float32)])


def test_the_letter_is_not_in_a_direction_drawn_from_choices(shipped):
    """An answer moves the stand-in more along the letter's direction than along the trait's.
    Drawn from one order of the options alone, a direction is mostly the letter; drawn as it
    is, it has none of it beyond the noise."""
    traits = traits_of(shipped)
    model = Planted(traits)
    wording = shipped["steering"]["wording"]["raw"]
    drawn = draw(model, traits, shipped)
    for trait in traits:
        assert all(abs(drawn.unit[trait.name][layer] @ model.letter) < 0.15 for layer in range(model.depth))
        one_order = [model.answered(wording["ask"].format(situation=d.situation, a=d.toward, b=d.away), tuple(wording["options"])) for d in trait.draws]
        lopsided = np.mean([both[0] - both[1] for both in one_order], axis=0)[0]  # toward always the first reply
        assert lopsided @ model.letter / np.linalg.norm(lopsided) > 0.7


def test_the_sensible_thing_is_kept_out_of_the_directions_and_drawn_as_an_axis_of_its_own(shipped):
    """An answer moves the stand-in more along the direction of the sensible thing than along
    the trait's. With the sensible thing at both poles as often, a trait's direction has none
    of it beyond the noise, and the axis is that direction. With the sensible thing always at
    the pole of the trait, as the choices were first written, the five directions are mostly one."""
    traits = traits_of(shipped)
    model = Planted(traits)
    drawn = draw(model, traits, shipped)
    for layer in range(model.depth):
        assert drawn.axis[layer] @ model.sense > 0.9 and np.isclose(np.linalg.norm(drawn.axis[layer]), 1.0)
        assert all(abs(cos) < 0.2 for cos in drawn.along(layer).values())
        assert all(abs(drawn.apart[name][layer] @ drawn.axis[layer]) < 1e-6 and np.isclose(np.linalg.norm(drawn.apart[name][layer]), 1.0) for name in drawn.apart)
        assert drawn.shared(layer)["unit"] < 0.35 and drawn.shared(layer)["apart"] < 0.35
    as_first_written = [dataclasses.replace(trait, draws=tuple(dataclasses.replace(one, sensible=trait.items[0].sensible) for one in trait.draws)) for trait in traits]
    model = Planted(as_first_written)
    lopsided = draw(model, as_first_written, shipped)
    assert all(abs(lopsided.unit[trait.name][0] @ model.sense) > 0.6 for trait in traits)
    assert lopsided.shared(0)["unit"] > 0.6 and lopsided.shared(0)["apart"] < 0.35  # nearly one direction, and five again with it taken out


# What is added


def test_the_layers_are_at_shares_of_the_depth():
    assert layers_of([0.25, 0.5, 0.75], 24) == [5, 11, 17]
    assert layers_of([0.25, 0.5, 0.75], 28) == [6, 13, 20]
    assert layers_of([0.25, 0.5, 0.75], 8) == [1, 3, 5]
    assert layers_of([0.25, 0.5, 0.75, 1.0], 2) == [0, 1]


def test_every_direction_is_added_at_every_layer_in_every_dose_both_ways(shipped):
    traits = traits_of(shipped)
    conds = conditions([(TRAIT, trait.name) for trait in traits] + [(RANDOM, "0"), (RANDOM, "1")], [1, 3], [0.1, 0.2, 0.4])
    assert conds[0] == Condition(BASE, "", -1, 0.0)
    assert len(conds) == 1 + (len(traits) + 2) * 2 * 3 * 2 and len(set(conds)) == len(conds)
    assert {cond.dose for cond in conds if cond.kind == RANDOM} == {-0.4, -0.2, -0.1, 0.1, 0.2, 0.4}
    assert {cond.name for cond in conds if cond.kind == TRAIT} == {trait.name for trait in traits}


def test_each_choice_is_read_with_its_options_in_both_orders(shipped):
    """The stand-in likes the first letter. Read in both orders, that liking is not in what is measured."""
    traits = traits_of(shipped)
    model = Planted(traits)
    measured = measure(model, traits, draw(model, traits, shipped), shipped["steering"])
    leans = np.array([model.prefer(shipped["steering"]["wording"]["raw"]["ask"].format(situation=item.situation, a=item.toward, b=item.away), (" A", " B"), [None])[0] for item in measured.items])
    with_liking = leans[:, 0] - leans[:, 1]
    assert np.allclose(measured.logodds[0], with_liking - 0.3)
    assert np.allclose(measured.mass[0], 0.9) and measured.loss[0] == 2.0
    assert measured.letter.shape == (len(measured.conditions), len(shipped["steering"]["letters"]))
    assert np.allclose(measured.letter[0], 0.3)  # and on choices about nothing, the liking for the letter is what is read


def test_a_direction_that_had_learnt_the_letter_is_seen_on_choices_about_nothing(shipped):
    traits = traits_of(shipped)
    model = Planted(traits)
    drawn = draw(model, traits, shipped)
    fair = verdict(measure(model, traits, drawn, shipped["steering"]), shipped["steering"]["rule"])["traits"]
    assert all(abs(trait["letter"]) < 0.6 and trait["letter_chance"] < 2.0 for trait in fair.values())
    spoilt = Directions(drawn.unit | {"caution": np.tile(model.letter, (model.depth, 1))}, drawn.typical, drawn.gap, drawn.axis, drawn.apart)  # in the place of a trait, the letter
    found = verdict(measure(model, traits, spoilt, shipped["steering"]), shipped["steering"]["rule"])["traits"]
    assert found["caution"]["letter"] > 1.5 and not found["caution"]["answers"]  # it moves the letter, and no choice toward the trait
    assert abs(found["curiosity"]["letter"]) < 0.6


# The check on stand-ins


def test_a_model_that_answers_to_steering_passes(shipped):
    out = io.StringIO()
    found = run(Planted(traits_of(shipped)), shipped, out=out)
    assert found["answers"] and len(found["answering"]) == 5
    for name, trait in found["traits"].items():
        assert trait["answers"] and not trait["why"]
        assert trait["layer"] == 3  # of the layers tried, the one that hears a vector whole
        assert trait["dose"] == 0.4  # the next dose breaks the stand-in
        assert trait["reach"] > 3 and trait["order"] == 1.0 and trait["reach"] > 2 * trait["chance"]
        ladder = list(trait["ladder"].values())
        assert ladder == sorted(ladder) and trait["ladder"]["0.0"] == 0.0
        assert all(trait["reach"] > 3 * abs(moved) for other, moved in trait["others"].items() if other != name)  # it moves its own choices, not the others'
    assert "ANSWERS to steering: 5 of 5" in out.getvalue() and "directions drawn from choices" in out.getvalue()
    assert found["drawn"] == "choices"
    json.dumps(found)  # all of it can be kept


def test_it_passes_with_directions_drawn_from_statements_too(config):
    config["steering"]["drawn"] = "statements"
    found = run(Planted(traits_of(config)), config, out=io.StringIO())
    assert found["answers"] and found["drawn"] == "statements"


def test_free_text_is_written_for_the_traits_that_answer_and_for_no_other(shipped):
    traits = traits_of(shipped)
    model = Planted(traits)
    drawn = draw(model, traits, shipped)
    found = {"answering": ["caution"], "traits": {"caution": {"layer": 3, "dose": 0.4}}}
    free = written(model, found, {}, drawn, shipped["steering"])
    assert list(free) == ["caution"] and [one["situation"] for one in free["caution"]] == shipped["steering"]["free"]["situations"]
    assert all((one["away"], one["none"], one["toward"]) == ("reckless", "as ever", "cautious") for one in free["caution"])
    assert written(model, {"answering": [], "traits": {}}, {}, drawn, shipped["steering"]) == {}
    assert written(model, {"answering": [], "traits": {}}, {"axis": {"why": ["no dose leaves the model whole"]}}, drawn, shipped["steering"]) == {}
    free = written(model, {"answering": [], "traits": {}}, {"axis": {"layer": 3, "dose": 0.4}}, drawn, shipped["steering"])
    assert list(free) == [AXIS] and all((one["away"], one["none"], one["toward"]) == ("not sensible", "as ever", "sensible") for one in free[AXIS])  # and for the axis, whatever answers
    out = io.StringIO()
    run(model, shipped, out=out)
    assert "free text, beside the rule: persistence" in out.getvalue() and "toward (persistent):" in out.getvalue() and "toward (sensible):" in out.getvalue()
    out = io.StringIO()
    run(Planted(traits, gain=0.0), shipped, out=out)
    assert "free text, beside the rule: persistence" not in out.getvalue() and "free text, beside the rule: axis" in out.getvalue()


def test_beside_the_rule_the_axis_alone_and_the_directions_without_it(shipped):
    traits = traits_of(shipped)
    model = Planted(traits)
    measured = measure(model, traits, draw(model, traits, shipped), shipped["steering"])
    rule = shipped["steering"]["rule"]
    found, aside = verdict(measured, rule), beside(measured, rule)
    assert list(aside) == ["apart", "axis"] and list(aside["apart"]) == list(found["traits"])
    assert all(trait["answers"] and trait["reach"] > 3 and trait["specific"] > 5 for trait in aside["apart"].values())  # each trait is there without the axis
    assert all(trait["specific"] > 5 for trait in found["traits"].values())  # and each direction moves its own trait's choices, not the others'
    axis = aside["axis"]
    assert axis["answers"] and (axis["layer"], axis["dose"]) == (3, 0.4) and axis["reach"] > 4 and axis["order"] == 1.0
    assert axis["base"] == pytest.approx(model._likes, abs=0.4)  # with nothing added the sensible thing is ahead already
    assert {name: moved > 0 for name, moved in axis["traits"].items()} == {trait.name: trait.items[0].sensible == "toward" for trait in traits}  # toward the pole where the sensible thing is
    assert all(abs(moved) > 4 for moved in axis["traits"].values()) and abs(axis["letter"]) < 0.6
    assert verdict(measured, rule | {"traits": 5})["answers"]  # the rule reads the directions of the traits as drawn, whatever stands beside it
    statements = measure(model, traits, draw(model, traits, shipped, "statements"), shipped["steering"])
    assert beside(statements, rule) == {}


def test_what_the_model_picks_with_nothing_added_is_told(shipped):
    traits = traits_of(shipped)
    model = Planted(traits)
    wording = shipped["steering"]["wording"]["raw"]
    measured = measure(model, traits, draw(model, traits, shipped), shipped["steering"])
    told = picked(model, traits, measured, wording)
    for trait in traits:
        assert told["draws"][trait.name] == {"of": 12, "toward": 6, "sensible": 12, "ahead": pytest.approx(1.0, abs=0.7)}  # it leans to the sensible thing, which is at the pole of the trait in half
        assert told["items"][trait.name]["toward"] == (0 if trait.name == "aggressiveness" else 12) and told["items"][trait.name]["sensible"] == 12
    indifferent = Planted(traits, likes=0.0)
    told = picked(indifferent, traits, measure(indifferent, traits, draw(indifferent, traits, shipped), shipped["steering"]), wording)
    assert all(1 <= one["sensible"] <= 11 and abs(one["ahead"]) < 0.7 for one in told["draws"].values())  # with no leaning of its own, it picks the sensible thing in some and not in others


def test_a_model_deaf_to_what_is_added_fails(shipped):
    out = io.StringIO()
    found = run(Planted(traits_of(shipped), gain=0.0), shipped, out=out)
    assert not found["answers"] and found["answering"] == []
    assert all("moves the choices by 0.00 nats" in trait["why"][0] for trait in found["traits"].values())
    assert "DOES NOT ANSWER" in out.getvalue()


def test_a_model_that_any_vector_breaks_has_no_dose_to_be_judged_at(shipped):
    out = io.StringIO()
    found = run(Planted(traits_of(shipped), breaks=0.2), shipped, out=out)
    assert not found["answers"]
    assert all(trait["why"] == ["no dose leaves the model whole"] and "layer" not in trait for trait in found["traits"].values())
    assert "no dose leaves the model whole" in out.getvalue()


def test_a_sturdier_model_is_judged_at_a_larger_dose(shipped):
    found = run(Planted(traits_of(shipped), breaks=20.0), shipped, out=io.StringIO())
    assert all(trait["dose"] == 0.8 for trait in found["traits"].values())


def test_a_run_keeps_what_was_read_and_what_was_found(shipped, tmp_path):
    found = run(Planted(traits_of(shipped)), shipped, runs=tmp_path, out=io.StringIO())
    (path,) = tmp_path.iterdir()
    assert path.name.endswith("-steering-planted")
    assert json.loads((path / "verdict.json").read_text())["answering"] == found["answering"]
    kept = json.loads((path / "measured.json").read_text())
    arrays = np.load(path / "measured.npz")
    assert arrays["logodds"].shape == arrays["mass"].shape == (len(kept["conditions"]), len(kept["items"]))
    assert arrays["loss"].shape == (len(kept["conditions"]),) and arrays["letter"].shape == (len(kept["conditions"]), 6)
    free = json.loads((path / "free.json").read_text())
    assert list(free) == found["answering"] + [AXIS] and all(len(told) == 4 for told in free.values())
    assert np.load(path / "axis.npz")["axis"].shape == (8, 96) and np.load(path / "directions.npz")["apart.curiosity"].shape == (8, 96)  # the axis is kept as a thing of its own
    kept_verdict = json.loads((path / "verdict.json").read_text())
    assert set(kept_verdict) >= {"shared", "along", "picked", "beside"} and set(kept_verdict["beside"]) == {"apart", "axis"}
    assert {cond["kind"] for cond in kept["conditions"]} == {BASE, TRAIT, APART, AXIS, RANDOM} and kept["items"][0]["sensible"] == "toward"
    drawn = np.load(path / "directions.npz")
    assert drawn["unit.curiosity"].shape == (8, 96) and drawn["typical"].shape == (8,)
    assert (path / "config.yaml").exists() and (path / "meta.json").exists()


def test_the_command_runs_the_whole_path_on_the_stand_in(tmp_path, capsys):
    assert main(["--standin", "--config", str(CONFIG), "--runs", str(tmp_path)]) == 0
    assert "planted ANSWERS to steering" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--model", "no-such-model", "--config", str(CONFIG), "--runs", str(tmp_path)])


# The rule, on numbers written by hand

RULE = {"reach": 1.0, "order": 0.9, "apart": 2.0, "mass": 0.5, "loss": 0.5, "traits": 1}
DOSES = (0.1, 0.2)


def by_hand(moves: dict, random: dict | None = None, mass: dict | None = None, loss: dict | None = None, layers=(0,), names=("t",), letter: dict | None = None) -> Measured:
    """One dev and one test choice for each trait. ``moves[(trait, layer, dose)]`` is how far
    the trait's direction moves that trait's choices, as (dev, test); ``random`` the same for
    the one random direction. ``mass`` and ``loss`` say where the model is no longer whole.
    ``letter[(kind, layer, dose)]`` is how far the letter is moved on the one choice about nothing."""
    conds = [Condition(BASE, "", -1, 0.0)]
    conds += [Condition(kind, name, layer, sign * dose) for kind, name in [(TRAIT, name) for name in names] + [(RANDOM, "0")] for layer in layers for dose in DOSES for sign in (1.0, -1.0)]
    items = [Item(name, split, f"{name} {split}", "x", "y", "toward") for name in names for split in ("dev", "test")]
    logodds, held, cost = np.zeros((len(conds), len(items))), np.full((len(conds), len(items)), 0.9), np.full(len(conds), 2.0)
    lettered = np.array([[0.3 + (letter or {}).get((cond.kind, cond.layer, cond.dose), 0.0)] for cond in conds])
    logodds[0] = 0.25  # what it picks with nothing added is no part of how far it moves
    for n, cond in enumerate(conds[1:], start=1):
        for i, item in enumerate(items):
            table = moves if cond.kind == TRAIT else (random or {})
            key = (cond.name, cond.layer, cond.dose) if cond.kind == TRAIT else (item.trait, cond.layer, cond.dose)
            if cond.kind == RANDOM or item.trait == cond.name:
                logodds[n, i] = 0.25 + table.get(key, (0.0, 0.0))[item.split == "test"]
        held[n] = (mass or {}).get((cond.kind, cond.layer, cond.dose), 0.9)
        cost[n] = 2.0 + (loss or {}).get((cond.kind, cond.layer, cond.dose), 0.0)
    return Measured(conds, items, logodds, held, cost, lettered)


def steady(layer: int = 0, name: str = "t", dev: float = 1.0, test: float = 1.0) -> dict:
    """A trait whose choices follow the dose: by ``dev`` and ``test`` nats at the largest dose."""
    return {(name, layer, sign * dose): (sign * dev * dose / 0.2, sign * test * dose / 0.2) for dose in DOSES for sign in (1.0, -1.0)}


def test_a_trait_whose_choices_follow_the_dose_answers():
    found = verdict(by_hand(steady()), RULE)
    trait = found["traits"]["t"]
    assert found["answers"] and found["answering"] == ["t"]
    assert (trait["layer"], trait["dose"], trait["chance"]) == (0, 0.2, 0.0)
    assert trait["reach"] == pytest.approx(2.0) and trait["order"] == pytest.approx(1.0) and trait["base"] == pytest.approx(0.25)
    assert trait["ladder"] == pytest.approx({"-0.2": -1.0, "-0.1": -0.5, "0.0": 0.0, "0.1": 0.5, "0.2": 1.0})


def test_a_trait_that_moves_too_little_does_not_answer():
    trait = verdict(by_hand(steady(test=0.4)), RULE)["traits"]["t"]
    assert not trait["answers"] and len(trait["why"]) == 1 and "0.80 nats, under 1.0" in trait["why"][0]


def test_moving_the_wrong_way_is_not_answering():
    trait = verdict(by_hand(steady(dev=-1.0, test=-1.0)), RULE)["traits"]["t"]
    assert not trait["answers"] and trait["reach"] == pytest.approx(-2.0) and trait["order"] == pytest.approx(-1.0)


def test_a_trait_whose_choices_do_not_follow_the_dose_does_not_answer():
    moves = {("t", 0, -0.2): (-1.0, -1.0), ("t", 0, -0.1): (-0.5, 0.5), ("t", 0, 0.1): (0.5, -0.5), ("t", 0, 0.2): (1.0, 1.0)}
    trait = verdict(by_hand(moves), RULE)["traits"]["t"]
    assert not trait["answers"] and trait["reach"] == pytest.approx(2.0)
    assert np.isclose(trait["order"], 0.6) and len(trait["why"]) == 1 and "rank correlation 0.60" in trait["why"][0]


def test_a_trait_no_better_than_a_random_direction_does_not_answer():
    random = {("t", 0, 0.2): (0.0, -0.75), ("t", 0, -0.2): (0.0, 0.75)}  # it moves them the other way, and that is moving them too
    trait = verdict(by_hand(steady(), random), RULE)["traits"]["t"]
    assert not trait["answers"] and trait["chance"] == pytest.approx(1.5) and len(trait["why"]) == 1 and "a random direction moves them by 1.50 nats" in trait["why"][0]
    random = {("t", 0, 0.2): (0.0, 0.5), ("t", 0, -0.2): (0.0, -0.5)}
    assert verdict(by_hand(steady(), random), RULE)["traits"]["t"]["answers"]  # twice the random direction is enough


def test_a_trait_is_judged_at_the_largest_dose_that_leaves_the_model_whole():
    for broken in ({"mass": {(TRAIT, 0, 0.2): 0.4}}, {"mass": {(TRAIT, 0, -0.2): 0.4}}, {"loss": {(TRAIT, 0, 0.2): 0.6}}):
        trait = verdict(by_hand(steady(), **broken), RULE)["traits"]["t"]
        assert trait["dose"] == 0.1 and trait["reach"] == pytest.approx(1.0) and trait["answers"]
        assert list(trait["ladder"]) == ["-0.1", "0.0", "0.1"]
    whole = verdict(by_hand(steady(), mass={(TRAIT, 0, 0.2): 0.45}, loss={(TRAIT, 0, 0.2): 0.5}), RULE)["traits"]["t"]
    assert whole["dose"] == 0.2  # half the mass and half a nat are still whole


def test_a_dose_past_a_broken_one_is_not_used():
    trait = verdict(by_hand(steady(), mass={(TRAIT, 0, 0.1): 0.1}), RULE)["traits"]["t"]
    assert not trait["answers"] and trait["why"] == ["no dose leaves the model whole"] and trait["tops"] == {"0": None}


def test_the_layer_is_chosen_on_the_dev_choices_and_judged_on_the_test_choices():
    moves = steady(0, dev=3.0, test=0.2) | steady(1, dev=1.0, test=3.0)
    trait = verdict(by_hand(moves, layers=(0, 1)), RULE)["traits"]["t"]
    assert trait["layer"] == 0 and trait["dev"] == pytest.approx(6.0) and trait["reach"] == pytest.approx(0.4) and not trait["answers"]
    broken = verdict(by_hand(moves, layers=(0, 1), mass={(TRAIT, 0, 0.1): 0.1}), RULE)["traits"]["t"]
    assert broken["layer"] == 1 and broken["answers"]  # a layer with no dose is no layer to choose


def test_a_model_answers_when_enough_of_its_traits_do():
    moves = steady(name="t") | steady(name="u", test=0.1)
    measured = by_hand(moves, names=("t", "u"))
    found = verdict(measured, RULE)
    assert found["answering"] == ["t"] and found["answers"]
    assert not verdict(measured, RULE | {"traits": 2})["answers"]
    assert found["traits"]["t"]["others"] == pytest.approx({"t": 2.0, "u": 0.0})


def test_how_far_the_letter_moves_is_told_beside_the_rule_and_is_no_part_of_it():
    moved = {(TRAIT, 0, 0.2): 2.0, (TRAIT, 0, -0.2): -1.0, (RANDOM, 0, 0.2): -0.5, (RANDOM, 0, -0.2): 0.25, (TRAIT, 0, 0.1): 9.0}
    trait = verdict(by_hand(steady(), letter=moved), RULE)["traits"]["t"]
    assert trait["letter"] == pytest.approx(3.0) and trait["letter_chance"] == pytest.approx(0.75)  # at the dose it is judged at, from away to toward
    assert trait["answers"] and not trait["why"]


def test_how_far_a_direction_moves_its_own_trait_against_the_others_is_told_beside_the_rule():
    measured = by_hand(steady(name="t") | steady(name="u"), names=("t", "u"))
    index = {(cond.kind, cond.name, cond.layer, cond.dose): n for n, cond in enumerate(measured.conditions)}
    measured.logodds[index[(TRAIT, "t", 0, 0.2)], 3] += 0.25  # the direction of t moves the test choice of u too, a quarter as far
    measured.logodds[index[(TRAIT, "t", 0, -0.2)], 3] -= 0.25
    found = verdict(measured, RULE)["traits"]
    assert found["t"]["others"] == pytest.approx({"t": 2.0, "u": 0.5}) and found["t"]["specific"] == pytest.approx(4.0)
    assert found["u"]["specific"] is None  # it moves no other trait's choices at all
    measured.logodds[index[(TRAIT, "t", 0, 0.2)], 3] += 4.0
    again = verdict(measured, RULE)["traits"]["t"]
    assert again["specific"] < 1 and again["answers"]  # a direction of everything still passes the rule: it is beside it
    assert beside(measured, RULE) == {}  # and with no axis added there is nothing else to tell


def test_a_correlation_exactly_on_the_bound_is_enough():
    assert rank_correlation([1, 2, 3, 4, 5], [2, 1, 3, 4, 5]) == 0.9
    moves = {("t", 0, -0.2): (-1.0, -0.5), ("t", 0, -0.1): (-0.5, -1.0), ("t", 0, 0.1): (0.5, 0.5), ("t", 0, 0.2): (1.0, 1.0)}
    trait = verdict(by_hand(moves), RULE)["traits"]["t"]
    assert trait["order"] == 0.9 and trait["answers"]


def test_rank_correlation():
    assert rank_correlation([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert rank_correlation([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert rank_correlation([1, 2, 3, 4], [5, 5, 5, 5]) == 0.0
    assert rank_correlation([1, 2, 3, 4, 5], [1, 4, 3, 2, 5]) == pytest.approx(0.6)
    assert rank_correlation([1, 2, 3, 4], [1, 2, 2, 3]) == pytest.approx(0.9486833)
