"""The axis drawn again, by what the model picks and before the answer: on a stand-in
that is along the axis before it answers, on one that is not, and on numbers written by
hand. No test loads a language model."""

import copy
import io
import json
from pathlib import Path

import numpy as np
import pytest

from conatus.config import ConfigError
from conatus.latent.axis import (
    ADDED,
    BEFORE,
    LETTER,
    OWN,
    asked,
    draw,
    halved,
    leaning,
    main,
    measure,
    moved,
    run,
    same,
    there,
)
from conatus.latent.check import (
    AXIS,
    BASE,
    RANDOM,
    SENSIBLE,
    Condition,
    Measured,
    layers_of,
)
from conatus.latent.config import load_config, validate
from conatus.latent.standin import Planted
from conatus.latent.traits import Item, answered, between, directions, traits_of

CONFIG = Path(__file__).parents[1] / "config" / "latent.yaml"


@pytest.fixture(scope="module")
def shipped() -> dict:
    return load_config(CONFIG)


@pytest.fixture(scope="module")
def traits(shipped):
    return traits_of(shipped)


def wording(shipped) -> dict:
    return shipped["steering"]["wording"]["raw"]


# The configuration


@pytest.mark.parametrize(
    "spoil, message",
    [
        (lambda c: c.pop("axis"), "missing"),
        (lambda c: c["axis"].update(shuffles=0), "split at random"),
        (lambda c: c["axis"].update(shuffles=2.5), "split at random"),
        (lambda c: c["axis"].update(extra=1), "unknown"),
    ],
)
def test_a_configuration_with_something_wrong_in_the_axis_is_refused(shipped, spoil, message):
    config = copy.deepcopy(shipped)
    spoil(config)
    with pytest.raises(ConfigError, match=message):
        validate(config)


# How a choice is put, before the answer


class Recording:
    """It keeps what it was asked, and says the first reply is ahead by a nat when the thing
    toward the trait comes first, and behind by a nat and a half when the other does."""

    name, depth, width = "recording", 2, 4

    def __init__(self):
        self.read: list[str] = []
        self.preferred: list[tuple] = []

    def asked(self, prompt: str) -> np.ndarray:
        self.read.append(prompt)
        return np.full((self.depth, self.width), float(len(self.read)))

    def prefer(self, prompt: str, options, additions) -> np.ndarray:
        self.preferred.append((prompt, options, additions))
        return np.array([[-0.2, -1.2]]) if len(self.preferred) % 2 else np.array([[-2.0, -0.5]])


def test_each_choice_is_put_in_both_orders_with_no_answer_and_read_where_it_is_about_to_come(shipped, traits):
    model, draws = Recording(), list(traits[0].draws)
    put = asked(model, draws, wording(shipped))
    assert [one.item for one in put] == draws and len(model.read) == 2 * len(draws)
    for n, one in enumerate(put):
        first, second = (wording(shipped)["ask"].format(situation=one.item.situation, a=a, b=b) for a, b in ((one.item.toward, one.item.away), (one.item.away, one.item.toward)))
        assert model.read[2 * n : 2 * n + 2] == [first, second]
        assert [(prompt, additions) for prompt, _, additions in model.preferred[2 * n : 2 * n + 2]] == [(first, [None]), (second, [None])]  # the same questions, with nothing added
        assert one.at.shape == (2, model.depth, model.width) and np.all(one.at[0] == 2 * n + 1) and np.all(one.at[1] == 2 * n + 2)
        assert np.allclose(one.first, [1.0, -1.5]) and one.lean == pytest.approx(1.25)  # toward the trait, the two orders averaged
    assert all(options == (" A", " B") for _, options, _ in model.preferred)


def test_the_upper_half_is_half_of_them_rounded_down():
    assert list(halved([3.0, 1.0, 2.0, 5.0])) == [True, False, False, True]
    assert list(halved([1.0, 2.0, 3.0])) == [False, False, True]
    assert list(halved([1.0, 1.0, 1.0, 1.0])) == [True, True, False, False]  # of values that are the same, the first


# The directions


def test_the_directions_are_drawn_at_the_answer_and_before_it(shipped, traits):
    """The stand-in picks the sensible thing every time, and before it answers it is along
    the direction of the sensible thing by how far it leans: all of ``own``, ``before`` and
    the axis of the check are that direction, and none of them is the letter's."""
    model = Planted(traits)
    drawn = draw(model, traits, wording(shipped))
    assert set(drawn.unit) == {OWN, BEFORE, LETTER, SENSIBLE} and len(drawn.put) == sum(len(trait.draws) for trait in traits)
    assert np.allclose(drawn.typical, directions(model, traits, "choices", wording(shipped)).typical)  # a dose is the size it is in the check
    assert np.allclose(drawn.unit[SENSIBLE], directions(model, traits, "choices", wording(shipped)).axis)  # and its axis is drawn as it draws it
    for layer in range(model.depth):
        assert all(np.isclose(np.linalg.norm(unit[layer]), 1.0) for unit in drawn.unit.values())
        assert drawn.unit[OWN][layer] @ model.sense > 0.9 and drawn.unit[OWN][layer] @ drawn.unit[SENSIBLE][layer] > 0.99
        assert drawn.unit[BEFORE][layer] @ model.sense > 0.8
        assert abs(drawn.unit[OWN][layer] @ model.letter) < 0.15 and abs(drawn.unit[BEFORE][layer] @ model.letter) < 0.25
        assert drawn.unit[LETTER][layer] @ model.letter > 0.7 and abs(drawn.unit[LETTER][layer] @ model.sense) < 0.25
    assert leaning(drawn.put) == {"of": 60, "lean": pytest.approx(1.0, abs=0.3), "sensible": 60, "neither": 0}


class Torn(Planted):
    """A stand-in that leans neither way on the choices of some traits."""

    def __init__(self, traits, torn: tuple[str, ...]):
        super().__init__(traits)
        self._torn = torn

    def _lean(self, choice):
        return 0.0 if choice is not None and choice.trait in self._torn else super()._lean(choice)


def test_a_choice_the_model_leans_neither_way_on_has_no_answer_of_its_own(shipped, traits):
    model = Torn(traits, ("caution",))
    drawn = draw(model, traits, wording(shipped))
    assert leaning(drawn.put) == {"of": 60, "lean": pytest.approx(0.8, abs=0.3), "sensible": 48, "neither": 12}
    rest = [(item, toward, at) for item, toward, at in answered(model, traits, wording(shipped)) if item.trait != "caution"]
    picked = between([at for item, toward, at in rest if (item.sensible == "toward") == toward], [at for item, toward, at in rest if (item.sensible == "toward") != toward])  # of the others it picks the sensible thing
    assert np.allclose(drawn.unit[OWN], picked / np.linalg.norm(picked, axis=-1, keepdims=True), atol=1e-6)
    with pytest.raises(ValueError, match="no answer of its own"):
        draw(Torn(traits, tuple(trait.name for trait in traits)), traits, wording(shipped))


# What is read: there, the same, and moved


def test_in_a_model_that_is_along_the_axis_before_it_answers_all_three_show(shipped, traits):
    out = io.StringIO()
    found = run(Planted(traits), shipped, out=out)
    assert found["layers"] == [1, 3, 5] and found["shuffles"] == shipped["axis"]["shuffles"]
    for layer in ("1", "3", "5"):
        assert all(found["there"][name][layer]["order"] > 0.9 and found["there"][name][layer]["reached"] == 0 for name in (OWN, BEFORE))
        assert found["there"][OWN][layer]["largest"] < 0.6  # dealt out at random, how far it leans goes with nothing
        assert found["same"][layer]["cosine"] > 0.8 and found["same"][layer]["reached"] == 0
        assert found["same"][layer]["cosine"] == pytest.approx(found["cosines"][layer]["before own"])
    own, before, letter = (found["added"][name] for name in ADDED)
    for one in (own, before):
        assert one["answers"] and (one["layer"], one["dose"]) == (3, 0.4) and one["reach"] > 3 and one["order"] == 1.0
        assert one["sensible"] == pytest.approx(one["reach"]) and (one["for"], one["of"]) == (30, 30)  # what it picks is the sensible thing
        assert abs(one["letter"]) < one["letter_chance"]
        assert list(one["layers"]) == ["1", "3", "5"] and one["layers"]["3"]["reach"] == pytest.approx(one["reach"])
    assert not letter["answers"] and abs(letter["reach"]) < 0.5  # the letter moves no choice toward what the model picks
    assert letter["layers"]["3"]["letter"] > 3 * letter["layers"]["3"]["letter_chance"]  # and it moves the letter: a direction read before the answer does something when added
    said = out.getvalue()
    assert "the model IS along it before it answers" in said and "IS the same one beyond chance" in said
    assert "own CLEARS the bars of a trait and before CLEARS them" in said
    assert "free text, beside the rule: before" in said and "toward (leaning far):" in said
    json.dumps(found)  # all of it can be kept


def test_in_a_model_where_the_axis_is_only_in_an_answer_read_none_of_it_shows_before(shipped, traits):
    """With ``ahead`` at zero the stand-in is nowhere along the direction of the sensible
    thing until it has read an answer. The axis is drawn at the answer as before, and moves
    the choices as before. Before the answer there is nothing to draw."""
    out = io.StringIO()
    found = run(Planted(traits, ahead=0.0), shipped, out=out)
    own, before = found["added"][OWN], found["added"][BEFORE]
    assert own["answers"] and own["reach"] > 3
    assert not before["answers"] and abs(before["reach"]) < own["reach"] / 3
    for layer in ("1", "3", "5"):
        assert abs(found["there"][OWN][layer]["order"]) < found["there"][OWN][layer]["largest"] and found["there"][OWN][layer]["reached"] > 10
        assert abs(found["same"][layer]["cosine"]) < found["same"][layer]["largest"] and found["same"][layer]["reached"] > 10
    said = out.getvalue()
    assert "the model IS NOT along it before it answers" in said and "IS NOT the same one beyond chance" in said
    assert "own CLEARS the bars of a trait and before DOES NOT CLEAR them" in said


def test_chance_is_read_on_the_same_choices_split_and_dealt_at_random(shipped, traits):
    model = Planted(traits)
    drawn = draw(model, traits, wording(shipped))
    layers = layers_of(shipped["steering"]["layers"], model.depth)
    assert same(drawn, layers, 50, 0) == same(drawn, layers, 50, 0)  # the same splits for the same seed
    assert same(drawn, layers, 50, 0)["3"]["largest"] != same(drawn, layers, 50, 1)["3"]["largest"]
    on = asked(model, [item for trait in traits for item in trait.items], wording(shipped))
    along = there(on, drawn.unit[OWN], layers, 50, 0)
    assert along == there(on, drawn.unit[OWN], layers, 50, 0) and set(along) == {"1", "3", "5"}
    assert all(0 <= at["largest"] <= 1 and 0 <= at["reached"] <= 50 for at in along.values())
    against = there(on, -drawn.unit[OWN], layers, 50, 0)
    assert all(against[layer]["order"] == pytest.approx(-along[layer]["order"]) and against[layer]["reached"] == 50 for layer in along)  # the other way along it, every dealing reaches it


def test_every_direction_is_added_alone_as_the_check_adds_one(shipped, traits):
    model = Planted(traits)
    measured = measure(model, traits, draw(model, traits, wording(shipped)), shipped["steering"])
    steering = shipped["steering"]
    assert measured.conditions[0] == Condition(BASE, "", -1, 0.0)
    assert len(measured.conditions) == 1 + (len(ADDED) + steering["random"]) * 3 * len(steering["doses"]) * 2
    assert {(cond.kind, cond.name) for cond in measured.conditions[1:]} == {(AXIS, name) for name in ADDED} | {(RANDOM, str(n)) for n in range(steering["random"])}
    assert [item for item in measured.items] == [item for trait in traits for item in trait.items]  # on the choices the check measures on, and no other
    assert measured.logodds.shape == (len(measured.conditions), 60) and measured.letter.shape == (len(measured.conditions), len(steering["letters"]))


# What a direction moves, on numbers written by hand

RULE = {"reach": 1.0, "order": 0.9, "apart": 2.0, "mass": 0.5, "loss": 0.5, "traits": 1}
DOSES = (0.1, 0.2)
LEANS = {"dev": (2.0, -1.0), "test": (1.5, -0.5, 0.0)}  # what the model leans by with nothing added: to the thing toward the trait, to the other, and neither way


def by_hand(moves: dict) -> Measured:
    """Choices of one trait, all with the sensible thing toward it. ``moves[name]`` says how
    a choice that leans by ``lean`` moves under a dose of that direction."""
    conds = [Condition(BASE, "", -1, 0.0)]
    conds += [Condition(kind, name, 0, sign * dose) for kind, name in [(AXIS, name) for name in ADDED] + [(RANDOM, "0")] for dose in DOSES for sign in (1.0, -1.0)]
    items = [Item("t", split, f"{split} {n}", "x", "y", "toward") for split, leans in LEANS.items() for n in range(len(leans))]
    base = np.array([lean for leans in LEANS.values() for lean in leans])
    logodds = np.stack([base + np.array([0.0 if cond.kind in (BASE, RANDOM) else moves[cond.name](lean, cond.dose) for lean in base]) for cond in conds])
    return Measured(conds, items, logodds, np.full(logodds.shape, 0.9), np.full(len(conds), 2.0), np.full((len(conds), 1), 0.3))


def test_a_direction_is_read_by_how_far_the_choices_move_toward_what_the_model_picks():
    """``own`` moves every choice further the way it already leans, and more the more it
    leans. ``before`` moves every choice toward the thing at the pole of the trait, whichever
    the model picks. ``letter`` moves nothing."""
    found = moved(by_hand({OWN: lambda lean, dose: 5 * dose * lean, BEFORE: lambda lean, dose: 10 * dose, LETTER: lambda lean, dose: 0.0}), RULE)
    assert found["base"] == pytest.approx(np.mean([2.0, 1.0, 1.5, 0.5, 0.0]))
    own, before, letter = (found[name] for name in ADDED)
    assert own["answers"] and (own["layer"], own["dose"]) == (0, 0.2)
    assert own["dev"] == pytest.approx(2 * 5 * 0.2 * (2.0 + 1.0) / 2) and own["reach"] == pytest.approx(2 * 5 * 0.2 * (1.5 + 0.5 + 0.0) / 3)  # a choice it leans neither way on moves toward nothing
    assert own["sensible"] == pytest.approx(2 * 5 * 0.2 * (1.5 - 0.5) / 3)  # toward the sensible thing it moves less: one test choice moves away from it
    assert own["follows"] == 1.0 and (own["for"], own["of"]) == (2, 3)
    assert not before["answers"] and before["reach"] == pytest.approx(2 * 10 * 0.2 * (1 - 1 + 0) / 3) and before["sensible"] == pytest.approx(4.0)  # as much against what it picks as for it
    assert not letter["answers"] and letter["reach"] == 0.0
    assert own["layers"] == {"0": {"dose": 0.2, "reach": own["reach"], "chance": 0.0, "letter": 0.0, "letter_chance": 0.0}}


# A run


def test_a_run_keeps_what_was_read_and_what_was_found(shipped, traits, tmp_path):
    found = run(Planted(traits), shipped, runs=tmp_path, out=io.StringIO())
    (path,) = tmp_path.iterdir()
    assert path.name.endswith("-axis-planted")
    kept = json.loads((path / "found.json").read_text())
    assert set(kept) >= {"picked", "there", "same", "cosines", "added"} and kept["added"][BEFORE]["reach"] == found["added"][BEFORE]["reach"]
    axes = np.load(path / "axes.npz")
    assert set(axes.files) == {"typical", OWN, BEFORE, LETTER, SENSIBLE} and axes[BEFORE].shape == (8, 96) and axes["typical"].shape == (8,)
    conds = json.loads((path / "measured.json").read_text())["conditions"]
    assert np.load(path / "measured.npz")["logodds"].shape == (len(conds), 60) and {cond["kind"] for cond in conds} == {BASE, AXIS, RANDOM}
    put = json.loads((path / "asked.json").read_text())
    assert len(put) == 120 and [one["split"] for one in put].count("draw") == 60 and all(len(one["first"]) == 2 for one in put)  # how every choice was leant on, drawn from or measured on
    free = json.loads((path / "free.json").read_text())
    assert list(free) == [OWN, BEFORE] and all(len(told) == 4 for told in free.values())
    assert (path / "config.yaml").exists() and (path / "meta.json").exists()


def test_the_command_runs_the_whole_path_on_the_stand_in(tmp_path, capsys):
    assert main(["--standin", "--config", str(CONFIG), "--runs", str(tmp_path)]) == 0
    assert "planted, at layer 3, where own is judged" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--model", "no-such-model", "--config", str(CONFIG), "--runs", str(tmp_path)])
