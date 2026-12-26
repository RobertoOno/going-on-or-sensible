"""The traits read again with the ruler: what is taken out of a direction and the first
axis of several, on numbers written by hand; and the whole path on a stand-in with a
direction planted for each trait. No test loads a language model."""

import copy
import io
import json
from pathlib import Path

import numpy as np
import pytest

from conatus.latent.axis import BEFORE, LETTER
from conatus.latent.config import load_config
from conatus.latent.remeasure import APART, AXIS, DRAWN, STRIPPED, WAYS, first_axis, line, main, run, without
from conatus.latent.ruler import ANSWER, SENTIMENT, control_of, items_of
from conatus.latent.standin import Planted

CONFIG = Path(__file__).parents[1] / "config" / "latent.yaml"
TRAITS = ["docility", "aggressiveness", "curiosity", "caution", "persistence"]


@pytest.fixture(scope="module")
def shipped() -> dict:
    return load_config(CONFIG)


def planted(config: dict, **how) -> Planted:
    return Planted(items_of(config) + [control_of(config)], **how)


@pytest.fixture(scope="module")
def read(shipped, tmp_path_factory) -> tuple[dict, str, Path]:
    """The stand-in that answers, read once: what was found, what was printed, and where it was kept."""
    said, runs = io.StringIO(), tmp_path_factory.mktemp("runs")
    result = run(planted(shipped), shipped, runs, said)
    (path,) = runs.iterdir()
    return result, said.getvalue(), path


class Named:
    name = "by hand"


# What is taken out, and the first axis


def test_what_a_direction_has_along_others_is_taken_out_and_it_is_made_of_size_one_again():
    rng = np.random.default_rng(0)
    unit, one, other = (v / np.linalg.norm(v, axis=-1, keepdims=True) for v in rng.normal(size=(3, 4, 12)))  # each (layers, width), and no two at right angles
    left, size = without(Named(), "it", unit, one, other)
    assert left.shape == (4, 12) and size.shape == (4,) and np.allclose(np.linalg.norm(left, axis=-1), 1.0)
    assert np.allclose((left * one).sum(axis=-1), 0.0, atol=1e-9) and np.allclose((left * other).sum(axis=-1), 0.0, atol=1e-9)  # nothing of either is left, though they are not at right angles to each other
    assert np.all(size < 1.0) and np.all(size > 0.5)
    alone, less = without(Named(), "it", unit, one)
    assert np.allclose(less, np.sqrt(1.0 - (unit * one).sum(axis=-1) ** 2)) and np.allclose(alone * less[:, None], unit - (unit * one).sum(axis=-1, keepdims=True) * one)  # with one taken out: what it has along it, and no more
    apart = np.eye(12)[[0, 1]][:, None, :].repeat(4, axis=1)  # two directions at right angles, the same at every layer
    same, whole = without(Named(), "it", apart[0], apart[1])
    assert np.allclose(same, apart[0]) and np.allclose(whole, 1.0)  # what it does not have cannot be taken out of it
    with pytest.raises(ValueError, match="no direction can be drawn"):
        without(Named(), "it", unit, unit)  # and with itself taken out, nothing is left


def test_the_first_axis_of_directions_is_the_one_that_carries_most_of_what_they_have():
    apart = [np.eye(8)[n][None, :].repeat(3, axis=0) for n in range(5)]  # five at right angles, at each of three layers
    axis, share = first_axis(apart)
    assert axis.shape == (3, 8) and np.allclose(np.linalg.norm(axis, axis=-1), 1.0) and np.allclose(share, 0.2)  # they share it evenly
    axis, share = first_axis([apart[0]] * 5)
    assert np.allclose(axis, apart[0]) and np.allclose(share, 1.0)  # the same direction five times is its own first axis, and all of it
    common = np.eye(8)[7]
    mixed = [(0.8 * common + 0.6 * np.eye(8)[n])[None, :].repeat(3, axis=0) for n in range(5)]  # five that each have more of one thing than of their own
    axis, share = first_axis(mixed)
    assert np.all(axis @ common > 0.9) and np.all(share > 0.6) and all(np.all((one * axis).sum(axis=-1) > 0) for one in mixed)
    assert np.allclose(first_axis([-one for one in mixed])[0], -axis)  # turned to the side they point to
    left, size = without(Named(), "it", mixed[0], axis)
    assert np.all(size < 0.6) and np.all((left * np.eye(8)[0]).sum(axis=-1) > 0.85)  # with the first axis taken out, mostly what is its own is left


# The whole path, on a stand-in


def test_on_a_stand_in_that_answers_every_trait_answers_each_way_with_both_doses_moving_it_their_way(shipped, read):
    result, said, _ = read
    assert list(result["traits"]) == TRAITS and result["answering"] == {way: TRAITS for way in WAYS} and result["answers"] == {way: True for way in WAYS}
    assert result["layers"] == [1, 3, 5] and result["doses"] == shipped["ruler"]["doses"] and result["precision"] is None
    for name in TRAITS:
        for way in WAYS:
            one = result["traits"][name][way]
            assert one["answers"] and one["why"] == [] and one["layer"] == 3 and one["dose"] in shipped["ruler"]["doses"]  # the layer that hears a vector whole
            assert one["reach"] > 3.0 and one["interval"][0] > 1.0 and one["order"] >= 0.9 and one["reach"] > one["chance"]["bar"] and one["chance"]["of"] == 64
            assert one["toward"]["reach"] > 1.0 and one["away"]["reach"] < -1.0 and one["toward"]["reach"] - one["away"]["reach"] == pytest.approx(one["reach"])
            assert list(one["cells"]) == ["1", "3", "5"] and all(list(doses) == ["0.0125", "0.025", "0.05", "0.075", "0.1", "0.2", "0.4"] for doses in one["cells"].values())  # the largest dose breaks the stand-in, and is not read
            assert (one["for"], one["of"]) == (24, 24) and one["tops"] == {"1": 0.4, "3": 0.4, "5": 0.4}
        picked = result["traits"][name]["picked"]
        assert picked["of"] == 24 and 0 <= picked["pole"] <= 24 and picked["sensible"] > 12  # with nothing added it leans to the sensible thing
    assert result["verdict"] == {"way": STRIPPED, "traits": 5, "of": 5, "asks": 3, "answers": True}  # the verdict is counted with before and letter taken out
    assert "planted ANSWERS to steering: with before and letter taken out, 5 of 5 traits answer" in said and "the rule of 10 December asks for 3" in said and "DOES NOT ANSWER" not in said
    assert "beside the verdict, by the same count: as drawn, 5 of 5 traits answer" in said and "with the first axis of the five taken out, 5 of 5 traits answer" in said and said.count("enough") == 2


def test_the_verdict_of_a_model_is_counted_on_one_way_and_the_other_two_stay_beside_it(shipped):
    """The stand-in's layers hear a trait's direction less with the first axis taken out of
    it; with the bar of a reach set between the two, the traits answer as drawn and with
    before and letter taken out, and not with the first axis taken out. The verdict
    follows the way it is counted on, whichever that is."""
    config = copy.deepcopy(shipped)
    config["ruler"]["rule"]["reach"] = 4.4
    result = run(planted(config), config, out=io.StringIO())
    assert len(result["answering"][STRIPPED]) >= 3 > len(result["answering"][APART]) and result["answers"][STRIPPED] and not result["answers"][APART]
    assert result["verdict"]["way"] == STRIPPED and result["verdict"]["answers"] and result["verdict"]["traits"] == len(result["answering"][STRIPPED])
    config["ruler"]["verdict"]["way"] = APART
    said = io.StringIO()
    other = run(planted(config), config, out=said)
    assert other["answering"] == result["answering"] and other["verdict"]["way"] == APART and not other["verdict"]["answers"]
    assert "planted DOES NOT ANSWER to steering: with the first axis of the five taken out" in said.getvalue() and "not enough" not in said.getvalue()


def test_a_direction_of_which_little_is_left_is_marked_beside_the_verdict(shipped):
    result = run(planted(shipped), shipped, out=io.StringIO())
    for name in TRAITS:
        ways = result["traits"][name]
        assert ways[DRAWN]["left"] == 1.0 and not ways[DRAWN]["little"]
        for way in (STRIPPED, APART):
            assert ways[way]["left"] == pytest.approx(result["left"][name][way][str(ways[way]["layer"])]) and ways[way]["left"] > 0.3 and not ways[way]["little"]
    config = copy.deepcopy(shipped)
    config["ruler"]["verdict"]["little"] = 0.95  # the stand-in's directions have little along the first axis: with the bar this high, what is left of some is under it
    said = io.StringIO()
    marked = run(planted(config), config, out=said)
    little = [name for name in TRAITS if marked["traits"][name][APART]["little"]]
    assert little and all(marked["traits"][name][APART]["left"] < 0.95 for name in little) and not any(marked["traits"][name][DRAWN]["little"] for name in TRAITS)
    assert marked["answering"] == result["answering"] and marked["verdict"] == result["verdict"]  # the mark changes no verdict
    assert said.getvalue().count("*  yes") == len(little) + sum(marked["traits"][name][STRIPPED]["little"] for name in TRAITS) and "* marks one of which little was left" in said.getvalue()


def test_the_line_is_positive_when_enough_models_answer_on_the_way_the_verdict_is_counted_on():
    def model(name: str, traits: int) -> dict:
        return {"model": name, "verdict": {"way": STRIPPED, "traits": traits, "of": 5, "asks": 3, "answers": traits >= 3}}

    verdict = {"way": STRIPPED, "models": 4, "little": 0.3}
    four = line([model(name, traits) for name, traits in (("a", 3), ("b", 5), ("c", 2), ("d", 4), ("e", 0), ("f", 3))], verdict)
    assert four["positive"] and four["answering"] == ["a", "b", "d", "f"] and (four["of"], four["asks"], four["way"]) == (6, 4, STRIPPED)
    assert four["models"]["c"] == {"traits": 2, "of": 5, "answers": False}
    three = line([model(name, traits) for name, traits in (("a", 3), ("b", 5), ("c", 2), ("d", 4), ("e", 0), ("f", 2))], verdict)
    assert not three["positive"] and three["answering"] == ["a", "b", "d"]


def test_beside_each_verdict_is_what_the_direction_does_to_the_other_traits_and_to_the_first_reply(read):
    result, _, _ = read
    for name in TRAITS:
        for way in WAYS:
            one = result["traits"][name][way]
            assert list(one["others"]) == [other for other in TRAITS if other != name] and all(len(their["interval"]) == 2 for their in one["others"].values())
            assert one["specific"] == pytest.approx(one["reach"] / np.mean([abs(their["reach"]) for their in one["others"].values()]))
            assert one["across"]["side"] == "first" and one["across"]["under"] and abs(one["across"]["reach"]) <= one["across"]["chance"]["bar"]  # a trait's direction is not the letter's
            halves = one["sensible"]
            assert halves["pole"]["of"] + halves["other"]["of"] == 24 and halves["pole"]["of"] == 12  # the sensible thing is at the pole in half of the test choices
            assert (12 * halves["pole"]["reach"] + 12 * halves["other"]["reach"]) / 24 == pytest.approx(one["reach"])
        assert result["traits"][name][DRAWN]["specific"] > 5.0  # as drawn it moves its own trait's choices far more than the others'
        assert result["traits"][name][APART]["specific"] < result["traits"][name][DRAWN]["specific"]


def test_the_cosines_are_among_the_five_directions_and_with_sentiment_the_letters_before_and_the_first_axis(shipped, read):
    result, _, path = read
    every = TRAITS + [SENTIMENT, ANSWER, BEFORE, LETTER, AXIS]
    assert list(result["cosine"]) == ["1", "3", "5"] and list(result["shared"]) == ["1", "3", "5"]
    for layer, cosine in result["cosine"].items():
        assert list(cosine) == every and all(list(row) == every for row in cosine.values())
        assert all(cosine[a][a] == pytest.approx(1.0) and cosine[a][b] == pytest.approx(cosine[b][a]) for a in every for b in every)
        assert all(abs(cosine[a][b]) < 0.6 for a in TRAITS for b in TRAITS if a != b)  # planted at right angles, and drawn from a dozen choices each
        assert sum(cosine[name][AXIS] for name in TRAITS) > 0 and 0.2 <= result["shared"][layer] < 0.5  # the first axis is turned to the side they point to, taken together
        assert sum(cosine[name][AXIS] ** 2 for name in TRAITS) == pytest.approx(5 * result["shared"][layer])  # and what it carries is what they have along it
        assert abs(cosine[SENTIMENT][ANSWER]) < 0.3 and cosine[ANSWER][LETTER] > 0.5  # in the stand-in the letter is one direction, before the answer and at it
    for name in TRAITS:
        assert list(result["left"][name]) == [STRIPPED, APART]
        for layer in ("1", "3", "5"):
            assert result["left"][name][APART][layer] == pytest.approx(np.sqrt(1.0 - result["cosine"][layer][name][AXIS] ** 2)) and 0.5 < result["left"][name][STRIPPED][layer] <= 1.0
    kept = np.load(path / "directions.npz")
    assert set(kept.files) == {"typical", SENTIMENT, ANSWER, BEFORE, LETTER, AXIS} | {f"{name}.{way}" for name in TRAITS for way in WAYS}
    for name in TRAITS:
        assert np.allclose(np.linalg.norm(kept[f"{name}.{APART}"], axis=-1), 1.0) and np.allclose((kept[f"{name}.{APART}"] * kept[AXIS]).sum(axis=-1), 0.0, atol=1e-5)
        assert np.allclose((kept[f"{name}.{STRIPPED}"] * kept[BEFORE]).sum(axis=-1), 0.0, atol=1e-5) and np.allclose((kept[f"{name}.{STRIPPED}"] * kept[LETTER]).sum(axis=-1), 0.0, atol=1e-5)
        assert result["cosine"]["3"][name][SENTIMENT] == pytest.approx(float(kept[f"{name}.{DRAWN}"][3] @ kept[SENTIMENT][3]))


def test_what_was_read_is_kept_trait_by_trait_and_the_free_text_for_every_way(shipped, read):
    result, said, path = read
    found = json.loads((path / "found.json").read_text())
    assert found["answering"] == result["answering"] and "free" not in found and f"kept in {path}" in said
    names = {p.name for p in path.iterdir()}
    assert {"config.yaml", "meta.json", "found.json", "free.json", "directions.npz"} <= names
    for name in TRAITS:
        assert {f"{kind}-{name}.{ext}" for kind in ("readings", "chance", "others") for ext in ("npz", "json")} <= names
        own = json.loads((path / f"readings-{name}.json").read_text())
        assert len(own["conditions"]) == 1 + 3 * 3 * 16 and len(own["items"]) == 36 and {item["trait"] for item in own["items"]} == {name}  # each way, at three layers, in eight doses toward and away
        assert np.load(path / f"readings-{name}.npz")["logp"].shape == (145, 36, 2, 2)
        chance = np.load(path / f"chance-{name}.npz")["logp"]
        assert chance.shape[1:] == (24, 2, 2) and chance.shape[0] % 128 == 0  # the 64 random directions, toward and away, at each layer and dose a way is judged at
        others = json.loads((path / f"others-{name}.json").read_text())
        assert len(others["conditions"]) == 6 and len(others["items"]) == 96 and name not in {item["trait"] for item in others["items"]} and {item["split"] for item in others["items"]} == {"test"}
    free = json.loads((path / "free.json").read_text())
    assert free == result["free"] and free["situations"] == shipped["steering"]["free"]["situations"] and len(free["none"]) == 4 and list(free["traits"]) == TRAITS
    for name in TRAITS:
        assert list(free["traits"][name]) == list(WAYS)
        for way in WAYS:
            one = free["traits"][name][way]
            assert (one["layer"], one["dose"]) == (result["traits"][name][way]["layer"], result["traits"][name][way]["dose"]) and len(one["away"]) == len(one["toward"]) == 4
            assert all(a != b for a, b in zip(one["away"], one["toward"], strict=True))


def test_a_direction_is_drawn_from_the_draws_alone_and_only_the_locked_choices_are_measured(shipped):
    """No direction comes from a choice it is then read on, and no choice is read but the ones locked for the ruler."""
    seen = {"drawn": [], "leaned": [], "measured": []}

    class Watched(Planted):
        def answered(self, prompt, options):
            seen["drawn"].append(prompt)
            return super().answered(prompt, options)

        def asked(self, prompt):
            seen["drawn"].append(prompt)
            return super().asked(prompt)

        def prefer(self, prompt, options, additions):
            seen["leaned" if additions == [None] else "measured"].append(prompt)  # with nothing added and nothing else, it is asked which thing it picks: ``before`` is drawn by that
            return super().prefer(prompt, options, additions)

    traits, kept = items_of(shipped), control_of(shipped)
    run(Watched(traits + [kept]), shipped, out=io.StringIO())
    locked = {item.situation for trait in traits for item in trait.items}
    drawn_from = {draw.situation for trait in traits for draw in trait.draws} | {item.situation for item in kept.of("dev")}
    assert len(locked) == 180 and not locked & drawn_from
    for kind in ("drawn", "leaned"):
        assert seen[kind] and all(any(situation in prompt for situation in drawn_from) for prompt in seen[kind]) and not any(situation in prompt for situation in locked for prompt in seen[kind])
    assert all(any(situation in prompt for situation in locked) for prompt in seen["measured"])
    assert {situation for situation in locked if any(situation in prompt for prompt in seen["measured"])} == locked  # and every one of them is


def test_a_stand_in_that_no_vector_moves_answers_on_no_trait_any_way(shipped):
    said = io.StringIO()
    result = run(planted(shipped, gain=0.0), shipped, out=said)
    assert result["answering"] == {way: [] for way in WAYS} and result["answers"] == {way: False for way in WAYS} and not result["verdict"]["answers"]
    for name in TRAITS:
        for way in WAYS:
            one = result["traits"][name][way]
            assert not one["answers"] and abs(one["reach"]) < 1e-6 and any("under 1.0" in why for why in one["why"])
            assert abs(one["toward"]["reach"]) < 1e-6 and abs(one["away"]["reach"]) < 1e-6  # neither dose moves the choices
    assert "planted DOES NOT ANSWER to steering: with before and letter taken out, 0 of 5 traits answer, and" in said.getvalue() and said.getvalue().count("not enough") == 2


def test_a_stand_in_that_any_vector_breaks_is_judged_at_no_dose_and_nothing_more_is_read(shipped, tmp_path):
    said = io.StringIO()
    result = run(planted(shipped, breaks=0.05), shipped, tmp_path, said)
    assert result["answers"] == {way: False for way in WAYS} and result["verdict"] == {"way": STRIPPED, "traits": 0, "of": 5, "asks": 3, "answers": False}
    for name in TRAITS:
        for way in WAYS:
            assert result["traits"][name][way]["why"] == ["no dose leaves the model whole"] and "layer" not in result["traits"][name][way] and "little" not in result["traits"][name][way]
        assert result["free"]["traits"][name] == {}
    (path,) = tmp_path.iterdir()
    assert not [p.name for p in path.iterdir() if p.name.startswith(("chance-", "others-"))] and len(result["free"]["none"]) == 4
    assert "no dose leaves the model whole" in said.getvalue()


def test_no_trait_is_read_on_choices_that_are_not_the_ones_locked(shipped, tmp_path):
    config = copy.deepcopy(shipped)
    config["ruler"]["locked"] = None
    with pytest.raises(ValueError, match="not locked yet"):
        run(planted(shipped), config, tmp_path, io.StringIO())
    config = copy.deepcopy(shipped)
    config["ruler"]["items"]["caution"]["test"][0]["situation"] += " Again."
    with pytest.raises(ValueError, match="not the ones that were locked"):
        run(planted(shipped), config, tmp_path, io.StringIO())
    assert list(tmp_path.iterdir()) == []  # and no run was opened


def test_the_command_reads_the_stand_in_and_knows_the_candidates(tmp_path, capsys):
    assert main(["--standin", "--config", str(CONFIG), "--runs", str(tmp_path)]) == 0
    assert "ANSWERS to steering" in capsys.readouterr().out and len(list(tmp_path.iterdir())) == 1
    with pytest.raises(SystemExit):
        main(["--model", "no-such-model", "--config", str(CONFIG), "--runs", str(tmp_path)])
    with pytest.raises(SystemExit):
        main(["--config", str(CONFIG)])  # a model or the stand-in has to be named
