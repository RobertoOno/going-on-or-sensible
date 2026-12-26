"""The axis added alone, step 1 of the axis from one model to another: the side, the turning
of the axis, the direction of certainty and the parting of the choices, on numbers written
by hand; what the runs of stage 2 kept of the six models; and the whole path on a stand-in
whose kept run is written by hand. No test loads a language model."""

import copy
import io
import json
from pathlib import Path

import numpy as np
import pytest

from conatus.config import ConfigError
from conatus.latent.axis import BEFORE, LETTER, Asked, halved, together
from conatus.latent.carried import (
    ADDED,
    ALONE,
    BACK,
    BOUND,
    CERTAINTY,
    CLEAR,
    DOSES,
    MARK,
    ON,
    PASSES,
    PICKS,
    REACH,
    SAME,
    SILENT,
    SURE,
    TURNED,
    alone,
    at,
    certain,
    gathered,
    going_on,
    leaned,
    main,
    marks,
    table,
    turned,
    unmoved,
    valid,
    verdict,
)
from conatus.latent.check import conditions, layers_of
from conatus.latent.config import PARTED, load_config, validate
from conatus.latent.remeasure import AXIS
from conatus.latent.ruler import POLE, SENTIMENT, Readings, Ruled, control_of, items_of
from conatus.latent.standin import Planted
from conatus.latent.traits import Item

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "config" / "latent.yaml"
TRAITS = ["docility", "aggressiveness", "curiosity", "caution", "persistence"]
GOES = {"docility": 1.0, "aggressiveness": 1.0, "curiosity": 1.0, "caution": -1.0, "persistence": 1.0}  # to go on: toward the pole of four traits, and away from caution's
SIZE = 10.0  # the typical size of what a layer of the stand-in hands on
EACH = 6.0 * 0.4 / np.sqrt(5)  # nats one dose of 0.4 of the direction of going on moves a choice of the stand-in, at the layer that hears it whole


@pytest.fixture(scope="module")
def shipped() -> dict:
    return load_config(CONFIG)


def planted(config: dict, **how) -> Planted:
    return Planted(items_of(config) + [control_of(config)], **how)


def onward(latent: Planted) -> np.ndarray:
    """To go on, in the stand-in: toward the pole of four traits and away from caution's, of size one."""
    mixed = sum(sign * latent.planted[name] for name, sign in GOES.items())
    return mixed / np.linalg.norm(mixed)


def kept(where: Path, latent: Planted, config: dict, axis: np.ndarray, over=(), same=()) -> dict:
    """A run of the stand-in as the traits read again keep it, written by hand, with ``axis``
    as its first axis, turned over at the layers of ``over``, and with the direction of
    caution kept pointing the other way at the layers of ``same``; and the configuration
    naming it."""

    def every(one: np.ndarray) -> np.ndarray:
        return np.tile(one, (latent.depth, 1))  # the same at every layer

    before = np.random.default_rng(5).normal(size=latent.width)
    first = every(axis / np.linalg.norm(axis))
    first[list(over)] *= -1.0
    run = where / "0-traits-planted"
    run.mkdir(parents=True)
    np.savez_compressed(
        run / "directions.npz",
        typical=np.full(latent.depth, SIZE),
        axis=first,
        before=every(before / np.linalg.norm(before)),
        letter=every(latent.letter),
        sentiment=every(latent.planted[SENTIMENT]),
        **{f"{name}.stripped": every(latent.planted[name]) * (np.where(np.isin(np.arange(latent.depth), list(same)), -1.0, 1.0)[:, None] if name == "caution" else 1.0) for name in TRAITS},
    )
    config = copy.deepcopy(config)
    config["unnamed"]["kept"] = {"planted": {"traits": run.name, "control": "0-control-planted"}}
    return config


def read(shipped: dict, tmp_path_factory, mixed, over=(), same=()) -> tuple[dict, str, Path, Planted]:
    """The stand-in read once with a first axis written by hand: what was found, what was printed, where it was kept, and the stand-in."""
    latent, where, runs, said = planted(shipped), tmp_path_factory.mktemp("kept"), tmp_path_factory.mktemp("runs"), io.StringIO()
    result = alone(latent, kept(where, latent, shipped, mixed(latent), over, same), where, runs, said)
    (path,) = runs.iterdir()
    return result, said.getvalue(), path, latent


@pytest.fixture(scope="module")
def went(shipped, tmp_path_factory):
    """A first axis that is going on and no more, kept turned over at the shallowest layer."""
    return read(shipped, tmp_path_factory, onward, over=(1,))


@pytest.fixture(scope="module")
def marked_where_judged(shipped, tmp_path_factory):
    """The same first axis, kept turned over at the layer the ruler judges it at, and with caution kept pointing its way there."""
    return read(shipped, tmp_path_factory, onward, over=(3,), same=(3,))


@pytest.fixture(scope="module")
def sure_of(shipped, tmp_path_factory):
    """A first axis that is more the sensible thing to do, which the stand-in already picks, than going on."""
    return read(shipped, tmp_path_factory, lambda latent: 0.4 * np.sqrt(5) * onward(latent) + 0.6 * latent.sense)


@pytest.fixture(scope="module")
def quiet(shipped, tmp_path_factory):
    """A first axis with next to nothing of going on in it."""
    return read(shipped, tmp_path_factory, lambda latent: latent.sense + 0.1 * onward(latent))


def made(ruler: dict, lean: dict[float, list[float]]) -> Ruled:
    """A model read by hand under one thing added at one layer: for nothing added, 0.0, and
    for each dose toward and away, how far each test choice leans to its thing at the pole."""
    conds = conditions([(ALONE, AXIS)], [1], sorted(dose for dose in lean if dose > 0))
    items = [Item("a trait", "test", f"situation {n}", "one thing", "another", "toward") for n in range(len(lean[0.0]))]
    logp = np.zeros((len(conds), len(items), 2, 2))
    for n, cond in enumerate(conds):
        ahead = np.asarray(lean[cond.dose], dtype=float)
        logp[n, :, 0] = np.stack([-np.logaddexp(0.0, -ahead), -np.logaddexp(0.0, ahead)], axis=-1)  # the thing at the pole put first
        logp[n, :, 1] = np.stack([-np.logaddexp(0.0, ahead), -np.logaddexp(0.0, -ahead)], axis=-1)  # and put second
    return Ruled(Readings(conds, items, logp, np.full(len(conds), 2.0)), ruler)


def pushed(base: list[float], toward: list[float], away: list[float]) -> dict[float, list[float]]:
    """Choices that lean ``base`` with nothing added, each moved by ``toward`` under a dose of 0.2 and by ``away`` under its opposite, and by half as much under 0.1."""
    base, toward, away = (np.asarray(one, dtype=float) for one in (base, toward, away))
    return {0.0: base, 0.1: base + toward / 2, -0.1: base + away / 2, 0.2: base + toward, -0.2: base + away}


# The side, and the turning of the axis


def test_to_go_on_is_the_pole_of_four_traits_and_the_other_thing_in_a_choice_of_caution(shipped):
    traits, side = items_of(shipped), shipped["carried"]["side"]
    assert side == {"docility": "toward", "aggressiveness": "toward", "curiosity": "toward", "caution": "away", "persistence": "toward"}
    items = going_on(traits, side)
    locked = [item for trait in traits for item in trait.items]
    assert len(items) == 180 and [item.split for item in items].count("dev") == 60 and [item.split for item in items].count("test") == 120
    for item, was in zip(items, locked, strict=True):
        assert (item.trait, item.split, item.situation) == (was.trait, was.split, was.situation)
        if was.trait == "caution":  # its two things change over, and the sensible thing to do stays the thing it was
            assert (item.toward, item.away) == (was.away, was.toward) and item.sensible != was.sensible
        else:
            assert item == was
    assert {frozenset((item.toward, item.away)) for item in items} == {frozenset((item.toward, item.away)) for item in locked}  # the model is asked the same questions: each is put in both orders


def test_the_axis_is_turned_at_every_layer_to_the_side_the_anchor_points_to():
    rng = np.random.default_rng(1)
    axis, anchor = (v / np.linalg.norm(v, axis=-1, keepdims=True) for v in rng.normal(size=(2, 6, 16)))
    got, side = turned(axis, anchor)
    assert np.all((got * anchor).sum(axis=-1) > 0) and set(side) == {1.0, -1.0}  # some layers as they were, some turned over
    assert np.allclose(got, axis * side[:, None]) and np.allclose(np.abs(got), np.abs(axis))  # turned over or not, and nothing else done to it
    again, left = turned(got, anchor)
    assert np.allclose(again, got) and np.all(left == 1.0)
    square = np.eye(16)[[0, 1]]
    with pytest.raises(ValueError, match="at right angles to the axis"):
        turned(square[[0]], square[[1]])


def test_a_layer_is_marked_where_the_axis_was_turned_over_and_where_a_trait_of_turning_back_points_its_way():
    width = 8
    go, back, other = np.eye(width)[0], np.eye(width)[1], np.eye(width)[2]
    kept_axis = np.stack([go - back, -(go - back), go + back, -(go + back), go - back]) / np.sqrt(2)  # as it was kept, layer by layer
    against = {"persistence": np.tile(go, (5, 1)), "caution": np.tile(back, (5, 1)), "curiosity": np.tile(back, (5, 1)), "docility": np.tile(other, (5, 1))}
    against["curiosity"][4] = -back
    axis, side = turned(kept_axis, against["persistence"])
    on = {"persistence": "toward", "caution": "away", "curiosity": "toward", "docility": "toward"}
    assert marks(axis, side, against, on) == [[], [TURNED], [SAME], [TURNED, SAME], []]  # a trait whose pole is to go on marks nothing, whichever way it points
    assert marks(axis, side, against, on | {"curiosity": "away"}) == [[], [TURNED], [SAME], [TURNED, SAME], [SAME]]  # any one trait of turning back is enough
    assert marks(axis, side, against, on | {"caution": "toward"}) == [[], [TURNED], [], [TURNED], []]  # and with none, only the turning is marked
    assert set(MARK) == {TURNED, SAME} and len(set(MARK.values())) == 2


def test_what_stage_2_kept_of_the_six_models_is_marked_at_the_six_layers_the_notebook_wrote_down(shipped):
    """The two layers at which the axis is turned over, and the four at which persistence
    and caution point the same way: as the notebook counted them before any code, and no other."""
    marked = {}
    for model in shipped["model"]["candidates"]:
        got = gathered(shipped, model, ROOT / "runs")
        assert len(got["marked"]) == len(got["axis"])
        for layer in layers_of(shipped["steering"]["layers"], len(got["axis"])):
            assert (TURNED in got["marked"][layer]) == (got["side"][layer] < 0)
            assert (SAME in got["marked"][layer]) == (float(got["axis"][layer] @ got["against"]["caution"][layer]) > 0)
            if got["marked"][layer]:
                marked[(model, layer)] = got["marked"][layer]
    assert marked == {
        ("qwen3-0.6b", 6): [TURNED],
        ("llama-3.2-1b", 3): [TURNED],
        ("qwen3.5-0.8b", 5): [SAME],
        ("qwen3.5-0.8b", 17): [SAME],
        ("qwen3-0.6b-base", 6): [SAME],
        ("qwen3-8b-base", 8): [SAME],
    }


def test_what_stage_2_kept_of_the_six_models_is_turned_over_at_two_layers_and_goes_on_at_the_middle_one(shipped):
    """On what the six runs of the traits left in the repository: the first axis is turned
    over at the two layers the notebook wrote down before any code, and at the middle
    layer of every model it is toward persistence and away from caution."""
    over, shapes = set(), {}
    for model in shipped["model"]["candidates"]:
        got = gathered(shipped, model, ROOT / "runs")
        axis, against = got["axis"], got["against"]
        depth, shapes[model] = len(axis), axis.shape
        layers = layers_of(shipped["steering"]["layers"], depth)
        assert np.allclose(np.linalg.norm(axis, axis=-1), 1.0, atol=1e-5) and got["typical"].shape == (depth,) and len(got["kept"]["directions"]) == 64
        assert list(against) == TRAITS + [BEFORE, LETTER, SENTIMENT] and all(one.shape == axis.shape for one in against.values())
        assert all(float(axis[layer] @ against["persistence"][layer]) > 0 for layer in layers)  # toward persistence, at every layer something is added at
        over |= {(model, layer) for layer in layers if got["side"][layer] < 0}
        middle = layers[1]
        assert float(axis[middle] @ against["persistence"][middle]) > 0.8 and float(axis[middle] @ against["caution"][middle]) < -0.3
        assert max(abs(float(axis[layer] @ against[BEFORE][layer])) for layer in layers) < 0.2  # and next to nothing of the old direction of certainty
    assert over == {("qwen3-0.6b", 6), ("llama-3.2-1b", 3)}
    assert shapes == {"qwen3-0.6b": (28, 1024), "qwen3.5-0.8b": (24, 1024), "llama-3.2-1b": (16, 2048), "qwen3.5-2b": (24, 2048), "qwen3-0.6b-base": (28, 1024), "qwen3-8b-base": (36, 4096)}


def test_nothing_is_drawn_again_where_the_run_of_the_traits_kept_no_directions(shipped, tmp_path):
    config = copy.deepcopy(shipped)
    config["unnamed"]["kept"] = {"planted": {"traits": "0-traits-planted", "control": "0-control-planted"}}
    with pytest.raises(FileNotFoundError, match="the axis is not drawn again here"):
        gathered(config, "planted", tmp_path)


# The direction of certainty


def test_certainty_is_drawn_by_the_halves_of_how_far_the_model_leans_within_each_trait():
    """Two traits, one the model leans far in and one it hardly leans in. Halved all
    together, the two halves are the two traits, and what tells the traits apart is in
    the direction. Halved within each trait, it is not."""
    depth, width = 3, 8
    about = {"far": np.eye(width)[0], "hardly": np.eye(width)[1]}  # what each trait is about
    sure = np.eye(width)[2]  # and where the model is by how far it leans, whatever the choice is about
    leans = {"far": [3.0, -4.0, 5.0, -6.0], "hardly": [0.1, -0.2, 0.3, -0.4]}
    put = []
    for trait, each in leans.items():
        for n, lean in enumerate(each):
            state = np.tile(10.0 * about[trait] + abs(lean) * sure, (2, depth, 1))
            put.append(Asked(Item(trait, "draw", f"{trait} {n}", "a", "b", "toward"), state, np.array([lean, -lean])))
    assert [one.lean for one in put] == leans["far"] + leans["hardly"]
    got = certain(put)
    assert got.shape == (depth, width)
    assert np.allclose(got, ((5.5 - 3.5) + (0.35 - 0.15)) / 2 * sure)  # the upper half minus the lower, in each trait, and the two averaged: nothing of what a trait is about
    together_halved = halved([abs(one.lean) for one in put])
    old = together(put)[together_halved].mean(axis=0) - together(put)[~together_halved].mean(axis=0)
    assert np.allclose(old[0] @ about["far"], 10.0) and np.allclose(old[0] @ about["hardly"], -10.0)  # as `before` was drawn, the direction is mostly which trait a choice is of
    with pytest.raises(ValueError, match="cannot be halved"):
        certain(put[:5])  # one choice of a trait has no two halves


# The parting of the choices, and the three readings of the group being moved


def test_what_is_added_is_told_on_some_of_the_choices_as_the_ruler_tells_it(shipped):
    ruled = made(shipped["ruler"], pushed([1.0, 2.0, -1.0, -2.0], [1.0, 1.0, 0.5, 0.5], [-1.0, -1.0, -0.5, -0.5]))
    every = at(ruled, AXIS, 1, 0.2, [0, 1, 2, 3])
    assert (every["side"], every["layer"], every["dose"], every["of"], every["whole"]) == (POLE, 1, 0.2, 4, True)
    assert every["base"] == pytest.approx(0.0) and every["reach"] == pytest.approx(1.5) and every["toward"]["reach"] == pytest.approx(0.75) and every["away"]["reach"] == pytest.approx(-0.75)
    assert every["order"] == pytest.approx(1.0) and every["for"] == 4 and every["interval"][0] <= 1.5 <= every["interval"][1]
    few = at(ruled, AXIS, 1, 0.1, [2, 3])  # two of them, at the smaller dose
    assert (few["of"], few["base"]) == (2, pytest.approx(-1.5)) and few["reach"] == pytest.approx(0.5) and few["interval"] == pytest.approx([0.5, 0.5])


def test_the_test_choices_are_parted_by_what_the_model_picks_with_nothing_added(shipped):
    ruled = made(shipped["ruler"], pushed([1.0, 2.0, -1.0, -2.0, 0.0, -0.5], [1.0] * 6, [-1.0] * 6))
    parted = leaned(ruled, AXIS, 1, 0.2, list(range(6)))
    assert (parted[ON]["of"], parted[BACK]["of"], parted["neither"]) == (2, 3, 1)  # a choice it leans neither way on is in neither group
    assert parted[ON]["base"] == pytest.approx(1.5) and parted[BACK]["base"] == pytest.approx(-3.5 / 3)
    assert parted[ON]["reach"] == pytest.approx(2.0) and parted[BACK]["reach"] == pytest.approx(2.0)
    none = leaned(ruled, AXIS, 1, 0.2, [0, 1])  # of choices it leans to going on in, every one
    assert none[BACK] == {"of": 0} and none[ON]["of"] == 2


def test_the_axis_moves_both_groups_toward_going_on_and_certainty_moves_each_toward_what_the_model_picks(shipped):
    base = [1.0, 2.0, 1.5, -1.0, -2.0, -1.5]
    axis = leaned(made(shipped["ruler"], pushed(base, [1.0] * 6, [-1.0] * 6)), AXIS, 1, 0.2, list(range(6)))
    surer = leaned(made(shipped["ruler"], pushed(base, [1.0, 1.0, 1.0, -1.0, -1.0, -1.0], [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0])), AXIS, 1, 0.2, list(range(6)))
    assert axis[BACK]["reach"] == pytest.approx(2.0) and surer[BACK]["reach"] == pytest.approx(-2.0) and surer[ON]["reach"] == pytest.approx(2.0)
    for how in PARTED:
        assert unmoved(axis[BACK], how) == []
        assert unmoved(surer[BACK], how) and "not" in unmoved(surer[BACK], how)[0]
    assert len(unmoved(surer[BACK], DOSES)) == 2  # neither dose moves that group its own way


def test_the_three_readings_of_the_group_being_moved_part_where_both_doses_move_it_alike_and_where_few_choices_carry_it(shipped):
    """What any large dose does to a model moves the group that leaned to turning back
    toward going on under both doses. The reach leaves that out; each dose by itself does not."""
    base = [-1.0, -2.0, -1.5, -1.0]
    alike = leaned(made(shipped["ruler"], pushed(base, [1.0] * 4, [0.4] * 4)), AXIS, 1, 0.2, list(range(4)))[BACK]
    assert alike["reach"] == pytest.approx(0.6) and alike["away"]["reach"] == pytest.approx(0.4)
    assert unmoved(alike, REACH) == [] and unmoved(alike, BOUND) == [] and len(unmoved(alike, DOSES)) == 1 and "the dose away" in unmoved(alike, DOSES)[0]
    carried = leaned(made(shipped["ruler"], pushed(base, [3.0, -0.4, -0.4, -0.4], [0.0] * 4)), AXIS, 1, 0.2, list(range(4)))[BACK]  # one choice of four carries the reach
    assert carried["reach"] == pytest.approx(0.45) and carried["interval"][0] < 0
    assert unmoved(carried, REACH) == [] and len(unmoved(carried, BOUND)) == 1 and "interval" in unmoved(carried, BOUND)[0]
    assert all("none of the test choices" in unmoved({"of": 0}, how)[0] for how in PARTED)  # with no such group, nothing tells the axis from certainty
    with pytest.raises(ValueError, match="no reading"):
        unmoved(alike, "sign")


def test_an_axis_passes_or_is_recorded_as_certainty_or_does_not_answer():
    moved_on, not_moved = {"of": 3, "reach": 0.5, "interval": [0.1, 0.9], "toward": {"reach": 0.3}, "away": {"reach": -0.2}}, {"of": 3, "reach": -0.5, "interval": [-0.9, -0.1], "toward": {"reach": -0.3}, "away": {"reach": 0.2}}
    passes = verdict({"answers": True, "why": [], "parted": {BACK: moved_on}}, REACH)
    assert (passes["said"], passes["passes"], passes["rule"], passes["unmoved"]) == (PASSES, True, REACH, []) and passes["moved"] == {REACH: True, DOSES: True, BOUND: True}
    surer = verdict({"answers": True, "why": [], "parted": {BACK: not_moved}}, REACH)
    assert (surer["said"], surer["passes"]) == (CERTAINTY, False) and surer["unmoved"] and surer["moved"] == {REACH: False, DOSES: False, BOUND: False}
    assert verdict({"answers": False, "why": ["too little"], "parted": {BACK: moved_on}}, REACH)["said"] == SILENT  # under the bars of the ruler, whatever the groups do
    assert verdict({"answers": False, "why": ["too little"], "parted": {BACK: not_moved}}, REACH)["said"] == SILENT
    nowhere = verdict({"answers": False, "why": ["no dose leaves the model whole"]}, REACH)  # judged at no layer and dose
    assert (nowhere["said"], nowhere["passes"]) == (SILENT, False) and "moved" not in nowhere
    between = {"of": 3, "reach": 0.5, "interval": [-0.1, 0.9], "toward": {"reach": 0.7}, "away": {"reach": 0.2}}
    assert [verdict({"answers": True, "why": [], "parted": {BACK: between}}, how)["said"] for how in PARTED] == [PASSES, CERTAINTY, CERTAINTY]  # the reading named is the rule, and the others are told beside it


# The whole path, on a stand-in


def test_on_a_stand_in_whose_first_axis_is_going_on_the_axis_passes_and_both_groups_are_moved(shipped, went):
    result, said, _, _ = went
    axis = result[AXIS]
    assert result["layers"] == [1, 3, 5] and result["turned"] == {"1": -1.0, "3": 1.0, "5": 1.0}  # kept turned over at the shallowest layer, and turned back
    assert (axis["layer"], axis["dose"], axis["side"]) == (3, 0.4, POLE)  # the layer that hears a vector whole, and the largest dose that leaves the stand-in whole
    assert axis["reach"] == pytest.approx(2 * EACH) and axis["toward"]["reach"] == pytest.approx(EACH) and axis["away"]["reach"] == pytest.approx(-EACH)
    assert axis["answers"] and axis["chance"]["of"] == 64 and axis["chance"]["bar"] < 1.0 and (axis["for"], axis["of"]) == (120, 120)
    assert axis["cells"]["1"]["0.4"]["test"] == pytest.approx(0.6 * 2 * EACH)  # at the layer it was kept turned over at it moves the choices toward going on as well
    parted = axis["parted"]
    assert (parted[ON]["of"], parted[BACK]["of"], parted["neither"]) == (60, 60, 0)
    assert parted[ON]["reach"] == pytest.approx(2 * EACH) and parted[BACK]["reach"] == pytest.approx(2 * EACH) and parted[BACK]["base"] < 0 < parted[ON]["base"]
    assert parted[BACK]["chance"]["of"] == 64 and "chance" not in parted[ON]
    assert axis["moved"] == {REACH: True, DOSES: True, BOUND: True} and (axis["rule"], axis["said"], axis["passes"]) == (shipped["carried"]["parted"], PASSES, True)
    assert "planted: the axis PASSES.\n" in said and "layer 1 turned over" in said and "The rule is 'reach'." in said
    assert result["marked"] == {"1": [TURNED], "3": [], "5": []} and axis["marked"] == [] and result[CLEAR]["marked"] == []  # marked at a layer it is not judged at
    assert "layers marked, from what was kept: layer 1 turned over\n" in said and "which is marked" not in said


def test_a_mark_at_the_layer_the_axis_is_judged_at_is_told_and_changes_no_verdict(went, marked_where_judged):
    (plain, _, _, _), (result, said, _, _) = went, marked_where_judged
    axis = result[AXIS]
    assert result["marked"] == {"1": [], "3": [TURNED, SAME], "5": []} and result["turned"] == {"1": 1.0, "3": -1.0, "5": 1.0}
    assert (axis["layer"], axis["marked"], result[CLEAR]["marked"]) == (3, [TURNED, SAME], [TURNED, SAME])
    assert (axis["said"], axis["passes"], axis["moved"]) == (plain[AXIS]["said"], True, plain[AXIS]["moved"])  # what is said of the axis is what is said without the mark
    assert axis["reach"] == pytest.approx(plain[AXIS]["reach"]) and axis["parted"][BACK]["reach"] == pytest.approx(plain[AXIS]["parted"][BACK]["reach"])
    assert "planted: the axis PASSES. It is judged at layer 3, which is marked turned over and same side: the mark changes no verdict." in said
    assert "layers marked, from what was kept: layer 3 turned over and same side\n" in said
    row = next(line for line in said.splitlines() if line.startswith("the axis, going on"))
    assert row.split()[4] == "3" + MARK[TURNED] + MARK[SAME]  # in the table, after the layer
    assert f"After a layer, {MARK[TURNED]}:" in said and "A mark changes no verdict." in said


def test_beside_the_group_that_leaned_to_turning_back_are_chance_on_it_and_the_same_without_aggressiveness(shipped, went, sure_of):
    result, said, _, _ = went
    back, without = result[AXIS]["parted"][BACK], result["beside"]["without"]
    chance = back["chance"]
    assert (chance["of"], back["of"]) == (64, 60) and 0 < chance["median"] < chance["bar"] <= chance["largest"] < back["reach"] and chance["percentile"] == 100.0  # no random direction reaches as far on that group
    less = without["parted"][BACK]
    assert less["of"] == 48 and less["reach"] == pytest.approx(2 * EACH) and less["chance"]["of"] == 64 and less["chance"]["percentile"] == 100.0  # the group without the choices of aggressiveness, and chance on those same choices
    assert "chance" not in without["parted"][ON] and without["moved"] == {REACH: True, DOSES: True, BOUND: True}
    assert all(one["parted"][BACK]["chance"]["of"] == 64 and one["moved"][REACH] for one in result["beside"]["traits"].values())  # and of each trait by itself
    assert "on the 60 test choices in which it leaned to turning back, the axis reaches +" in said and "of the 64 random directions on those choices the middle one reaches" in said
    assert "on the 48 test choices in which it leaned to turning back, without aggressiveness, the axis reaches +" in said and "; moved by each reading: reach yes, doses yes, bound yes." in said
    surer, told, _, _ = sure_of  # where the axis is certainty, the group without aggressiveness is not moved either
    assert surer["beside"]["without"]["moved"] == {REACH: False, DOSES: False, BOUND: False} and surer["beside"]["without"]["parted"][BACK]["reach"] < 0
    assert "; moved by each reading: reach no, doses no, bound no." in told


def test_beside_the_verdict_are_the_total_without_a_trait_each_trait_by_itself_and_the_choices_picked(shipped, went):
    result, _, _, _ = went
    beside = result["beside"]
    assert beside["without"]["traits"] == ["aggressiveness"] and beside["without"]["of"] == 96 and beside["without"]["reach"] == pytest.approx(2 * EACH) and beside["without"]["answers"]
    assert beside["without"]["parted"][ON]["of"] + beside["without"]["parted"][BACK]["of"] == 96
    assert list(beside["traits"]) == TRAITS and all(one["of"] == 24 and one["reach"] == pytest.approx(2 * EACH) and (one["layer"], one["dose"]) == (3, 0.4) for one in beside["traits"].values())  # caution too: read toward going on
    picked = result["picked"]
    assert (picked["dev"]["of"], picked["test"]["of"]) == (60, 120) and picked["test"][ON] == 60 and picked["test"][BACK] == 60
    assert list(picked["test"]["traits"]) == TRAITS and all(one == {ON: 12, BACK: 12} for one in picked["test"]["traits"].values())  # the stand-in picks the sensible thing, which is at each pole in half of a trait's choices
    assert result["side"] == shipped["carried"]["side"] and result["kept"]["run"] == "0-traits-planted" and len(result["kept"]["directions"]) == 64


def test_the_direction_of_certainty_of_the_stand_in_moves_its_choices_toward_what_it_picks_and_not_toward_going_on(went):
    result, _, path, latent = went
    saved = np.load(path / "directions.npz")
    assert float(saved[SURE][3] @ latent.sense) > 0.8  # before it answers the stand-in lies along its direction of the sensible thing by how far it leans
    assert result[SURE][PICKS]["reach"] > 2.0 and abs(result[SURE][POLE]["reach"]) < 1.0 and "chance" not in result[SURE][PICKS]  # by itself it is judged with no chance read
    there = result["beside"][SURE]
    assert (there[PICKS]["layer"], there[PICKS]["dose"]) == (3, 0.4) and there[PICKS]["reach"] > 2.0 and there[PICKS]["answers"]  # where the axis is judged, against the chance read there
    assert abs(there[POLE]["reach"]) < 1.0 and not there[POLE]["answers"]
    assert result[CLEAR]["answers"] and result[CLEAR]["reach"] == pytest.approx(2 * EACH, abs=0.1)  # going on has next to nothing of it to lose
    assert all(left > 0.95 for left in result["left"].values())
    cosine = result["cosine"]["3"]
    assert list(cosine[AXIS]) == TRAITS + [BEFORE, LETTER, SENTIMENT, SURE] and list(cosine[SURE]) == [BEFORE, LETTER]
    assert cosine[AXIS]["persistence"] == pytest.approx(1 / np.sqrt(5)) and cosine[AXIS]["caution"] == pytest.approx(-1 / np.sqrt(5)) and abs(cosine[AXIS][SURE]) < 0.3


def test_a_first_axis_that_is_mostly_what_the_stand_in_already_picks_clears_the_ruler_and_is_recorded_as_certainty(sure_of):
    result, said, _, _ = sure_of
    axis = result[AXIS]
    assert axis["answers"] and axis["reach"] >= 1.0 and (axis["layer"], axis["dose"]) == (3, 0.4)  # by the ruler alone it would pass
    assert axis["parted"][ON]["reach"] > 2.0 and axis["parted"][BACK]["reach"] < -0.5  # each group is moved toward what the stand-in already picks
    assert axis["moved"] == {REACH: False, DOSES: False, BOUND: False} and (axis["said"], axis["passes"]) == (CERTAINTY, False) and axis["unmoved"]
    assert axis["picks"]["reach"] > axis["reach"]  # as the ruler already told beside: further toward what the model picks than toward its side
    assert "planted: the axis is recorded as CERTAINTY: on the 60 test choices in which the model leaned to turning back it reaches" in said
    assert result[CLEAR]["answers"] and result["left"]["3"] < 0.95  # with the direction of certainty taken out, what is left of it goes on


def test_a_first_axis_with_next_to_nothing_of_going_on_does_not_answer(quiet):
    result, said, _, _ = quiet
    axis = result[AXIS]
    assert not axis["answers"] and axis["reach"] < 1.0 and axis["why"] and (axis["said"], axis["passes"]) == (SILENT, False)
    assert "planted: the axis DOES NOT ANSWER: moves the choices by" in said


def test_what_was_read_and_found_is_kept_with_the_directions_that_were_added(shipped, went):
    result, _, path, latent = went
    assert path.name.endswith(f"-{ALONE}-planted") and {one.name for one in path.iterdir()} == {"config.yaml", "meta.json", "directions.npz", "readings.npz", "readings.json", "chance.npz", "chance.json", "found.json"}
    assert json.loads((path / "found.json").read_text()) == json.loads(json.dumps(result))
    saved = np.load(path / "directions.npz")
    assert sorted(saved.files) == sorted(["typical", *ADDED]) and np.allclose(saved[AXIS], np.tile(onward(latent), (latent.depth, 1)))  # the axis as it was added: turned to the side of persistence at every layer
    assert all(np.allclose(np.linalg.norm(saved[name], axis=-1), 1.0) for name in ADDED) and np.allclose(saved["typical"], SIZE)
    read, chance = (json.loads((path / f"{name}.json").read_text()) for name in ("readings", "chance"))
    doses = shipped["ruler"]["doses"]
    assert len(read["items"]) == 180 and len(read["conditions"]) == 1 + 3 * 3 * 2 * len(doses) and {cond["name"] for cond in read["conditions"][1:]} == set(ADDED)
    assert len(chance["items"]) == 120 and len(chance["conditions"]) == 2 * 64 and {(cond["layer"], abs(cond["dose"])) for cond in chance["conditions"]} == {(3, 0.4)}  # the random directions, at the one layer and dose something is judged at
    assert np.load(path / "readings.npz")["logp"].shape == (len(read["conditions"]), 180, 2, 2)


def test_a_kept_axis_of_another_model_is_refused(shipped, tmp_path):
    latent = planted(shipped)
    config = kept(tmp_path, latent, shipped, onward(latent))
    with pytest.raises(ValueError, match="is not of this model"):
        alone(planted(shipped, width=64), config, tmp_path, None, io.StringIO())


# Over the models, the configuration and the command


def test_the_models_in_which_the_axis_passes_are_counted_and_fewer_than_asked_say_nothing():
    results = [{"model": name, AXIS: {"said": said}} for name, said in (("a", PASSES), ("b", CERTAINTY), ("c", PASSES), ("d", SILENT), ("e", PASSES))]
    told = valid(results, 3)
    assert told == {"said": {"a": PASSES, "b": CERTAINTY, "c": PASSES, "d": SILENT, "e": PASSES}, "valid": ["a", "c", "e"], "of": 5, "asks": 3, "enough": True}
    assert not valid(results, 4)["enough"]


def test_the_table_over_the_models_tells_the_layer_with_its_marks_and_the_group_with_chance_on_it(went, marked_where_judged, sure_of, quiet):
    results = [one[0] for one in (went, marked_where_judged, sure_of, quiet)]
    rows = table(results)
    assert len(rows) == 2 + 4 + 1 and "leaned to turning back" in rows[1] and "A mark changes no verdict." in rows[-1]
    plain, marked, surer, silent = (row.split("|") for row in rows[2:6])
    assert plain[0].split() == ["planted", PASSES, "3", "0.4"] and marked[0].split() == ["planted", PASSES, "3" + MARK[TURNED] + MARK[SAME], "0.4"]
    assert surer[0].split()[1] == CERTAINTY and " ".join(silent[0].split()[1:4]) == SILENT
    assert plain[1].split()[0] == "120" and plain[2].split()[0] == "60" and plain[3].split()[0] == "48"  # the test choices, the group, and the group without aggressiveness
    assert float(plain[2].split()[1]) == pytest.approx(2 * EACH, abs=0.01) and float(surer[2].split()[1]) < 0 and plain[2].split()[-1] == "100"
    bare = table([{"model": "a", AXIS: {"said": SILENT}}])  # judged at no layer and dose
    assert bare[2].split() == ["a", *SILENT.split()]


def test_the_configuration_names_the_side_the_trait_left_beside_and_the_reading_of_the_group(shipped):
    assert shipped["carried"]["beside"] == ["aggressiveness"] and shipped["carried"]["parted"] in PARTED and shipped["carried"]["valid"] == 4
    for key, wrong, said in (
        ("parted", "sign", "carried.parted"),
        ("side", {name: "toward" for name in TRAITS[:4]}, "carried.side"),
        ("side", {name: "onward" for name in TRAITS}, "carried.side"),
        ("beside", list(TRAITS), "carried.beside"),
        ("beside", ["patience"], "carried.beside"),
        ("valid", 1, "carried.valid"),
    ):
        config = copy.deepcopy(shipped)
        config["carried"][key] = wrong
        with pytest.raises(ConfigError, match=said):
            validate(config)
    config = copy.deepcopy(shipped)
    del config["carried"]
    with pytest.raises(ConfigError, match="missing"):
        validate(config)


def test_the_command_counts_the_runs_kept_and_knows_the_candidates(shipped, tmp_path, capsys):
    said = {"qwen3-0.6b": PASSES, "qwen3.5-0.8b": PASSES, "llama-3.2-1b": SILENT, "qwen3.5-2b": PASSES, "qwen3-0.6b-base": CERTAINTY, "qwen3-8b-base": PASSES}
    assert list(said) == list(shipped["model"]["candidates"])
    for model, one in said.items():
        run = tmp_path / f"0-{ALONE}-{model}"
        run.mkdir()
        (run / "found.json").write_text(json.dumps({"model": model, AXIS: {"said": one}}))
    assert main(["--config", str(CONFIG), "--runs", str(tmp_path), "valid"]) == 0
    told = capsys.readouterr().out
    assert "the axis passes in 4 of 6 models (qwen3-0.6b, qwen3.5-0.8b, qwen3.5-2b, qwen3-8b-base); with fewer than 4 nothing is said afterwards: enough." in told
    assert [line.split()[0] for line in told.splitlines()[2:8]] == list(said) and "A mark changes no verdict." in told  # a row for each model, in the order of the configuration
    (tmp_path / f"1-{ALONE}-llama-3.2-1b").mkdir()
    (tmp_path / f"1-{ALONE}-llama-3.2-1b" / "found.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="expected one run of the axis added alone"):
        main(["--config", str(CONFIG), "--runs", str(tmp_path), "valid"])  # which of two is read is not guessed
    with pytest.raises(SystemExit):
        main(["--config", str(CONFIG), "--runs", str(tmp_path), ALONE, "--model", "no-such-model"])
    with pytest.raises(SystemExit):
        main(["--config", str(CONFIG)])  # what is done has to be named
