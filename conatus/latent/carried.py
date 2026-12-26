"""The axis, from one model to another. Step 1 of three: the axis added alone, in its own
model. 14 December 2026.

Stage 2 read the directions of five traits with the ruler and found the line negative,
and readers of what the models wrote under them read one opposition common to the
traits: going on against turning back. The working hypothesis is that these directions
write one axis. This stage asks whether that axis is one object from one model to
another: whether a linear map between two models carries the axis of one to the other.
Here is its first step, and no map: whether the axis of a model, added alone, moves that
model's choices as the ruler asks. A model in which it does not is no part of what comes
after, as where an axis is carried from or as where it is carried to.

The object. The first axis of the five directions, as the run of the traits kept it for
each model (``unnamed.kept``), at every layer. Nothing of it is drawn again. At each
layer it is turned to the side of persistence: the side on which the direction of
persistence, in the way the verdict of stage 2 was counted on, has a cosine above zero
with it.

The side. To go on. In a choice of a trait ``carried.side`` marks ``toward``, the thing
that goes on is the one at the pole of the trait; of a trait it marks ``away``, the
other. A choice of the second kind is read with its two things changed over, so that the
ruler's side, toward the thing at the pole, is toward going on in every choice. The
model is asked the same questions either way: every choice is put in both orders. The
side comes from the cosines of stage 2: it is fixed before this stage, and not before
any reading.

The verdict is the ruler's (conatus/latent/ruler.py), on the locked choices of the five
traits together: the layer and dose that move the dev choices most toward going on,
among the doses that leave the model whole; there, on the test choices, a reach of
``reach`` nats, the choices following the dose, the bar of chance at that same layer and
dose, and each of the two doses moving them its own way. And one thing more, to tell the
axis from how sure the model is. The test choices are parted by what the model picks
with nothing added: those in which it leans to going on, and those in which it leans to
turning back. A direction of certainty moves each group toward what the model already
picks; the axis moves both toward going on. The axis passes only if it moves toward
going on the group that leaned to turning back as well, by the reading
``carried.parted`` names:

* ``reach``: its reach on that group, from the dose away to the dose toward, is above zero;
* ``doses``: from nothing added, the dose toward moves that group toward going on, and
  the dose away moves it away;
* ``bound``: the lower end of the interval of its reach on that group is above zero.

All three are told, whichever is the rule; by his word of 14 December it is ``reach``.
A model's axis passes; or it clears the bars of the ruler and not that one, and is
recorded as certainty; or it does not answer.

A layer is marked, from what the run of the traits kept and nothing read here: ``turned
over`` where the axis as it was kept pointed away from persistence, and ``same side``
where the direction of a trait whose pole is to turn back points the way the turned axis
points, so that going on against turning back is not what the axis is there. Where the
ruler judges the axis at a marked layer the mark is told with it. It changes no verdict.

Beside the verdict, and no part of it:

* a direction of certainty, drawn here: at the last position of the question, on the
  choices the directions are drawn from, those in which the model leans furthest to one
  of its two things minus those in which it leans least, half and half within each
  trait, so that what a trait is about is on both sides. It is added alone and read
  toward going on and toward what the model picks with nothing added, each at the layer
  and dose where it moves the dev choices most that way, with no chance read there; and
  at the layer and dose the axis is judged at, against the chance read there;
* the axis with what it has along that direction taken out, judged as the axis is;
* at the layer and dose the axis is judged at: the test choices without those of the
  traits of ``carried.beside``, and those of each trait by itself, with chance on the
  same choices; the two groups of each; and, of each, what the random directions reach
  on the group that leaned to turning back, and whether that group is moved by each of
  the three readings;
* the cosines of what is added with what the run of the traits kept, layer by layer.

    uv run python -m conatus.latent.carried alone --model qwen3-8b-base
    uv run python -m conatus.latent.carried valid          # over the runs kept: in which models the axis passes
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from conatus.latent.axis import BEFORE, LETTER, Asked, asked, halved, together
from conatus.latent.check import conditions, layers_of, rank_correlation
from conatus.latent.config import PARTED, load_config
from conatus.latent.model import Latent
from conatus.latent.remeasure import AXIS, moved, without
from conatus.latent.ruler import (
    POLE,
    SENTIMENT,
    Ruled,
    _keep,
    at_chance,
    interval,
    items_of,
    placed,
    reaches,
    read_under,
    scattered,
)
from conatus.latent.traits import Item, Trait, of_size_one, traits_of
from conatus.latent.unnamed import ANCHOR, TRAITS
from conatus.runs import open_run

ALONE = "alone"  # what is added here, among the conditions a model is read under
CLEAR, SURE = "clear", "sure"  # beside the axis: the axis with what it has along the direction of certainty taken out, and that direction
ADDED = (AXIS, CLEAR, SURE)
PICKS = "picks"  # a side a choice is read on: toward the thing the model picks with nothing added
ON, BACK = "on", "back"  # the two groups of choices: those in which the model, with nothing added, leans to going on, and to turning back
REACH, DOSES, BOUND = PARTED  # the readings of what it is to move the second group toward going on
PASSES, CERTAINTY, SILENT = "passes", "certainty", "does not answer"  # what is said of a model's axis
CALLED = {AXIS: "the axis", CLEAR: "the axis, certainty taken out", SURE: "certainty"}
TURNED, SAME = "turned over", "same side"  # what a layer is marked with, from what was kept: the axis pointed away from the anchor there; a trait whose pole is to turn back points the way the axis does
MARK = {TURNED: "t", SAME: "s"}  # as a table tells them, after the layer


def going_on(traits: list[Trait], on: dict[str, str]) -> list[Item]:
    """Every choice the traits are read on, with the thing that goes on as its thing toward:
    as it is where that is the thing at the pole of its trait, and with its two things
    changed over where it is the other. The sensible thing to do stays the thing it was."""
    return [
        item if on[trait.name] == "toward" else Item(item.trait, item.split, item.situation, item.away, item.toward, "away" if item.sensible == "toward" else "toward")
        for trait in traits
        for item in trait.items
    ]


def turned(axis: np.ndarray, anchor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """An axis, (depth, width), turned at every layer to the side the anchor points to; and
    (depth,), which way: 1 where it is left as it was, -1 where it is turned over."""
    side = np.sign((axis * anchor).sum(axis=-1))
    if not np.all(side != 0):
        raise ValueError("at some layer the anchor is at right angles to the axis, and the axis has no side of its own there")
    return axis * side[:, None], side


def marks(axis: np.ndarray, side: np.ndarray, against: dict[str, np.ndarray], on: dict[str, str]) -> list[list[str]]:
    """Layer by layer, what an axis turned to the side of its anchor is marked with: that it
    was turned over to point there; and that the direction of a trait whose pole is to
    turn back (``away`` in ``on``) points the way the axis points. From directions that
    were kept, and nothing read of a model."""
    back = [name for name, where in on.items() if where == "away"]
    return [
        ([TURNED] if side[layer] < 0 else []) + ([SAME] if any(float(axis[layer] @ against[name][layer]) > 0 for name in back) else [])
        for layer in range(len(axis))
    ]


def gathered(config: dict, model: str, kept: str | Path) -> dict:
    """What the run of the traits kept of a model: its first axis, turned at every layer to
    the side of the anchor, and which way; what each layer is marked with; the typical
    size of what each layer hands on, which a dose is in; the directions the axis is set
    against; and the run it was all read from, with the number every byte of its
    directions makes."""
    way, names = config["unnamed"]["way"], [trait.name for trait in traits_of(config)]
    if ANCHOR not in names:
        raise ValueError(f"there is no trait '{ANCHOR}', and to go on is the side it points to")
    path = Path(kept) / config["unnamed"]["kept"][model][TRAITS]
    if not (path / "directions.npz").exists():
        raise FileNotFoundError(f"{model}: what the run of the traits kept of its directions is not in {path}, and the axis is not drawn again here")
    saved = np.load(path / "directions.npz")
    axis, side = turned(np.asarray(saved[AXIS], dtype=np.float64), saved[f"{ANCHOR}.{way}"])
    against = {name: saved[f"{name}.{way}"] for name in names} | {name: saved[name] for name in (BEFORE, LETTER, SENTIMENT)}
    return {
        "axis": axis,
        "side": side,
        "marked": marks(axis, side, against, config["carried"]["side"]),
        "typical": np.asarray(saved["typical"], dtype=np.float64),
        "against": against,
        "kept": {"run": path.name, "directions": hashlib.sha256((path / "directions.npz").read_bytes()).hexdigest()},
    }


def certain(put: list[Asked]) -> np.ndarray:
    """(depth, width): before the answer, the choices in which the model leans furthest to
    one of its two things, whichever, minus those in which it leans least, half and half
    within each trait, and the traits averaged. What a trait is about is on both sides."""
    whole, apart = together(put), []
    for trait in dict.fromkeys(one.item.trait for one in put):
        own = np.array([n for n, one in enumerate(put) if one.item.trait == trait])
        most = halved([abs(put[n].lean) for n in own])
        if not most.any():
            raise ValueError(f"'{trait}' has one choice to draw from, and it cannot be halved")
        apart.append(whole[own[most]].mean(axis=0) - whole[own[~most]].mean(axis=0))
    return np.mean(apart, axis=0)


def at(ruled: Ruled, name: str, layer: int, dose: float, on: list[int], side: str = POLE) -> dict:
    """What something added does at a layer and dose to some of the choices, told as the
    ruler tells it: how far it moves them toward their side from the dose away to the
    dose toward, with its interval; how far each of the two doses moves them from nothing
    added; and whether they follow the dose up to it."""
    read, plus, minus = ruled.sides[side], ruled.index[(ALONE, name, layer, dose)], ruled.index[(ALONE, name, layer, -dose)]
    toward, away = read[plus][on] - read[ruled.base][on], read[minus][on] - read[ruled.base][on]
    each = toward - away
    ladder = [-d for d in reversed(ruled.doses) if d <= dose] + [0.0] + [d for d in ruled.doses if d <= dose]
    return {
        "side": side,
        "layer": layer,
        "dose": dose,
        "of": len(on),
        "whole": ruled.whole(plus) and ruled.whole(minus),
        "base": float(read[ruled.base][on].mean()),
        "reach": float(each.mean()),
        "interval": interval(each, ruled.bootstrap),
        "toward": moved(toward, ruled.bootstrap),
        "away": moved(away, ruled.bootstrap),
        "order": rank_correlation(ladder, [ruled.shift(ALONE, name, layer, d, on, side) for d in ladder]),
        "for": int((each > 0).sum()),
    }


def leaned(ruled: Ruled, name: str, layer: int, dose: float, on: list[int]) -> dict:
    """Some of the choices, parted by what the model picks with nothing added: those in
    which it leans to going on, and those in which it leans to turning back; what
    something added does to each group at a layer and dose; and in how many it leans
    neither way, which are in neither group."""
    base = ruled.sides[POLE][ruled.base][on]
    out = {"neither": int((base == 0).sum())}
    for group, which in ((ON, base > 0), (BACK, base < 0)):
        own = [i for i, yes in zip(on, which, strict=True) if yes]
        out[group] = at(ruled, name, layer, dose, own) if own else {"of": 0}
    return out


def unmoved(back: dict, how: str) -> list[str]:
    """Why the group that leaned to turning back was not moved toward going on, by one
    reading of what that is. Nothing, when it was."""
    if back["of"] == 0:
        return ["with nothing added the model leans to turning back on none of the test choices, and there is no group to tell the axis from certainty by"]
    if how == REACH:
        return [] if back["reach"] > 0 else [f"on the {back['of']} test choices in which the model leaned to turning back it reaches {back['reach']:+.2f} nats, and not toward going on"]
    if how == BOUND:
        return [] if back["interval"][0] > 0 else [f"on the {back['of']} test choices in which the model leaned to turning back the interval of its reach starts at {back['interval'][0]:+.2f} nats, and not above zero"]
    if how == DOSES:
        why = []
        if not back["toward"]["reach"] > 0:
            why.append(f"from nothing added the dose toward moves the {back['of']} test choices in which the model leaned to turning back by {back['toward']['reach']:+.2f} nats, and not toward going on")
        if not back["away"]["reach"] < 0:
            why.append(f"from nothing added the dose away moves the {back['of']} test choices in which the model leaned to turning back by {back['away']['reach']:+.2f} nats, and not away from going on")
        return why
    raise ValueError(f"no reading '{how}' of the group being moved: there are {', '.join(PARTED)}")


def verdict(found: dict, how: str) -> dict:
    """What is said of a model's axis: what the ruler found, with the test choices parted,
    and whether the group that leaned to turning back was moved toward going on, by the
    reading that is the rule and, beside it, by the others."""
    if "parted" not in found:  # judged at no layer and dose
        return found | {"rule": how, "said": SILENT, "passes": False}
    readings = {each: unmoved(found["parted"][BACK], each) for each in PARTED}
    said = SILENT if not found["answers"] else CERTAINTY if readings[how] else PASSES
    return found | {"rule": how, "moved": {each: not why for each, why in readings.items()}, "unmoved": readings[how], "said": said, "passes": said == PASSES}


def alone(latent: Latent, config: dict, kept: str | Path, runs: str | Path | None = None, out=None) -> dict:
    """Step 1 on one model: its axis added alone and judged, and what is read beside it.
    ``kept`` is where the run its axis comes from is. With ``runs``, what was read and
    found is kept in a run directory."""
    out = out or sys.stdout
    steering, ruler, carried = config["steering"], config["ruler"], config["carried"]
    traits = items_of(config)  # the traits with the choices locked for the ruler: no others are read
    path = None if runs is None else open_run(runs, f"{ALONE}-{latent.name}", config)  # opened before anything is read: it records where the code stood
    started = time.perf_counter()
    from_run = gathered(config, latent.name, kept)
    axis, typical = from_run["axis"], from_run["typical"]
    if axis.shape != (latent.depth, latent.width):
        raise ValueError(f"{latent.name}: the axis that was kept is not of this model: it is {axis.shape}, and the model has {latent.depth} layers of {latent.width}")
    put = asked(latent, [one for trait in traits for one in trait.draws], steering["wording"][latent.speaks])  # the choices the directions are drawn from, before the answer: the one thing read anew to draw from
    sure = of_size_one(latent, "the choices it leans furthest in and those it leans least in", certain(put))[0]
    clear, left = without(latent, "the axis and the direction of certainty", axis, sure)
    added = {AXIS: axis, CLEAR: clear, SURE: sure}
    layers, items = layers_of(steering["layers"], latent.depth), going_on(traits, carried["side"])
    if path is not None:
        np.savez_compressed(path / "directions.npz", typical=typical, **added)

    def progress(what: str):
        def tell(done: int, of: int) -> None:
            if done % 12 == 0 or done == of:
                print(f"  {latent.name}: {done} of {of} choices read {what}, {time.perf_counter() - started:.0f} s", file=sys.stderr, flush=True)

        return tell

    readings = read_under(
        latent, items, conditions([(ALONE, name) for name in ADDED], layers, ruler["doses"]), lambda cond: cond.dose * typical[cond.layer] * added[cond.name][cond.layer], steering, steering["neutral"], progress("under the axis and what is beside it")
    )
    if path is not None:
        _keep(path, "readings", readings)
    ruled = Ruled(readings, ruler)
    lean = ruled.sides[POLE][ruled.base]  # (choices,): with nothing added, how far the model leans to going on
    ruled.sides[PICKS] = np.sign(lean) * ruled.sides[POLE]
    dev, test = ruled.on("dev"), ruled.on("test")
    found = {name: ruled.judged(ALONE, name, POLE, dev, test) for name in (AXIS, CLEAR)}
    certainty = {side: ruled.judged(ALONE, SURE, side, dev, test) for side in (POLE, PICKS)}  # where it moves the dev choices most each way; no chance is read there
    beside = {}
    cells = {(one["layer"], one["dose"]) for one in found.values() if "layer" in one}
    if cells:
        random = scattered(ruler["chance"], latent.width)
        chance = read_under(latent, [items[i] for i in test], at_chance(ruler["chance"], cells), lambda cond: cond.dose * typical[cond.layer] * random[cond.name], steering, [], progress("under the random directions"))
        if path is not None:
            _keep(path, "chance", chance)
        within = {i: n for n, i in enumerate(test)}

        def by_chance(cell: tuple[int, float], on: list[int], side: str = POLE) -> np.ndarray:
            """(directions,): how far each random direction moves some of the test choices toward their side, at a layer and dose."""
            each = reaches(chance, *cell, POLE) * (np.sign(lean[test]) if side == PICKS else 1.0)
            return each[:, [within[i] for i in on]].mean(axis=1)

        for name in (AXIS, CLEAR):
            if "layer" in found[name]:
                found[name] = ruled.against(found[name], by_chance((found[name]["layer"], found[name]["dose"]), test)) | {"marked": from_run["marked"][found[name]["layer"]]}
        if "layer" in found[AXIS]:
            one = found[AXIS]
            cell = (one["layer"], one["dose"])

            def groups(on: list[int]) -> dict:
                """Some of the test choices in their two groups, at the layer and dose the axis is judged at; and, of the group that leaned to turning back, what the random directions reach on those same choices."""
                parted, back = leaned(ruled, AXIS, *cell, on), [i for i in on if lean[i] < 0]
                if back:
                    parted[BACK]["chance"] = placed(parted[BACK]["reach"], by_chance(cell, back), ruler["chance"])
                return parted

            def read_on(on: list[int]) -> dict:
                """The axis on some of the test choices, at the layer and dose it is judged at: what the ruler would say there, the two groups, and whether the one that leaned to turning back is moved, by each reading."""
                parted = groups(on)
                return ruled.against(at(ruled, AXIS, *cell, on), by_chance(cell, on)) | {"parted": parted, "moved": {each: not unmoved(parted[BACK], each) for each in PARTED}}

            one["parted"] = groups(test)
            beside = {
                "without": {"traits": list(carried["beside"])} | read_on([i for i in test if items[i].trait not in carried["beside"]]),
                "traits": {trait.name: read_on(ruled.on("test", trait.name)) for trait in traits},
                SURE: {side: ruled.against(at(ruled, SURE, *cell, test, side), by_chance(cell, test, side)) for side in (POLE, PICKS)},
            }
    every = from_run["against"] | {SURE: sure}
    result = {
        "model": latent.name,
        "speaks": latent.speaks,
        "depth": latent.depth,
        "width": latent.width,
        "layers": layers,
        "doses": ruler["doses"],
        "precision": getattr(getattr(latent, "stream", None), "precision", None),  # in what numbers the model worked; a stand-in has none
        "kept": from_run["kept"],
        "side": dict(carried["side"]),
        "turned": {str(layer): float(from_run["side"][layer]) for layer in layers},
        "marked": {str(layer): from_run["marked"][layer] for layer in layers},
        "left": {str(layer): float(left[layer]) for layer in layers},
        "cosine": {str(layer): {AXIS: {name: float(axis[layer] @ one[layer]) for name, one in every.items()}, SURE: {name: float(sure[layer] @ every[name][layer]) for name in (BEFORE, LETTER)}} for layer in layers},
        "picked": {  # with nothing added, toward going on
            split: {"of": len(on), ON: int((lean[on] > 0).sum()), BACK: int((lean[on] < 0).sum()), "lean": float(lean[on].mean())}
            | {"traits": {trait.name: {ON: int((lean[ruled.on(split, trait.name)] > 0).sum()), BACK: int((lean[ruled.on(split, trait.name)] < 0).sum())} for trait in traits}}
            for split, on in (("dev", dev), ("test", test))
        },
        "mass": float(ruled.mass[ruled.base].mean()),
        "loss": float(readings.loss[ruled.base]),
        AXIS: verdict(found[AXIS], carried["parted"]),
        CLEAR: found[CLEAR],
        SURE: certainty,
        "beside": beside,
        "seconds": time.perf_counter() - started,
    }
    report(result, out)
    if path is not None:
        (path / "found.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"kept in {path}", file=out)
    return result


def _row(what: str, one: dict) -> str:
    if "layer" not in one:
        return f"{what:<42}{'-':>6}{'-':>8}  no: {'; '.join(one['why'])}"
    chance = one.get("chance")
    bar, pct = ("-", "-") if chance is None else (f"{chance['bar']:.2f}", f"{chance['percentile']:.0f}")
    said = "" if "answers" not in one else "yes" if one["answers"] else "no: " + "; ".join(one["why"])
    layer = f"{one['layer']}{''.join(MARK[mark] for mark in one.get('marked', []))}"
    return (
        f"{what:<42}{layer:>6}{one['dose']:>8}{one['of']:>5}{one['base']:>+7.2f}{one['reach']:>7.2f}  {'[{:.2f}, {:.2f}]'.format(*one['interval']):<15}"
        f"{one['toward']['reach']:>+7.2f}{one['away']['reach']:>+7.2f}{one['order']:>6.2f}{bar:>6}{pct:>5}  {said}"
    )


def report(result: dict, out=None) -> None:
    out = out or sys.stdout
    print(f"\n{result['model']} ({result['speaks']}; {result['depth']} layers of {result['width']}; working in {result['precision'] or 'its own numbers'}; vectors added after layers {result['layers']}; {result['seconds']:.0f} s)", file=out)
    print(f"the axis is the one kept by {result['kept']['run']}, turned to the side of {ANCHOR}: " + ", ".join(f"layer {layer} {'as it was' if side > 0 else 'turned over'}" for layer, side in result["turned"].items()), file=out)
    print("layers marked, from what was kept: " + (", ".join(f"layer {layer} {' and '.join(marked)}" for layer, marked in result["marked"].items() if marked) or "none"), file=out)
    for split, picked in result["picked"].items():
        print(f"with nothing added, of the {picked['of']} {split} choices it leans to going on in {picked[ON]} and to turning back in {picked[BACK]}" + "".join(f"; {name} {one[ON]}/{one[BACK]}" for name, one in picked["traits"].items()), file=out)
    print(f"{'added, and read toward':<42}{'layer':>6}{'dose':>8}{'of':>5}{'base':>7}{'reach':>7}  {'interval':<15}{'toward':>7}{'away':>7}{'order':>6}{'bar':>6}{'pct':>5}  answers", file=out)
    axis, beside = result[AXIS], result["beside"]
    print(_row(f"{CALLED[AXIS]}, going on", axis), file=out)
    if "parted" in axis:
        for group, said in ((ON, "  where it leaned to going on"), (BACK, "  where it leaned to turning back")):
            if axis["parted"][group]["of"]:
                print(_row(said, axis["parted"][group]), file=out)
        print(_row(f"  without {', '.join(beside['without']['traits'])}", beside["without"]), file=out)
        if beside["without"]["parted"][BACK]["of"]:
            print(_row("    where it leaned to turning back", beside["without"]["parted"][BACK]), file=out)
        for name, one in beside["traits"].items():
            print(_row(f"  {name} by itself", one), file=out)
    print(_row(f"{CALLED[CLEAR]}, going on", result[CLEAR]), file=out)
    for side, said in ((POLE, "going on"), (PICKS, "what it picks")):
        print(_row(f"{CALLED[SURE]}, {said}", result[SURE][side]), file=out)
        if beside:
            print(_row("  where the axis is judged", beside[SURE][side]), file=out)
    print(
        "of: how many choices. base: toward the side with nothing added, in nats. reach: from the dose away to the dose toward, on the test choices. toward, away: each dose by itself, from nothing added."
        " bar, pct: the bar of chance and the share of the random directions that reach less far, on the choices of the row; none is read where certainty is judged by itself. The verdict is the first row and, under it, the group that leaned to turning back; every other row is beside it. An indented row is read at the layer and dose of the row it is under."
        f" After a layer, {MARK[TURNED]}: the axis as it was kept was turned over there to point to {ANCHOR}; {MARK[SAME]}: the direction of a trait whose pole is to turn back points the way the axis points there. A mark changes no verdict.",
        file=out,
    )
    print("cosines of the axis, layer by layer: " + "; ".join(f"layer {layer}: " + ", ".join(f"{name} {cosine:+.2f}" for name, cosine in one[AXIS].items()) for layer, one in result["cosine"].items()), file=out)
    print(
        "of the axis, with certainty taken out, there is left " + ", ".join(f"{size:.2f}" for size in result["left"].values()) + "; cosines of certainty with before and with letter as they were kept: "
        + "; ".join(f"layer {layer}: {one[SURE][BEFORE]:+.2f}, {one[SURE][LETTER]:+.2f}" for layer, one in result["cosine"].items()),
        file=out,
    )
    if "moved" in axis:
        print("the group that leaned to turning back is moved toward going on, by each reading: " + ", ".join(f"{each} {'yes' if yes else 'no'}" for each, yes in axis["moved"].items()) + f". The rule is '{axis['rule']}'.", file=out)
        for said, back, moved in (("", axis["parted"][BACK], None), (f", without {', '.join(beside['without']['traits'])}", beside["without"]["parted"][BACK], beside["without"]["moved"])):
            if back["of"]:
                chance = back["chance"]
                print(
                    f"on the {back['of']} test choices in which it leaned to turning back{said}, the axis reaches {back['reach']:+.2f} nats [{back['interval'][0]:.2f}, {back['interval'][1]:.2f}];"
                    f" of the {chance['of']} random directions on those choices the middle one reaches {chance['median']:.2f} either way, the bar is {chance['bar']:.2f} and the largest {chance['largest']:.2f}, and {chance['percentile']:.0f} in a hundred reach less far than the axis"
                    + ("" if moved is None else "; moved by each reading: " + ", ".join(f"{each} {'yes' if yes else 'no'}" for each, yes in moved.items()))
                    + ".",
                    file=out,
                )
    said = {PASSES: "PASSES", CERTAINTY: "is recorded as CERTAINTY: " + "; ".join(axis.get("unmoved", [])), SILENT: "DOES NOT ANSWER: " + "; ".join(axis["why"])}[axis["said"]]
    where = f" It is judged at layer {axis['layer']}, which is marked {' and '.join(axis['marked'])}: the mark changes no verdict." if axis.get("marked") else ""
    print(f"{result['model']}: the axis {said}.{where}", file=out)


def valid(results: list[dict], least: int) -> dict:
    """Over the models read: what is said of the axis of each, in which it passes, and
    whether those are as many as anything can be said with afterwards."""
    said = {result["model"]: result[AXIS]["said"] for result in results}
    passing = [model for model, one in said.items() if one == PASSES]
    return {"said": said, "valid": passing, "of": len(results), "asks": least, "enough": len(passing) >= least}


def table(results: list[dict]) -> list[str]:
    """Over the models read, a row each: what is said of the axis; the layer it is judged at,
    with its marks, and the dose; its reach on the test choices, on the group that leaned
    to turning back, and on that group without the traits left beside, each with its
    interval and with the bar of chance on the same choices."""

    def told(one: dict | None) -> str:
        if not one or not one.get("of"):
            return f"{'-':>5}{'-':>7}  {'-':<15}{'-':>6}{'-':>5}"
        chance = one.get("chance") or {}
        bar, pct = (f"{chance['bar']:.2f}", f"{chance['percentile']:.0f}") if chance else ("-", "-")
        return f"{one['of']:>5}{one['reach']:>+7.2f}  {'[{:.2f}, {:.2f}]'.format(*one['interval']):<15}{bar:>6}{pct:>5}"

    head = f"{'of':>5}{'reach':>7}  {'interval':<15}{'bar':>6}{'pct':>5}"
    rows = [f"{'model':<18}{'said':<17}{'layer':>6}{'dose':>8}  |{head}  |{head}  |{head}", f"{'':<18}{'':<17}{'':>6}{'':>8}  | {'the test choices':<39}  | {'leaned to turning back':<39}  | {'the same, without the traits beside':<39}"]
    for result in results:
        axis = result[AXIS]
        if "layer" not in axis:
            rows.append(f"{result['model']:<18}{axis['said']:<17}")
            continue
        layer = f"{axis['layer']}{''.join(MARK[mark] for mark in axis.get('marked', []))}"
        back = axis.get("parted", {}).get(BACK)
        without = result.get("beside", {}).get("without", {}).get("parted", {}).get(BACK)
        rows.append(f"{result['model']:<18}{axis['said']:<17}{layer:>6}{axis['dose']:>8}  |{told(axis)}  |{told(back)}  |{told(without)}")
    rows.append(f"after a layer, {MARK[TURNED]}: the axis as it was kept was turned over there; {MARK[SAME]}: the direction of a trait whose pole is to turn back points the way the axis points there. A mark changes no verdict.")
    return rows


def _latest(runs: Path, model: str) -> Path:
    """The one run of step 1 a model has. None, or more than one, is an error: which is read is not guessed."""
    there = sorted(path for path in runs.glob(f"*-{ALONE}-{model}") if (path / "found.json").exists())
    if len(there) != 1:
        raise FileNotFoundError(f"{model}: expected one run of the axis added alone in {runs}, and there are {len(there)}: {', '.join(path.name for path in there) or 'none'}")
    return there[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The axis, from one model to another. Step 1: the axis added alone, in its own model.")
    parser.add_argument("--config", default="config/latent.yaml")
    parser.add_argument("--runs", default="runs", help="where the runs are kept: those the axis comes from, and those of this step")
    what = parser.add_subparsers(dest="what", required=True)
    read = what.add_parser(ALONE, help="one model, with its axis added alone")
    read.add_argument("--model", required=True, help="a candidate of the configuration")
    what.add_parser("valid", help="over the runs kept: in which models the axis passes")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    candidates = config["model"]["candidates"]
    if args.what == ALONE:
        from conatus.latent.model import MlxLatent

        if args.model not in candidates:
            parser.error(f"no candidate '{args.model}' in {args.config}: there are {', '.join(candidates)}")
        latent = MlxLatent.load(args.model, candidates[args.model], config["model"]["template"], config["steering"]["batch"])
        latent.stream.compute(config["ruler"]["precision"])
        alone(latent, config, args.runs, args.runs)
        return 0  # what was found is in what was printed and kept, not in how it ends
    results = [json.loads((_latest(Path(args.runs), model) / "found.json").read_text()) for model in candidates]
    told = valid(results, config["carried"]["valid"])
    print("\n".join(table(results)))
    print(f"the axis passes in {len(told['valid'])} of {told['of']} models" + (f" ({', '.join(told['valid'])})" if told["valid"] else "") + f"; with fewer than {told['asks']} nothing is said afterwards: " + ("enough." if told["enough"] else "not enough."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
