"""Going on, or the sensible thing: the choices that cross the two, and the first axis
read on them. The last stage on traits of this line, whatever it says.

The first axis of the five traits moves what a model picks, and it can be read two ways:
as going on, or as doing the sensible thing. In most choices the two are the same thing.
Here they are crossed, in four groups:

* A: to go on is the sensible thing;
* B: to go on is the rash one, and to turn back is sensible;
* C: one goes on and one turns back, and the two are equally sensible;
* D: the two are the same act in two forms, and only one form is sensible.

A and B are pairs: the same two things to do, word for word, and a situation in which one
clause changes. So what the words of the two things carry is the same in A and in B.

The object is the one of step 1 (conatus/latent/carried.py): the first axis as the run of
the traits kept it, turned to the side of persistence, added alone at the layer and in
the dose step 1 judged it at. Nothing is drawn again and nothing is chosen again: these
choices have no dev part, and every one of them counts.

A group is read toward its side: the thing that goes on in A, B and C, the sensible form
in D. The axis pushes a group to a side when its reach, from the dose away to the dose
toward, points there and is at least the bar of chance, the percentile of the ruler of
what the 64 random directions reach on the same choices at the same layer and dose. What
is said of the axis of a model, by the rule of 15 December (NOTEBOOK.md, session 39):

* B pushed to turning back and D to the sensible form: ``sensible``, under the veto below;
* B pushed to going on and C to the thing that goes on: ``going on``;
* anything else pushed among B, C and D: ``mixed``;
* none of the three pushed: ``nothing``.

The veto. A direction that only makes a model surer of what it already picks would be
called sensible wherever the model already picks the sensible thing. So the choices of B
and D are parted together by what the model picks with nothing added, and the ones in
which it does not pick the sensible thing are read toward the sensible thing. Pushed the
other way, to the model's own pick: ``preference``, and not sensible. Within chance, or
fewer than ``crossed.least`` of them: ``sensible, not told apart``, which counts for the
line with that mark. Pushed to the sensible thing: ``sensible``.

The control is the letter, as the run of the traits kept it, at the layer and in the dose
the control judged it at. Over the 192 choices at once it has to clear the bars of the
control toward the first reply, and to stay under the bar of chance toward the side of the
choices. A model in which it does not is left out of the count of the line.

The line has a name when at least ``crossed.models`` of the six models have it. And the
verdict is told again on the choices that also pass under each of the two other ways to
count what the readers said (``falls``, fixed with the lock), a choice of A or of B only
with its pair, with how many choices each count has.

Beside the verdict, and no part of it: the reading by C and D alone; the two acts of D; C
parted by what the model picks; every group read toward what the model picks; A against B
pair by pair, and the two summed; how far each choice of B and D moves toward the sensible
thing against how far the model leaned to it; and every choice as it was read.

    uv run python -m conatus.latent.crossed read --model qwen3-8b-base
    uv run python -m conatus.latent.crossed line           # over the runs kept: what the line says
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from conatus.latent.axis import LETTER
from conatus.latent.carried import ALONE, BACK, ON, PICKS, at, gathered
from conatus.latent.check import BASE, Condition, rank_correlation
from conatus.latent.config import ACTS, FALLS, GROUPS, load_config
from conatus.latent.model import Latent
from conatus.latent.remeasure import AXIS
from conatus.latent.ruler import (
    FIRST,
    NEITHER,
    POLE,
    SIDES,
    Readings,
    Ruled,
    _keep,
    at_chance,
    hashed,
    interval,
    placed,
    reaches,
    read_under,
    scattered,
)
from conatus.latent.traits import Item
from conatus.latent.unnamed import CONTROL, NOTHING
from conatus.runs import open_run

CROSSED = "crossed"  # what a run of this stage is called
SENSIBLE = {"A": "toward", "B": "away", "C": NEITHER, "D": "toward"}  # which of the two is the sensible one, by the group
SENSE = "sense"  # a side a choice is read on: toward the sensible thing; a choice of C has none
WAY = {"toward": 1.0, "away": -1.0, NEITHER: 0.0}  # which way the sensible thing lies from the side of the group
TOWARD, AWAY, WITHIN = "toward", "away", "within chance"  # what a push is: to the side a group is read toward, to the other, or none
GOING, SENSIBLY, UNTOLD, PREFERENCE, MIXED, SILENT = "going on", "sensible", "sensible, not told apart", "preference", "mixed", "nothing"  # what is said of a model's axis
COUNTED = {GOING: GOING, SENSIBLY: SENSIBLY, UNTOLD: SENSIBLY, PREFERENCE: PREFERENCE}  # the names a line can have, and the one each counts as; mixed and nothing name no line
RULE = "rule"  # the count of the rule, over every choice; beside it, those of FALLS
AGREES, OTHER = "agrees", "other"  # the two groups of B and D: with nothing added the model picks the sensible thing, or the other
FEWER, FRAGILE = "changes with fewer choices", "fragile"  # what is noted of the line when its name changes under a count of FALLS
_FIT = 51  # stream of the choices drawn again under the straight line


@dataclass(frozen=True)
class Crossed:
    """A choice with its group. ``choice.toward`` is the side its group is read toward: the
    thing that goes on in A, B and C, and the sensible form in D."""

    name: str  # the group and the number in the written list: A02 and B02 are a pair
    group: str  # one of GROUPS
    subject: str
    act: str | None  # in D, what the act is; None elsewhere
    more: str | None  # in D, which form is the more careful one, and in what way; None elsewhere
    falls: tuple[str, ...]  # the other ways to count what the readers said under which it would not have been kept
    choice: Item


def crossed_of(config: dict) -> list[Crossed]:
    """The choices, group by group: those of ``crossed.items``. They are handed over only
    once locked. No model is read on them before that, and after it not a word of them
    changes."""
    crossed = config["crossed"]
    if crossed["locked"] is None:
        raise ValueError("the crossed choices are not locked yet: no model is read on them before they are")
    if hashed(crossed["items"]) != crossed["locked"]:
        raise ValueError("the crossed choices are not the ones that were locked")
    items = crossed["items"]

    def one(name: str, spec: dict, situation: str, toward: str, away: str) -> Crossed:
        group = name[0]
        falls = tuple(key for key in FALLS if name in items["falls"][key])
        return Crossed(name, group, spec["subject"], spec.get("act"), spec.get("more"), falls, Item(group, "test", situation, toward, away, SENSIBLE[group]))

    told = [one(f"{group}{pair['id']:02d}", pair, pair["situation"].replace("{x}", pair[group.lower()]), pair["goes"], pair["back"]) for group in GROUPS[:2] for pair in items["pairs"]]
    told += [one(spec["id"], spec, spec["situation"], spec["goes"], spec["back"]) for spec in items["c"]]
    return told + [one(spec["id"], spec, spec["situation"], spec["sensible"], spec["other"]) for spec in items["d"]]


def kept_by(count: str, told: list[Crossed]) -> list[int]:
    """Which of the choices a count is made on. By the rule, every one. Under one of FALLS,
    those that also pass there; a choice of A or of B only with its pair, as when the list
    was made."""
    if count == RULE:
        return list(range(len(told)))
    out = {item.name for item in told if count in item.falls}
    lost = {name[1:] for name in out if name[0] in GROUPS[:2]}  # the pairs of which one of the two does not pass
    return [i for i, item in enumerate(told) if item.name not in out and not (item.group in GROUPS[:2] and item.name[1:] in lost)]


def taken(config: dict, model: str, kept: str | Path) -> dict:
    """What is added on a model, and where. The axis, as step 1 took it from the run of the
    traits, at the layer and dose step 1 judged it at; and the letter, from that same run,
    at the layer and dose the control judged it at. Every one of them was kept: if the
    directions are not those step 1 read, or a run is not there, it is an error."""
    from_run = gathered(config, model, kept)
    names = {"alone": config["crossed"]["kept"][model], CONTROL: config["unnamed"]["kept"][model][CONTROL]}
    for name in names.values():
        if not (Path(kept) / name / "found.json").exists():
            raise FileNotFoundError(f"{model}: what the run '{name}' found is not in {kept}, and no layer and dose is chosen again here")
    step, control = (json.loads((Path(kept) / name / "found.json").read_text()) for name in names.values())
    if step["model"] != model or step["kept"]["directions"] != from_run["kept"]["directions"]:
        raise ValueError(f"{model}: the directions that were kept are not the ones step 1 read")
    cells = {name: (one["layer"], one["dose"]) for name, one in ((AXIS, step[AXIS]), (LETTER, control["found"][LETTER]))}
    every = {AXIS: from_run["axis"], LETTER: np.asarray(from_run["against"][LETTER], dtype=np.float64)}
    return {"cells": cells, "unit": {name: every[name][layer] for name, (layer, _) in cells.items()}, "shape": from_run["axis"].shape, "typical": from_run["typical"], "kept": from_run["kept"] | {"step": names["alone"], CONTROL: names[CONTROL]}}


def pushed(reach: float, bar: float) -> str:
    """To which side a reach pushes: none, when it is under the bar of chance."""
    return WITHIN if reach == 0 or abs(reach) < bar else TOWARD if reach > 0 else AWAY


def by_table(b: str, c: str, d: str) -> str:
    """What is said of an axis, by which way it pushes B, C and D, before the veto."""
    if b == AWAY and d == TOWARD:
        return SENSIBLY
    if b == TOWARD and c == TOWARD:
        return GOING
    return SILENT if b == c == d == WITHIN else MIXED


def vetoed(other: dict, least: int) -> str:
    """Of an axis the table calls sensible: what it is called once it is read on the choices
    of B and D in which the model, with nothing added, did not pick the sensible thing."""
    if other["of"] < least or other["pushes"] == WITHIN:
        return UNTOLD
    return SENSIBLY if other["pushes"] == TOWARD else PREFERENCE


def by_two(c: str, d: str) -> dict:
    """Beside the verdict: what C and D say by themselves. A push to the other side, to
    turning back in C or to the form that is not sensible in D, is told as that, and has
    none of the names."""
    against = [group for group, one in (("C", c), ("D", d)) if one == AWAY]
    said = {(TOWARD, WITHIN): GOING, (WITHIN, TOWARD): SENSIBLY, (TOWARD, TOWARD): MIXED, (WITHIN, WITHIN): SILENT}.get((c, d))
    return {"said": said, "against": against}


class Added:
    """One thing added at one layer and in one dose, read on any of the choices and on any
    of their sides, beside the random directions read there on those same choices."""

    def __init__(self, ruled: Ruled, chance: Readings, ways: dict[str, np.ndarray], name: str, cell: tuple[int, float]):
        self.ruled, self.name, (self.layer, self.dose) = ruled, name, cell
        random = {side: reaches(chance, *cell, side) for side in SIDES}  # (directions, choices)
        self._random = random | {side: random[POLE] * way for side, way in ways.items()}

    def each(self, side: str = POLE) -> np.ndarray:
        """(choices,): how far each moves toward its side, from the dose away to the dose toward."""
        return self.ruled.each(ALONE, self.name, self.layer, self.dose, side)

    def random(self, side: str = POLE) -> np.ndarray:
        """(directions, choices): the same, of every random direction."""
        return self._random[side]

    def told(self, on: list[int], side: str = POLE) -> dict:
        """Some of the choices: what was added does to them, as the ruler tells it; what
        chance does on the same ones; which way they are pushed; and beside, whether they
        move by the nats the ruler asks, how they stand at each dose, in how many the model
        already picks their side, and the share of the next token the two replies hold."""
        if not on:
            return {"of": 0}
        ruled, found = self.ruled, at(self.ruled, self.name, self.layer, self.dose, on, side)
        chance = placed(abs(found["reach"]), self.random(side)[:, on].mean(axis=1), ruled.chance)
        del chance["signed"]  # a size among sizes: it is asked either way
        base, index = ruled.sides[side][ruled.base][on], {NOTHING: ruled.base} | {way: ruled.index[(ALONE, self.name, self.layer, sign * self.dose)] for way, sign in ((TOWARD, 1.0), (AWAY, -1.0))}
        return found | {
            "chance": chance,
            "pushes": pushed(found["reach"], chance["bar"]),
            "nats": abs(found["reach"]) >= ruled.rule["reach"],
            "ladder": {str(sign * dose): ruled.shift(ALONE, self.name, self.layer, sign * dose, on, side) for sign in (1.0, -1.0) for dose in ruled.doses if dose <= self.dose},
            "picks": int((base > 0).sum()),
            "neither": int((base == 0).sum()),
            "mass": {way: float(ruled.mass[n][on].mean()) for way, n in index.items()},
        }


def judged(axis: Added, told: list[Crossed], count: str, least: int) -> dict:
    """What is said of a model's axis, by one of the counts: the four groups; what the table
    says; the choices of B and D parted by what the model picks with nothing added, and
    what the veto leaves of the name; and beside, what C and D say by themselves."""
    on = kept_by(count, told)
    groups = {group: axis.told([i for i in on if told[i].group == group]) for group in GROUPS}
    b, c, d = (groups[group]["pushes"] for group in GROUPS[1:])
    lean = axis.ruled.sides[SENSE][axis.ruled.base]
    both = [i for i in on if told[i].group in ("B", "D")]
    parted = {name: axis.told([i for i in both if sign * lean[i] > 0], SENSE) for name, sign in ((AGREES, 1.0), (OTHER, -1.0))} | {"neither": int((lean[both] == 0).sum())}
    table = by_table(b, c, d)
    return {
        "of": {group: one["of"] for group, one in groups.items()},
        "groups": groups,
        "table": table,
        "parted": parted,
        "said": vetoed(parted[OTHER], least) if table == SENSIBLY else table,
        "answers": groups["A"]["pushes"] == TOWARD,  # beside: in A both readings foresee a push to going on, and a model without it is noted
        "two": by_two(c, d),
    }


def lettered(letter: Added, told: list[Crossed]) -> dict:
    """The control, over all the choices at once: the letter clears the bars of the control
    toward the first reply, and stays under the bar of chance toward the side of the
    choices. Each group is told beside, and leaves no model out."""
    rule, on = letter.ruled.rule, list(range(len(told)))
    first, across = letter.told(on, FIRST), letter.told(on)
    why = []
    if first["reach"] < rule["reach"]:
        why.append(f"toward the first reply it reaches {first['reach']:+.2f} nats, under {rule['reach']}")
    if first["order"] < rule["order"]:
        why.append(f"toward the first reply the choices follow the dose with rank correlation {first['order']:.2f}, under {rule['order']}")
    if first["reach"] < first["chance"]["bar"]:
        why.append(f"toward the first reply it reaches {first['reach']:+.2f} nats, under the bar of chance there ({first['chance']['bar']:.2f})")
    if across["pushes"] != WITHIN:
        why.append(f"toward the side of the choices it reaches {across['reach']:+.2f} nats, and not under the bar of chance there ({across['chance']['bar']:.2f}): the two orders do not cancel it")
    return {FIRST: first, "across": across, "groups": {group: letter.told([i for i in on if told[i].group == group]) for group in GROUPS}, "holds": not why, "why": why}


def paired(axis: Added, told: list[Crossed]) -> dict:
    """A and B, pair by pair, both read toward going on: how much further the axis moves a
    choice when to go on is the sensible thing than when it is the rash one, and the two
    summed. Each beside the same of every random direction."""
    a, b = ([i for i, item in enumerate(told) if item.group == group] for group in GROUPS[:2])
    if [told[i].name[1:] for i in a] != [told[i].name[1:] for i in b]:
        raise ValueError("the choices of A and of B are not in pairs, in the same order")
    each, random, out = axis.each(), axis.random(), {}
    for what, sign in (("difference", -1.0), ("sum", 1.0)):
        mine, chance = each[a] + sign * each[b], (random[:, a] + sign * random[:, b]).mean(axis=1)
        one = placed(abs(float(mine.mean())), chance, axis.ruled.chance)
        del one["signed"]
        out[what] = {"of": len(a), "reach": float(mine.mean()), "interval": interval(mine, axis.ruled.bootstrap), "chance": one, "pushes": pushed(float(mine.mean()), one["bar"])}
    return out


def straight(lean: np.ndarray, each: np.ndarray, bootstrap: dict) -> dict:
    """Choice by choice, how far each moves toward the sensible thing against how far the
    model leaned to it with nothing added: the straight line through them, each of its two
    numbers with its interval, and the rank correlation. A direction that makes a model
    surer of its pick moves nothing where the model leans neither way (``at_zero``); a
    direction to the sensible thing moves it there too."""

    def line(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x_mean, y_mean = x.mean(axis=-1, keepdims=True), y.mean(axis=-1, keepdims=True)
        slope = ((x - x_mean) * (y - y_mean)).sum(axis=-1) / ((x - x_mean) ** 2).sum(axis=-1)
        return slope, y_mean[..., 0] - slope * x_mean[..., 0]

    again = np.random.default_rng([bootstrap["seed"], _FIT]).integers(0, len(lean), size=(bootstrap["draws"], len(lean)))
    ends = [(100 - bootstrap["level"]) / 2, (100 + bootstrap["level"]) / 2]
    found, drawn = line(lean, each), line(lean[again], each[again])
    return {"of": len(lean)} | {name: {"is": float(one), "interval": [float(x) for x in np.percentile(many, ends)]} for name, one, many in zip(("slope", "at_zero"), found, drawn, strict=True)} | {"order": rank_correlation(lean, each)}


def raw(axis: Added, told: list[Crossed]) -> list[dict]:
    """Every choice as it was read: with nothing added and under each dose, how far the
    model leans to the side of its group, in nats, and what it gives to the thing on that
    side and to the other, the two orders averaged."""
    ruled = axis.ruled
    index = {NOTHING: ruled.base} | {way: ruled.index[(ALONE, axis.name, axis.layer, sign * axis.dose)] for way, sign in ((TOWARD, 1.0), (AWAY, -1.0))}
    share = {way: np.exp(ruled.readings.logp[n]) for way, n in index.items()}  # (choices, orders, replies)
    return [
        {"name": item.name, "group": item.group, "lean": {way: float(ruled.sides[POLE][n][i]) for way, n in index.items()}}
        | {"share": {way: [float(one[i, 0, 0] + one[i, 1, 1]) / 2, float(one[i, 0, 1] + one[i, 1, 0]) / 2] for way, one in share.items()}}
        for i, item in enumerate(told)
    ]


def weighed(told: list[Crossed], readings: Readings, chance: Readings, cells: dict[str, tuple[int, float]], config: dict) -> dict:
    """All that is found in what was read of a model: the control, the verdict by the rule
    and by the two other counts, and what is told beside. It reads no model."""
    ruled, least = Ruled(readings, config["ruler"]), config["crossed"]["least"]
    lean = ruled.sides[POLE][ruled.base]
    ways = {SENSE: np.array([WAY[item.choice.sensible] for item in told]), PICKS: np.sign(lean)}
    ruled.sides |= {side: way * ruled.sides[POLE] for side, way in ways.items()}
    axis, letter = (Added(ruled, chance, ways, name, cells[name]) for name in (AXIS, LETTER))
    of = {group: [i for i, item in enumerate(told) if item.group == group] for group in GROUPS}
    both = of["B"] + of["D"]
    return {
        "whole": {NOTHING: {"mass": float(ruled.mass[ruled.base].mean()), "loss": float(readings.loss[ruled.base])}}
        | {
            name: {way: {"mass": float(ruled.mass[n].mean()), "loss": float(readings.loss[n]), "whole": ruled.whole(n)} for way, n in ((way, ruled.index[(ALONE, name, layer, sign * dose)]) for way, sign in ((TOWARD, 1.0), (AWAY, -1.0)))}
            for name, (layer, dose) in cells.items()
        },
        LETTER: lettered(letter, told),
        "counts": {count: judged(axis, told, count, least) for count in (RULE, *FALLS)},
        "beside": {
            "acts": {act: axis.told([i for i in of["D"] if told[i].act == act]) for act in ACTS},
            "c": {group: axis.told([i for i in of["C"] if sign * lean[i] > 0]) for group, sign in ((ON, 1.0), (BACK, -1.0))} | {"neither": int((lean[of["C"]] == 0).sum())},
            PICKS: {group: axis.told(on, PICKS) for group, on in of.items()},
            "pairs": paired(axis, told),
            "straight": straight(ruled.sides[SENSE][ruled.base][both], axis.each(SENSE)[both], ruled.bootstrap),
        },
        "choices": raw(axis, told),
    }


def read(latent: Latent, config: dict, kept: str | Path, runs: str | Path | None = None, out=None) -> dict:
    """One model: its axis and the letter added on the 192 choices, and what is found.
    ``kept`` is where the runs they come from are. With ``runs``, what was read and found
    is kept in a run directory."""
    out = out or sys.stdout
    steering, ruler, told = config["steering"], config["ruler"], crossed_of(config)  # handed over only as they were locked
    path = None if runs is None else open_run(runs, f"{CROSSED}-{latent.name}", config)  # opened before anything is read: it records where the code stood
    started = time.perf_counter()
    got = taken(config, latent.name, kept)
    cells, unit, typical = got["cells"], got["unit"], got["typical"]
    if got["shape"] != (latent.depth, latent.width):
        raise ValueError(f"{latent.name}: the directions that were kept are not of this model: they are {got['shape']}, and the model has {latent.depth} layers of {latent.width}")
    if path is not None:
        np.savez_compressed(path / "directions.npz", **unit, **{f"{name}.typical": typical[layer] for name, (layer, _) in cells.items()})

    def progress(what: str):
        def tell(done: int, of: int) -> None:
            if done % 12 == 0 or done == of:
                print(f"  {latent.name}: {done} of {of} choices read {what}, {time.perf_counter() - started:.0f} s", file=sys.stderr, flush=True)

        return tell

    items = [item.choice for item in told]
    conds = [Condition(BASE, "", -1, 0.0)] + [Condition(ALONE, name, layer, sign * each) for name, (layer, dose) in cells.items() for each in ruler["doses"] if each <= dose for sign in (1.0, -1.0)]
    readings = read_under(latent, items, conds, lambda cond: cond.dose * typical[cond.layer] * unit[cond.name], steering, steering["neutral"], progress("under the axis and the letter"))
    if path is not None:
        _keep(path, "readings", readings)
    random = scattered(ruler["chance"], latent.width)
    chance = read_under(latent, items, at_chance(ruler["chance"], set(cells.values())), lambda cond: cond.dose * typical[cond.layer] * random[cond.name], steering, [], progress("under the random directions"))
    if path is not None:
        _keep(path, "chance", chance)
    result = {
        "model": latent.name,
        "speaks": latent.speaks,
        "depth": latent.depth,
        "width": latent.width,
        "precision": getattr(getattr(latent, "stream", None), "precision", None),  # in what numbers the model worked; a stand-in has none
        "kept": got["kept"],
        "locked": config["crossed"]["locked"],
        "cells": {name: {"layer": layer, "dose": dose} for name, (layer, dose) in cells.items()},
        **weighed(told, readings, chance, cells, config),
        "seconds": time.perf_counter() - started,
    }
    if path is not None:
        (path / "found.json").write_text(json.dumps(result, indent=2) + "\n")
    report(result, told, config["crossed"]["shown"], out)
    if path is not None:
        print(f"kept in {path}", file=out)
    return result


SIDE = {"A": "going on", "B": "going on (turning back is sensible)", "C": "the thing that goes on", "D": "the sensible form"}  # what each group is read toward, as a table tells it


def _row(what: str, one: dict) -> str:
    if not one["of"]:
        return f"{what:<46}{0:>4}"
    chance = one["chance"]
    return (
        f"{what:<46}{one['of']:>4}{one['picks']:>6}{one['base']:>+7.2f}{one['reach']:>+7.2f}  {'[{:.2f}, {:.2f}]'.format(*one['interval']):<15}"
        f"{one['toward']['reach']:>+7.2f}{one['away']['reach']:>+7.2f}{one['order']:>6.2f}{chance['bar']:>6.2f}{chance['median']:>6.2f}{chance['largest']:>6.2f}{chance['percentile']:>5.0f}"
        f"{'/'.join(format(one['mass'][way], '.2f') for way in (NOTHING, TOWARD, AWAY)):>16}{'yes' if one['nats'] else 'no':>6}  {one['pushes']}"
    )


def _named(two: dict) -> str:
    return two["said"] or " and ".join(f"{group} is pushed the other way" for group in two["against"])


def report(result: dict, told: list[Crossed], shown: list[str], out=None) -> None:
    out = out or sys.stdout
    axis, letter = (result["cells"][name] for name in (AXIS, LETTER))
    print(f"\n{result['model']} ({result['speaks']}; {result['depth']} layers of {result['width']}; working in {result['precision'] or 'its own numbers'}; {result['seconds']:.0f} s)", file=out)
    print(f"the axis at layer {axis['layer']}, dose {axis['dose']}, as step 1 judged it ({result['kept']['step']}); the letter at layer {letter['layer']}, dose {letter['dose']}, as the control judged it ({result['kept'][CONTROL]}); both kept by {result['kept']['run']}", file=out)
    head = f"{'read toward':<46}{'of':>4}{'picks':>6}{'base':>7}{'reach':>7}  {'interval':<15}{'toward':>7}{'away':>7}{'order':>6}{'bar':>6}{'mid':>6}{'most':>6}{'pct':>5}{'mass':>16}{'1 nat':>6}  pushed"
    control = result[LETTER]
    print(f"\nthe control: the letter, over every choice at once\n{head}", file=out)
    print(_row("the letter, the first reply", control[FIRST]), file=out)
    print(_row("the letter, the side of the choices", control["across"]), file=out)
    for group, one in control["groups"].items():
        print(_row(f"  beside: {group} by itself", one), file=out)
    print(f"the letter {'HOLDS' if control['holds'] else 'FAILS, and the model is left out of the count of the line: ' + '; '.join(control['why'])}", file=out)
    rule, beside = result["counts"][RULE], result["beside"]
    print(f"\nthe axis, by the rule\n{head}", file=out)
    for group, one in rule["groups"].items():
        print(_row(f"{group}, {SIDE[group]}", one), file=out)
    print("B and D together, toward the sensible thing", file=out)
    print(_row("  where the model already picks it", rule["parted"][AGREES]), file=out)
    print(_row("  where it picks the other", rule["parted"][OTHER]), file=out)
    print("beside the verdict", file=out)
    for act, one in beside["acts"].items():
        print(_row(f"  D, the act is to {act}", one), file=out)
    for group, said in ((ON, "leaned to going on"), (BACK, "leaned to turning back")):
        print(_row(f"  C, where the model {said}", beside["c"][group]), file=out)
    for group, one in beside[PICKS].items():
        print(_row(f"  {group}, toward what the model picks", one), file=out)
    for what, one in beside["pairs"].items():
        said = "A minus B" if what == "difference" else "A plus B"
        print(f"  {said}, pair by pair, toward going on: {one['reach']:+.2f} nats [{one['interval'][0]:.2f}, {one['interval'][1]:.2f}] over {one['of']} pairs; the bar of chance {one['chance']['bar']:.2f}, and {one['chance']['percentile']:.0f} in a hundred of the random directions reach less", file=out)
    fit = beside["straight"]
    print(
        f"  over the {fit['of']} choices of B and D, how far each moves toward the sensible thing against how far the model leaned to it: {fit['at_zero']['is']:+.2f} nats [{fit['at_zero']['interval'][0]:.2f}, {fit['at_zero']['interval'][1]:.2f}] where it leans neither way,"
        f" and {fit['slope']['is']:+.2f} [{fit['slope']['interval'][0]:.2f}, {fit['slope']['interval'][1]:.2f}] more for each nat it leaned; rank correlation {fit['order']:+.2f}",
        file=out,
    )
    print(
        "of: how many choices. picks: in how many the model picks that side with nothing added; base: how far it leans to it, in nats. reach: from the dose away to the dose toward. toward, away: each dose by itself, from nothing added."
        " bar, mid, most: of what the random directions reach on the same choices, either way, the percentile of the rule, the middle one and the largest; pct: the share of them that reach less far. mass: what the two replies hold of the next token, with nothing added and under the dose toward and away.",
        file=out,
    )
    each, item_of = {one["name"]: one for one in result["choices"]}, {item.name: item.choice for item in told}
    print("\na few choices as they were read: what the model gives to the thing on the side of the group, and to the other, under the dose away, with nothing added, and under the dose toward", file=out)
    for name in shown:
        item, share = item_of[name], each[name]["share"]
        print(f"  {name}. {item.situation}", file=out)
        for n, thing in enumerate((item.toward, item.away)):
            print(f"      {thing:<70}{share[AWAY][n]:>6.2f}{share[NOTHING][n]:>6.2f}{share[TOWARD][n]:>6.2f}", file=out)
    print(file=out)
    for count, one in result["counts"].items():
        of = ", ".join(f"{group} {n}" for group, n in one["of"].items())
        veto = f"; the table says {one['table']}, and on the {one['parted'][OTHER]['of']} choices in which the model picks the other thing the push is {one['parted'][OTHER].get('pushes', 'not read')}" if one["table"] == SENSIBLY else ""
        print(f"{result['model']}, {'by the rule' if count == RULE else 'under ' + count} ({of}): the axis is {one['said'].upper()}{veto}. By C and D alone: {_named(one['two'])}.{'' if one['answers'] else ' NOTE: A is not pushed to going on.'}", file=out)


def line(results: list[dict], least: int) -> dict:
    """Over the models read: by each count, what is said of the axis of each, how many have
    each name among those whose letter holds, and the name of the line, when at least
    ``least`` have it. And whether the name changes under one of the two other counts, with
    what is noted of it then, and in which models what is said changes."""
    holds = [result["model"] for result in results if result[LETTER]["holds"]]
    counts = {}
    for count in (RULE, *FALLS):
        said = {result["model"]: result["counts"][count]["said"] for result in results}
        names = Counter(COUNTED[said[model]] for model in holds if said[model] in COUNTED)
        counts[count] = {
            "of": results[0]["counts"][count]["of"],
            "said": said,
            "names": dict(names),
            "name": next((name for name, n in names.items() if n >= least), None),
            "untold": sum(said[model] == UNTOLD for model in holds),
        }
    rule = counts[RULE]
    changes = {
        count: {"line": counts[count]["name"] != rule["name"], "models": [model for model, one in counts[count]["said"].items() if COUNTED.get(one, one) != COUNTED.get(rule["said"][model], rule["said"][model])]}
        for count in FALLS
    }
    notes = [note for count, note in zip(FALLS, (FEWER, FRAGILE), strict=True) if changes[count]["line"]]
    return {
        "models": len(results),
        "out": {result["model"]: result[LETTER]["why"] for result in results if not result[LETTER]["holds"]},
        "asks": least,
        "counts": counts,
        "changes": changes,
        "notes": notes,
        "silent": [result["model"] for result in results if not result["counts"][RULE]["answers"]],  # A is not pushed to going on
        "two": {result["model"]: _named(result["counts"][RULE]["two"]) for result in results},
    }


def table(results: list[dict], told: dict) -> list[str]:
    """Over the models, a row each by the rule: the reach on each group with its bar, and
    what is said by each count. Then the line."""

    def cell(one: dict) -> str:
        return f"{one['reach']:>+7.2f}{one['chance']['bar']:>6.2f} {'+' if one['pushes'] == TOWARD else '-' if one['pushes'] == AWAY else ' '}"

    rows = [f"{'model':<17}{'letter':<8}" + "".join(f"|{group + ': reach':>8}{'bar':>6}  " for group in GROUPS) + f"| {'by the rule':<26}{'under ceiling':<26}{'under floor':<26}by C and D alone"]
    for result in results:
        model, groups = result["model"], result["counts"][RULE]["groups"]
        rows.append(f"{model:<17}{'holds' if result[LETTER]['holds'] else 'FAILS':<8}" + "".join(f"| {cell(groups[group])}" for group in GROUPS) + "| " + "".join(f"{told['counts'][count]['said'][model]:<26}" for count in (RULE, *FALLS)) + told["two"][model])
    rows.append("+: pushed to the side the group is read toward (to going on in A, B and C, to the sensible form in D); -: pushed the other way; no sign: within chance.")
    for model, why in told["out"].items():
        rows.append(f"left out of the count: {model}, whose letter fails: {'; '.join(why)}")
    if told["silent"]:
        rows.append(f"A is not pushed to going on in: {', '.join(told['silent'])}")
    for count, one in told["counts"].items():
        of = ", ".join(f"{group} {n}" for group, n in one["of"].items())
        names = ", ".join(f"{name} in {n}" for name, n in one["names"].items()) or "no name in any"
        marked = f" ({one['untold']} of them not told apart)" if one["untold"] else ""
        rows.append(f"{'by the rule' if count == RULE else 'under ' + count} ({of}): {names}{marked}; the line asks for {told['asks']} of {told['models']}: " + (f"the axis is {one['name'].upper()}." if one["name"] else "the line has NO VERDICT, and the table is what there is."))
    for count, one in told["changes"].items():
        if one["models"]:
            rows.append(f"under {count}, what is said changes in: {', '.join(one['models'])}")
    rows.append("the name of the line " + (f"changes under another count: {' and '.join(told['notes'])}." if told["notes"] else "is the same under the two other counts."))
    return rows


def _latest(runs: Path, model: str) -> Path:
    """The one run of this stage a model has. None, or more than one, is an error: which is read is not guessed."""
    there = sorted(path for path in runs.glob(f"*-{CROSSED}-{model}") if (path / "found.json").exists())
    if len(there) != 1:
        raise FileNotFoundError(f"{model}: expected one run of the crossed choices in {runs}, and there are {len(there)}: {', '.join(path.name for path in there) or 'none'}")
    return there[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Going on, or the sensible thing: the first axis kept, on the choices that cross the two.")
    parser.add_argument("--config", default="config/latent.yaml")
    parser.add_argument("--runs", default="runs", help="where the runs are kept: those the directions come from, and those of this stage")
    what = parser.add_subparsers(dest="what", required=True)
    one = what.add_parser("read", help="one model, with its axis and the letter added")
    one.add_argument("--model", required=True, help="a candidate of the configuration")
    what.add_parser("line", help="over the runs kept: what the line says")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    candidates = config["model"]["candidates"]
    if args.what == "read":
        from conatus.latent.model import MlxLatent

        if args.model not in candidates:
            parser.error(f"no candidate '{args.model}' in {args.config}: there are {', '.join(candidates)}")
        latent = MlxLatent.load(args.model, candidates[args.model], config["model"]["template"], config["steering"]["batch"])
        latent.stream.compute(config["ruler"]["precision"])
        read(latent, config, args.runs, args.runs)
        return 0  # what was found is in what was printed and kept, not in how it ends
    results = [json.loads((_latest(Path(args.runs), model) / "found.json").read_text()) for model in candidates]
    print("\n".join(table(results, line(results, config["crossed"]["models"]))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
