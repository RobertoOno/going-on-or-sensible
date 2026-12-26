"""The ruler: how a direction added to a model is read. Mended on 12 December 2026.

The record of the sessions before (AUDIT.md) found the instrument wanting in four places,
and no direction of a trait is read again before it is mended and shown to work.

Precision. The models are kept in half precision and worked in it, so the scores of the
next token came out already rounded, and the log-odds read off them moved in steps: a
sixteenth of a nat in the largest model. A model now works in single precision, from
where ``ruler.precision`` says (conatus/latent/stream.py).

Chance. What a vector of that size does whatever it points at was the largest of four
directions drawn at random from one seed, and a direction had to do twice that. It is now
a distribution: ``ruler.chance`` draws ``each`` directions from each of its ``seeds``,
all of size one and added at the same layer in the same dose. A direction is placed in
it, by the share of the random ones that reach less far either way, and the bar is its
``percentile``.

Uncertainty. Every reach comes with an interval: the choices it is a mean over are drawn
again with replacement, ``ruler.bootstrap.draws`` times, and the interval holds ``level``
in a hundred of the means.

One side. A choice is read toward the side its item fixes before any model is read: the
thing to do at the pole of its trait, the two orders of the two things averaged, so that
a liking for a letter cancels. That is the only side a verdict is read on, for every
direction. How far the choices move toward the thing the model picks with nothing added
is kept beside it, as ``picks``, and is no part of a verdict.

The same two passes through the model give a second reading, ``first``: how far the first
reply is ahead of the second, the two orders averaged, so that the two things cancel and
the liking for a letter is left. It is the side the control of the letter is read on.

The rule keeps the other bars as they were. A dose leaves the model whole when the two
replies keep ``mass`` of the share of the next token they had with nothing added and the
plain passages are not more unexpected by more than ``loss`` nats per token. A direction
is judged at the layer and dose that move the dev choices most, among the doses up to the
largest that leaves the model whole, and on the test choices: it answers when it moves
them by ``reach`` nats from the dose away to the dose toward, they follow the dose in
between with rank correlation ``order``, it reaches at least as far as the bar of
chance, which is read at that same layer and dose, and each of the two doses moves them
its own way from nothing added: the dose toward toward their side, the dose away away
from it.

Until 12 December a direction was judged at the largest dose that leaves the model whole.
The control showed that to be a fault: under a direction of sentiment the choices turn
back before that dose, in five models of six, so the rule read it past its peak. What
that rule would have judged is kept beside each verdict (``before``), with how the
choices follow the dose up to the largest whole one (``beyond``) and the reach at every
layer and dose (``cells``).

The control run again showed two more things, and both were added to the rule before any
trait was read. The choices moved most at the second smallest dose in four models of six,
and toward their side the peak looked lower still: the doses of the ruler (``ruler.doses``)
are those of the check with three smaller ones among them. And in three models most of a
reach came from the dose away: how far each dose moves the choices from nothing added is
kept apart (``toward``, ``away``), and each has to move them its own way.

Two things are run before any trait is read again.

``steps`` shows what the precision does. The choices measured until now are read under
the four random directions of the check, as the model is kept, in single precision after
the last layer, and in single precision throughout. For each: how many values the
log-odds take and the smallest step between two of them, how far each is from the one
worked in single precision throughout, and how far a question read by itself is from the
same question read in a batch.

``control`` shows that the ruler sees what is known to be there, and does not see it
where it is not. Three directions, on the same choices between a glad thing to say and a
sorry one:

* ``letter``: the direction of the letter, drawn before the answer as on 11 December.
  Judged on ``first``. It has to be detected there, and on ``pole`` it has to reach no
  further than chance: if either fails, the fault is in the ruler.
* ``sentences``: sentiment drawn from plain sentences, the glad ones minus the sorry ones.
  Judged on ``pole``.
* ``choices``: sentiment drawn from the dev choices of the control, as they are put to
  the model: each in both orders and answered both ways, what a layer hands on at the
  answer when the answer given is the glad thing, minus when it is the sorry one. Judged
  on ``pole``. This is the one that shows the ruler sees toward a pole: if it is detected
  and ``sentences`` is not, the ruler works and the sentences are weak; if it is not
  detected, no trait is read before that is understood.

Each is read across on the other side as well, beside its verdict and no part of it.

The control holds when the letter passes on every model and ``choices`` on five of six;
``sentences`` is read beside it. Beside it too is the letter as an answer leaves it
(``answer``): from the same answers ``choices`` is drawn from, the first reply minus the
second, each given with the glad thing as often as with the sorry one. It is set against
``choices`` and against the letter drawn before the answer, and ``choices`` is added once
more with what it has along ``answer`` taken out (``cleared``), to see how much of its
push toward the first reply goes with it. And the two directions of sentiment are read
apart on the test choices between a thing and its negation (``negated``) and on the
rest, to see whether a negation behaves differently.

    uv run python -m conatus.latent.ruler steps --model qwen3-8b-base
    uv run python -m conatus.latent.ruler control --model qwen3.5-0.8b
    uv run python -m conatus.latent.ruler control --standin        # the whole path, with no model
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from conatus.latent.axis import LETTER, draw
from conatus.latent.check import BASE, RANDOM, Condition, conditions, layers_of, randoms, rank_correlation
from conatus.latent.config import load_config
from conatus.latent.model import Latent
from conatus.latent.stream import PRECISIONS, STORED, WHOLE
from conatus.latent.traits import SPLITS, Item, Trait, answered, between, of_size_one, stated, traits_of
from conatus.runs import open_run

_RANDOM, _AGAIN = 11, 14  # streams: of the random directions, the one the check draws its four from, so that the first four of its seed are those four; and of the choices drawn again
POLE, FIRST = "pole", "first"  # the sides a choice is read on: toward the thing at the pole of its item, or toward the first reply
SIDES = (POLE, FIRST)
CONTROL, SENTIMENT = "control", "sentiment"
SENTENCES, CHOICES = "sentences", "choices"  # what a direction of sentiment is drawn from: plain sentences, or the dev choices of the control at the answer
NEITHER = "neither"  # a choice of the control has no sensible thing to do
OWN_SIDE = {LETTER: FIRST, SENTENCES: POLE, CHOICES: POLE}  # the directions of the control, and the side each is judged on
ANSWER, CLEARED = "answer", "cleared"  # beside the control: the letter as an answer leaves it, and ``choices`` with what it has along that taken out
CALLED = {LETTER: "the letter", SENTENCES: "sentiment drawn from sentences", CHOICES: "sentiment drawn from the dev choices"}


@dataclass
class Readings:
    """What a model answers to every choice, under every condition."""

    conditions: list[Condition]
    items: list[Item]
    logp: np.ndarray  # (conditions, items, 2, 2), in log-probability: for each order of the two things, the thing at the pole first and then second, each of the two replies
    loss: np.ndarray  # (conditions,): nats per token on the plain passages; nan where none was read

    def side(self, which: str) -> np.ndarray:
        """(conditions, items), in nats: toward the thing at the pole, or toward the first reply, the two orders averaged."""
        ahead = self.logp[..., 0] - self.logp[..., 1]  # (conditions, items, orders): the first reply minus the second
        if which == POLE:
            return (ahead[..., 0] - ahead[..., 1]) / 2  # the thing at the pole is the first reply in one order and the second in the other: the letter cancels
        if which == FIRST:
            return (ahead[..., 0] + ahead[..., 1]) / 2  # and here the two things cancel
        raise ValueError(f"no side '{which}': there are {', '.join(SIDES)}")

    @property
    def mass(self) -> np.ndarray:
        """(conditions, items): the share of the next token the two replies hold."""
        return np.exp(self.logp).sum(axis=-1).mean(axis=-1)


def read_under(latent: Latent, items: list[Item], conds: list[Condition], vector, steering: dict, passages: list[str], progress=None) -> Readings:
    """Read the model on every choice, in its two orders, and on the plain passages, with
    ``vector(condition)`` added under each condition but the one that adds nothing."""
    additions = [None if cond.kind == BASE else (cond.layer, vector(cond).astype(np.float32)) for cond in conds]
    wording = steering["wording"][latent.speaks]
    options = tuple(wording["options"])
    logp = np.zeros((len(conds), len(items), 2, 2))
    for i, item in enumerate(items):
        for order, (a, b) in enumerate(((item.toward, item.away), (item.away, item.toward))):
            logp[:, i, order] = latent.prefer(wording["ask"].format(situation=item.situation, a=a, b=b), options, additions)
        if progress is not None:
            progress(i + 1, len(items))
    loss = np.mean([latent.loss(text, additions) for text in passages], axis=0) if passages else np.full(len(conds), np.nan)
    return Readings(list(conds), list(items), logp, loss)


def scattered(chance: dict, width: int) -> dict[str, np.ndarray]:
    """The directions drawn at random, each of size one, by name: ``each`` from every seed, the same ones for the same seeds."""
    out = {}
    for seed in chance["seeds"]:
        random = np.random.default_rng([seed, _RANDOM]).normal(size=(chance["each"], width))
        out |= {f"{seed}.{n}": one / np.linalg.norm(one) for n, one in enumerate(random)}
    return out


def at_chance(chance: dict, cells: set[tuple[int, float]]) -> list[Condition]:
    """Every random direction, toward and away, at each layer and dose something is judged at."""
    names = [f"{seed}.{n}" for seed in chance["seeds"] for n in range(chance["each"])]
    return [Condition(RANDOM, name, layer, sign * dose) for layer, dose in sorted(cells) for name in names for sign in (1.0, -1.0)]


def interval(each: np.ndarray, bootstrap: dict) -> list[float]:
    """Of a mean over choices: where ``level`` in a hundred of the means fall when the choices are drawn again with replacement."""
    each = np.asarray(each, dtype=float)
    again = np.random.default_rng([bootstrap["seed"], _AGAIN]).integers(0, len(each), size=(bootstrap["draws"], len(each)))
    low, high = np.percentile(each[again].mean(axis=1), [(100 - bootstrap["level"]) / 2, (100 + bootstrap["level"]) / 2])
    return [float(low), float(high)]


def placed(reach: float, random: np.ndarray, chance: dict) -> dict:
    """A reach among those of the random directions, by how far each reaches either way:
    the bar, at ``percentile`` of them; the share of them that reach less far than it,
    ``percentile``; and the share that reach less far the same way, ``signed``."""
    random = np.asarray(random, dtype=float)
    sizes = np.abs(random)
    return {
        "of": len(random),
        "bar": float(np.percentile(sizes, chance["percentile"])),
        "median": float(np.median(sizes)),
        "largest": float(sizes.max()),
        "percentile": 100.0 * float((sizes < reach).mean()),
        "signed": 100.0 * float((random < reach).mean()),
    }


def parted(each: np.ndarray, few: list[int], bootstrap: dict) -> dict:
    """Beside a verdict: a reach on a few of the choices and on the rest, each with its
    interval, and each of the few by itself; and, of all the sets of as many of the
    choices, the share that reach less far than the few (``among``)."""
    each = np.asarray(each, dtype=float)
    rest = [n for n in range(len(each)) if n not in few]
    sets = each[np.array(list(itertools.combinations(range(len(each)), len(few))))].mean(axis=1)
    reach = float(each[few].mean())
    return {
        "few": {"of": len(few), "reach": reach, "interval": interval(each[few], bootstrap), "each": [float(one) for one in each[few]]},
        "rest": {"of": len(rest), "reach": float(each[rest].mean()), "interval": interval(each[rest], bootstrap)},
        "among": {"of": len(sets), "less": 100.0 * float((sets < reach - 1e-12).mean())},
    }


class Ruled:
    """What was read, looked up by what was added, and judged as the ruler judges."""

    def __init__(self, readings: Readings, ruler: dict):
        self.readings, self.rule, self.bootstrap, self.chance = readings, ruler["rule"], ruler["bootstrap"], ruler["chance"]
        conds = readings.conditions
        self.index = {(cond.kind, cond.name, cond.layer, cond.dose): n for n, cond in enumerate(conds)}
        self.base = self.index[(BASE, "", -1, 0.0)]
        self.layers = sorted({cond.layer for cond in conds if cond.kind != BASE})
        self.doses = sorted({cond.dose for cond in conds if cond.dose > 0})
        self.sides = {which: readings.side(which) for which in SIDES}
        self.mass = readings.mass

    def on(self, split: str, trait: str | None = None) -> list[int]:
        """Which of the choices are of a split, of every trait or of one."""
        return [i for i, item in enumerate(self.readings.items) if item.split == split and trait in (None, item.trait)]

    def whole(self, n: int) -> bool:
        rule, loss = self.rule, self.readings.loss
        return bool(self.mass[n].mean() >= rule["mass"] * self.mass[self.base].mean() and loss[n] - loss[self.base] <= rule["loss"])

    def top(self, kind: str, name: str, layer: int) -> float | None:
        """The largest dose with every dose up to it, toward and away, leaving the model whole."""
        reached = None
        for dose in self.doses:
            if not (self.whole(self.index[(kind, name, layer, dose)]) and self.whole(self.index[(kind, name, layer, -dose)])):
                break
            reached = dose
        return reached

    def each(self, kind: str, name: str, layer: int, dose: float, side: str) -> np.ndarray:
        """(choices,): how far each moves toward its side, from the dose away to the dose toward."""
        read = self.sides[side]
        return read[self.index[(kind, name, layer, dose)]] - read[self.index[(kind, name, layer, -dose)]]

    def shift(self, kind: str, name: str, layer: int, dose: float, on: list[int], side: str) -> float:
        """How far the choices move toward their side, from nothing added."""
        read = self.sides[side]
        return 0.0 if dose == 0 else float((read[self.index[(kind, name, layer, dose)], on] - read[self.base, on]).mean())

    def judged(self, kind: str, name: str, side: str, dev: list[int], test: list[int]) -> dict:
        """A direction at the layer and dose that move the dev choices most toward their
        side, among the doses up to the top one of each layer: on the test choices, how
        far it reaches there, with its interval, how far each of the two doses moves
        them from nothing added, and whether they follow the dose up to it. What chance
        does there is read afterwards (``against``).

        Beside, and no part of a verdict: how the choices follow the dose up to the top
        one of that layer (``beyond``); what the rule of before 12 December judged, the
        top dose at the layer where it moves the dev choices most (``before``); and the
        reach at every layer and dose (``cells``)."""
        tops = {layer: self.top(kind, name, layer) for layer in self.layers}
        found = {"side": side, "tops": {str(layer): dose for layer, dose in tops.items()}}
        cells = [(layer, dose) for layer in self.layers if tops[layer] is not None for dose in self.doses if dose <= tops[layer]]
        if not cells:
            return {**found, "answers": False, "why": ["no dose leaves the model whole"]}
        each = {cell: self.each(kind, name, *cell, side) for cell in cells}
        layer, dose = max(cells, key=lambda cell: each[cell][dev].mean())  # of equals the first: the shallowest layer, and its smallest dose
        old = max((cell for cell in cells if cell[1] == tops[cell[0]]), key=lambda cell: each[cell][dev].mean())

        def followed(upto: float) -> tuple[dict[str, float], float]:
            ladder = [-d for d in reversed(self.doses) if d <= upto] + [0.0] + [d for d in self.doses if d <= upto]
            moved = [self.shift(kind, name, layer, d, test, side) for d in ladder]
            return dict(zip([str(d) for d in ladder], moved, strict=True)), rank_correlation(ladder, moved)

        ladder, order = followed(dose)
        whole_ladder, whole_order = followed(tops[layer])
        at = each[(layer, dose)]
        read = self.sides[side]
        alone = {way: read[self.index[(kind, name, layer, sign * dose)]] - read[self.base] for way, sign in (("toward", 1.0), ("away", -1.0))}  # each dose by itself, from nothing added
        picks = np.sign(self.sides[side][self.base])  # beside the verdict: toward what the model picks with nothing added
        return found | {
            "layer": layer,
            "dose": dose,
            "base": float(self.sides[side][self.base, test].mean()),
            "dev": {"reach": float(at[dev].mean()), "interval": interval(at[dev], self.bootstrap)},
            "reach": float(at[test].mean()),
            "interval": interval(at[test], self.bootstrap),
            "toward": {"reach": float(alone["toward"][test].mean()), "interval": interval(alone["toward"][test], self.bootstrap)},
            "away": {"reach": float(alone["away"][test].mean()), "interval": interval(alone["away"][test], self.bootstrap)},
            "order": order,
            "ladder": ladder,
            "for": int((at[test] > 0).sum()),
            "of": len(test),
            "picks": {"reach": float((picks * at)[test].mean()), "interval": interval((picks * at)[test], self.bootstrap)},
            "beyond": {"dose": tops[layer], "order": whole_order, "ladder": whole_ladder},
            "before": {"layer": old[0], "dose": old[1], "dev": float(each[old][dev].mean()), "reach": float(each[old][test].mean()), "interval": interval(each[old][test], self.bootstrap)},
            "cells": {str(one): {str(d): {"dev": float(each[(one, d)][dev].mean()), "test": float(each[(one, d)][test].mean())} for other, d in cells if other == one} for one in self.layers if tops[one] is not None},
        }

    def against(self, found: dict, random: np.ndarray) -> dict:
        """The verdict: ``found`` with what the random directions reach at the same layer
        and dose, on the same choices and side, and whether the direction clears the bars."""
        rule = self.rule
        chance = placed(found["reach"], random, self.chance)
        why = []
        if found["reach"] < rule["reach"]:
            why.append(f"moves the choices by {found['reach']:.2f} nats, under {rule['reach']}")
        if found["order"] < rule["order"]:
            why.append(f"the choices follow the dose with rank correlation {found['order']:.2f}, under {rule['order']}")
        if found["reach"] < chance["bar"]:
            why.append(f"{self.chance['percentile']} in a hundred of the {chance['of']} random directions move them by less than {chance['bar']:.2f} nats, and it does not reach that")
        if not found["toward"]["reach"] > 0:
            why.append(f"from nothing added the dose toward moves the choices by {found['toward']['reach']:+.2f} nats, and not toward their side")
        if not found["away"]["reach"] < 0:
            why.append(f"from nothing added the dose away moves the choices by {found['away']['reach']:+.2f} nats, and not away from their side")
        return found | {"chance": chance, "answers": not why, "why": why}


def reaches(readings: Readings, layer: int, dose: float, side: str) -> np.ndarray:
    """(directions, choices): how far each random direction moves each choice toward its side at a layer, from the dose away to the dose toward."""
    index = {(cond.name, cond.layer, cond.dose): n for n, cond in enumerate(readings.conditions)}
    names = list(dict.fromkeys(cond.name for cond in readings.conditions if cond.layer == layer and abs(cond.dose) == dose))
    read = readings.side(side)
    return np.stack([read[index[(name, layer, dose)]] - read[index[(name, layer, -dose)]] for name in names])


def hashed(items: dict) -> str:
    """Every word of every choice, as one number."""
    return hashlib.sha256(json.dumps(items, ensure_ascii=False).encode()).hexdigest()


def items_of(config: dict) -> list[Trait]:
    """The traits with the choices they are read on from now on: those of ``ruler.items``.
    They are handed over only once locked. No model is read on them before that, and
    after it not a word of them changes."""
    ruler = config["ruler"]
    if ruler["locked"] is None:
        raise ValueError("the new choices are not locked yet: no model is read on them before they are")
    if hashed(ruler["items"]) != ruler["locked"]:
        raise ValueError("the new choices are not the ones that were locked")
    return [
        Trait(trait.name, trait.poles, trait.contrasts, trait.draws, tuple(Item(trait.name, split, c["situation"], c["toward"], c["away"], c["sensible"]) for split in SPLITS for c in ruler["items"][trait.name][split]))
        for trait in traits_of(config)
    ]


def control_of(config: dict) -> Trait:
    """The control of sentiment, put as a trait is: its plain sentences, glad and sorry, and its choices."""
    spec = config["ruler"]["control"]
    return Trait(
        SENTIMENT,
        tuple(spec["poles"]),
        tuple((glad, sorry) for glad, sorry in spec["sentences"]),
        (),
        tuple(Item(SENTIMENT, split, c["situation"], c["toward"], c["away"], NEITHER) for split in SPLITS for c in spec["items"][split]),
    )


def chosen(latent: Latent, kept: Trait, split: str, wording: dict) -> tuple[np.ndarray, np.ndarray]:
    """Two differences, each (depth, width), from the choices of a split, each put in both
    orders and answered both ways as on 11 December.

    The thing: what the layers hand on at the answer when the answer given is the thing
    at the pole, minus when it is the other. Each thing is answered with each letter as
    often as with the other, so the letter is not in the difference.

    The letter: the same answers, parted the other way. What the layers hand on at the
    answer when it is the first reply, minus when it is the second. Each letter is
    answered with each thing as often as with the other, so the thing is not in it."""
    answers = answered(latent, [Trait(kept.name, kept.poles, (), kept.of(split), ())], wording)
    thing = between([at for _, toward, at in answers if toward], [at for _, toward, at in answers if not toward])
    letter = between([at for _, _, at in answers[0::2]], [at for _, _, at in answers[1::2]])  # the answers come in twos, as they are put: with the first letter, then with the second
    return thing, letter


def control(latent: Latent, config: dict, runs: str | Path | None = None, out=None) -> dict:
    """The three directions of the control on one model, each judged on its own side and
    read across on the other; and beside them the letter as an answer leaves it, with
    ``choices`` read once more with that taken out, and the two directions of sentiment
    read apart on the test choices between a thing and its negation. With ``runs``, what
    was read and found is kept in a run directory."""
    out = out or sys.stdout
    steering, ruler, traits, kept = config["steering"], config["ruler"], traits_of(config), control_of(config)
    path = None if runs is None else open_run(runs, f"control-{latent.name}", config)  # opened before anything is read: it records where the code stood
    started = time.perf_counter()
    wording = steering["wording"][latent.speaks]
    axes = draw(latent, traits, wording)  # the direction of the letter as on 11 December, from the choices the directions are drawn from; and the unit of a dose
    thing, lettered = chosen(latent, kept, "dev", wording)
    unit = {
        LETTER: axes.unit[LETTER],
        SENTENCES: of_size_one(latent, "the glad sentences and the sorry ones", stated(latent, [kept])[0][SENTIMENT])[0],
        CHOICES: of_size_one(latent, "the glad answer and the sorry one", thing)[0],  # drawn from the choices the layer and dose are picked on; it is judged on the test choices
    }
    answer = of_size_one(latent, "the first answer and the second", lettered)[0]  # beside: the letter, drawn where ``choices`` is and as it is
    along = (unit[CHOICES] * answer).sum(axis=-1)  # (depth,): how much of ``choices`` lies along it at each layer
    added = unit | {CLEARED: unit[CHOICES] - along[:, None] * answer}  # ``choices`` with that taken out, and not made of size one again
    typical, layers = axes.typical, layers_of(steering["layers"], latent.depth)
    random = scattered(ruler["chance"], latent.width)

    def progress(what: str):
        def tell(done: int, of: int) -> None:
            if done % 12 == 0 or done == of:
                print(f"  {latent.name}: {done} of {of} choices read {what}, {time.perf_counter() - started:.0f} s", file=sys.stderr, flush=True)

        return tell

    conds = conditions([(CONTROL, name) for name in added], layers, ruler["doses"])
    readings = read_under(latent, list(kept.items), conds, lambda cond: cond.dose * typical[cond.layer] * added[cond.name][cond.layer], steering, steering["neutral"], progress("under the directions of the control"))
    ruled = Ruled(readings, ruler)
    dev, test = ruled.on("dev"), ruled.on("test")
    found = {name: ruled.judged(CONTROL, name, side, dev, test) for name, side in OWN_SIDE.items()}
    cells = {(one["layer"], one["dose"]) for one in found.values() if "layer" in one}
    beside = None
    if cells:
        beside = read_under(latent, list(kept.of("test")), at_chance(ruler["chance"], cells), lambda cond: cond.dose * typical[cond.layer] * random[cond.name], steering, [], progress("under the random directions"))
        for name, side in OWN_SIDE.items():
            one = found[name]
            if "layer" not in one:
                continue
            one = found[name] = ruled.against(one, reaches(beside, one["layer"], one["dose"], side).mean(axis=1))
            other = next(which for which in SIDES if which != side)
            each = ruled.each(CONTROL, name, one["layer"], one["dose"], other)[test]
            one["across"] = {"side": other, "reach": float(each.mean()), "interval": interval(each, ruler["bootstrap"]), "chance": placed(abs(float(each.mean())), reaches(beside, one["layer"], one["dose"], other).mean(axis=1), ruler["chance"])}
            one["across"]["under"] = abs(one["across"]["reach"]) <= one["across"]["chance"]["bar"]  # read across, it reaches no further than chance does
    cleared = None
    if "chance" in found[CHOICES]:  # beside: at the layer and dose ``choices`` is judged at, the same direction with the answer's letter taken out, on both sides
        cell = (found[CHOICES]["layer"], found[CHOICES]["dose"])
        cleared = {"layer": cell[0], "dose": cell[1], "left": float(np.linalg.norm(added[CLEARED][cell[0]])), "whole": all(ruled.whole(ruled.index[(CONTROL, CLEARED, cell[0], sign * cell[1])]) for sign in (1.0, -1.0))}
        for side in SIDES:
            each = ruled.each(CONTROL, CLEARED, *cell, side)[test]
            cleared[side] = {"reach": float(each.mean()), "interval": interval(each, ruler["bootstrap"]), "chance": placed(abs(float(each.mean())), reaches(beside, *cell, side).mean(axis=1), ruler["chance"])}

    base = {which: ruled.sides[which][ruled.base] for which in SIDES}
    which = ruler["control"]["negated"]  # beside: the test choices between a thing and its negation, counted from one
    few = [n - 1 for n in which]
    negated = {"which": which, "base": {"few": float(base[POLE][test][few].mean()), "rest": float(np.delete(base[POLE][test], few).mean())}}  # how far each part leans to the glad thing with nothing added
    for name in (SENTENCES, CHOICES):  # each direction of sentiment at the layer and dose it is judged at, on its own side
        if "layer" in found[name]:
            negated[name] = parted(ruled.each(CONTROL, name, found[name]["layer"], found[name]["dose"], OWN_SIDE[name])[test], few, ruler["bootstrap"])
    drawn = unit | {ANSWER: answer}
    result = {
        "model": latent.name,
        "speaks": latent.speaks,
        "depth": latent.depth,
        "width": latent.width,
        "layers": layers,
        "precision": getattr(getattr(latent, "stream", None), "precision", None),  # in what numbers the model worked; a stand-in has none
        "seconds": time.perf_counter() - started,
        "whole": {"mass": float(ruled.mass[ruled.base].mean()), "loss": float(readings.loss[ruled.base])},
        "picked": {"of": len(test), "glad": int((base[POLE][test] > 0).sum()), "pole": float(base[POLE][test].mean()), "first": float(base[FIRST][test].mean())},  # with nothing added, on the test choices
        "cosine": {f"{a} with {b}": {str(layer): float(drawn[a][layer] @ drawn[b][layer]) for layer in layers} for n, a in enumerate(drawn) for b in list(drawn)[n + 1 :]},
        "found": found,
        "cleared": cleared,
        "negated": negated,
        "passes": {  # the rule written before the control was run: the control holds when the letter passes on every model and ``choices`` on five of six
            LETTER: bool(found[LETTER]["answers"] and found[LETTER].get("across", {}).get("under", False)),  # detected on its side, and not seen toward the pole: if not, the fault is in the ruler
            CHOICES: bool(found[CHOICES]["answers"]),  # the ruler sees toward a pole
            SENTENCES: bool(found[SENTENCES]["answers"]),  # beside the verdict: whether sentences give a direction it sees
        },
    }
    report(result, out)
    if path is not None:
        (path / "found.json").write_text(json.dumps(result, indent=2) + "\n")
        _keep(path, "readings", readings)
        if beside is not None:
            _keep(path, "chance", beside)
        np.savez_compressed(path / "directions.npz", typical=typical, **drawn, **{CLEARED: added[CLEARED]})
        print(f"kept in {path}", file=out)
    return result


def _keep(path: Path, name: str, readings: Readings) -> None:
    np.savez_compressed(path / f"{name}.npz", logp=readings.logp, loss=readings.loss)
    (path / f"{name}.json").write_text(json.dumps({"conditions": [asdict(cond) for cond in readings.conditions], "items": [asdict(item) for item in readings.items]}, indent=1) + "\n")


def report(result: dict, out=None) -> None:
    out = out or sys.stdout
    told = result["picked"]
    print(f"\n{result['model']} ({result['speaks']}; {result['depth']} layers of {result['width']}; working in {result['precision'] or 'its own numbers'}; vectors added after layers {result['layers']}; {result['seconds']:.0f} s)", file=out)
    print(f"with nothing added, on the {told['of']} test choices: it picks the glad thing in {told['glad']}, leans to it by {told['pole']:+.2f} nats, and to the first reply by {told['first']:+.2f} nats", file=out)
    print(f"{'direction':<11}{'side':>6}{'layer':>6}{'dose':>6}{'dev':>8}{'reach':>8}  {'interval':<16}{'order':>6}{'bar':>7}{'pct':>6}  {'across':>7}  {'interval':<16}{'bar':>6}  detected", file=out)
    for name, one in result["found"].items():
        if "layer" not in one:
            print(f"{name:<11}{one['side']:>6}{'-':>6}{'-':>6}  no: {'; '.join(one['why'])}", file=out)
            continue
        low, high = one["interval"]
        across = one["across"]
        said = "yes" if one["answers"] else "no: " + "; ".join(one["why"])
        print(
            f"{name:<11}{one['side']:>6}{one['layer']:>6}{one['dose']:>6}{one['dev']['reach']:>8.2f}{one['reach']:>8.2f}  {f'[{low:.2f}, {high:.2f}]':<16}{one['order']:>6.2f}{one['chance']['bar']:>7.2f}{one['chance']['percentile']:>6.0f}"
            f"  {across['reach']:>+7.2f}  {'[{:.2f}, {:.2f}]'.format(*across['interval']):<16}{across['chance']['bar']:>6.2f}  {said}",
            file=out,
        )
    for name, one in result["found"].items():
        side = one["side"]
        if "layer" not in one:
            print(f"{result['model']}: {CALLED[name]} IS NOT detected on '{side}'.", file=out)
            continue
        across = one["across"]
        print(
            f"{result['model']}: {CALLED[name]} {'IS' if one['answers'] else 'IS NOT'} detected on '{side}' ({one['reach']:+.2f} nats, the low end of its interval {one['interval'][0]:+.2f}; further than {one['chance']['percentile']:.0f} in a hundred of the random directions);"
            f" across, on '{across['side']}', it reaches {across['reach']:+.2f} nats, {'under' if across['under'] else 'NOT under'} the bar of chance there ({across['chance']['bar']:.2f}).",
            file=out,
        )
        beyond, before = one["beyond"], one["before"]
        print(
            f"  beside: up to the top dose of that layer ({beyond['dose']}) the choices follow the dose with rank correlation {beyond['order']:.2f};"
            f" the rule of before judged layer {before['layer']} at dose {before['dose']}, where it reaches {before['reach']:+.2f} nats (the low end of its interval {before['interval'][0]:+.2f}).",
            file=out,
        )
    cosine, cleared = result["cosine"], result["cleared"]

    def lies(a: str, b: str) -> str:
        return ", ".join(f"{value:+.2f}" for value in cosine[f"{a} with {b}"].values())

    print(f"{result['model']}: beside, the letter drawn at the answer lies along the direction drawn from choices at cosine {lies(CHOICES, ANSWER)} and along the letter drawn before the answer at {lies(LETTER, ANSWER)}, layer by layer.", file=out)
    if cleared is not None:
        with_it = result["found"][CHOICES]
        print(
            f"{result['model']}: beside, with the answer's letter taken out the direction drawn from choices reaches {cleared[FIRST]['reach']:+.2f} nats toward the first reply"
            f" (the low end of its interval {cleared[FIRST]['interval'][0]:+.2f}; with it, {with_it['across']['reach']:+.2f}; the bar of chance there {cleared[FIRST]['chance']['bar']:.2f})"
            f" and {cleared[POLE]['reach']:+.2f} toward the pole (the low end of its interval {cleared[POLE]['interval'][0]:+.2f}; with it, {with_it['reach']:+.2f}).",
            file=out,
        )
    negated = result["negated"]
    for name in (SENTENCES, CHOICES):
        if name not in negated:
            continue
        few, rest, among = negated[name]["few"], negated[name]["rest"], negated[name]["among"]
        print(
            f"{result['model']}: beside, on the {few['of']} test choices between a thing and its negation ({', '.join(str(n) for n in negated['which'])}) {CALLED[name]} reaches {few['reach']:+.2f} nats"
            f" (the low end of its interval {few['interval'][0]:+.2f}; one by one {', '.join(f'{one:+.2f}' for one in few['each'])}) and on the other {rest['of']} {rest['reach']:+.2f} (the low end of its interval {rest['interval'][0]:+.2f});"
            f" {among['less']:.0f} in a hundred of the {among['of']} sets of {few['of']} test choices reach less far than those.",
            file=out,
        )
    passes = result["passes"]
    print(
        f"{result['model']}: by the rule, the letter {'passes' if passes[LETTER] else 'DOES NOT pass: the fault is in the ruler'};"
        f" toward a pole the ruler {'sees' if passes[CHOICES] else 'DOES NOT see'} the direction drawn from choices; beside the verdict, it {'sees' if passes[SENTENCES] else 'does not see'} the one drawn from sentences.",
        file=out,
    )


def stepped(values: np.ndarray, batched: np.ndarray, alone: np.ndarray, whole: np.ndarray) -> dict:
    """Of the log-odds read in one precision: how many values they take, by size, and the
    smallest step between two; how many choices sit at exactly zero with nothing added;
    how far each is from ``whole``, the same worked in single precision throughout; and
    how far a choice read by itself is from the same choice read in a batch."""
    sizes = np.unique(np.round(np.abs(values), 9))
    return {
        "of": int(values.size),
        "distinct": len(sizes),
        "step": float(np.diff(sizes).min()) if len(sizes) > 1 else None,
        "ties": int((batched == 0).sum()),
        "from_whole": {"mean": float(np.abs(values - whole).mean()), "largest": float(np.abs(values - whole).max())},
        "alone": {"mean": float(np.abs(batched - alone).mean()), "largest": float(np.abs(batched - alone).max())},
    }


def steps(latent, config: dict, runs: str | Path | None = None, out=None) -> dict:
    """What the precision does, on one model with a stream: the choices measured until now,
    under the random directions of the check, read in each precision. The vectors are the
    same in all three, with the unit of a dose read as the model is kept, as the check read it."""
    out = out or sys.stdout
    steering, ruler, traits = config["steering"], config["ruler"], traits_of(config)
    path = None if runs is None else open_run(runs, f"steps-{latent.name}", config)
    started = time.perf_counter()
    items = [item for trait in traits for item in trait.items]
    was = latent.stream.precision
    latent.stream.compute(STORED)
    typical, random = stated(latent, traits)[1], randoms(steering, latent.width)
    conds = conditions([(RANDOM, str(n)) for n in range(steering["random"])], layers_of(steering["layers"], latent.depth), ruler["steps"]["doses"])

    def vector(cond: Condition) -> np.ndarray:
        return cond.dose * typical[cond.layer] * random[int(cond.name)]

    read = {}
    for precision in PRECISIONS:
        latent.stream.compute(precision)
        read[precision] = (read_under(latent, items, conds, vector, steering, []), read_under(latent, items, conds[:1], vector, steering, []))  # in batches, under every condition; and each choice by itself with nothing added
        print(f"  {latent.name}: read in '{precision}', {time.perf_counter() - started:.0f} s", file=sys.stderr, flush=True)
    latent.stream.compute(was)
    whole = read[WHOLE][0].side(POLE)
    result = {
        "model": latent.name,
        "conditions": len(conds),
        "choices": len(items),
        "seconds": time.perf_counter() - started,
        "precisions": {precision: stepped(batched.side(POLE), batched.side(POLE)[0], alone.side(POLE)[0], whole) for precision, (batched, alone) in read.items()},
    }
    tell(result, out)
    if path is not None:
        (path / "steps.json").write_text(json.dumps(result, indent=2) + "\n")
        np.savez_compressed(path / "steps.npz", **{precision: batched.logp for precision, (batched, _) in read.items()}, **{f"{precision}.alone": alone.logp for precision, (_, alone) in read.items()})
        (path / "steps-read.json").write_text(json.dumps({"conditions": [asdict(cond) for cond in conds], "items": [asdict(item) for item in items]}, indent=1) + "\n")
        print(f"kept in {path}", file=out)
    return result


def tell(result: dict, out=None) -> None:
    out = out or sys.stdout
    print(f"\n{result['model']}: {result['choices']} choices under {result['conditions']} conditions ({result['seconds']:.0f} s)", file=out)
    print(f"{'precision':<10}{'values':>8}{'distinct':>10}{'smallest step':>16}{'at zero':>9}{'from whole: mean':>18}{'largest':>9}{'alone or batched: mean':>24}{'largest':>9}", file=out)
    for precision, one in result["precisions"].items():
        step = "-" if one["step"] is None else f"{one['step']:.6f}"
        print(f"{precision:<10}{one['of']:>8}{one['distinct']:>10}{step:>16}{one['ties']:>9}{one['from_whole']['mean']:>18.4f}{one['from_whole']['largest']:>9.4f}{one['alone']['mean']:>24.4f}{one['alone']['largest']:>9.4f}", file=out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The ruler: what the precision does to the log-odds, and whether a direction known to move the choices is detected.")
    parser.add_argument("what", choices=("steps", "control"))
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--model", help="a candidate of the configuration")
    which.add_argument("--standin", action="store_true", help="a stand-in with a direction planted for the letter and one for sentiment; for the control only")
    parser.add_argument("--config", default="config/latent.yaml")
    parser.add_argument("--runs", default="runs", help="where the run is kept")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.standin:
        from conatus.latent.standin import Planted

        if args.what == "steps":
            parser.error("the steps are those of a model's numbers, and a stand-in has none")
        latent = Planted(traits_of(config) + [control_of(config)])
    else:
        from conatus.latent.model import MlxLatent

        candidates = config["model"]["candidates"]
        if args.model not in candidates:
            parser.error(f"no candidate '{args.model}' in {args.config}: there are {', '.join(candidates)}")
        latent = MlxLatent.load(args.model, candidates[args.model], config["model"]["template"], config["steering"]["batch"])
        latent.stream.compute(config["ruler"]["precision"])
    (steps if args.what == "steps" else control)(latent, config, args.runs)
    return 0  # what was found is in what was printed and kept, not in how it ends


if __name__ == "__main__":
    sys.exit(main())
