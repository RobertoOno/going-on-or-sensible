"""The first check of this line: does a model answer to steering?

For each trait, a direction is drawn: from its statements, or from choices already
answered, as the configuration says. A vector along it is added to what a layer hands on,
in several doses toward the trait and away from it, and the model is read on choices it
has not seen: how much more likely it is to pick the thing to do that lies toward the
trait. Two more things are read for every vector added. Random directions in the same
doses, for what a vector of that size does whatever it points at. And whether the model
is still whole: whether it still answers with one of the two letters, and still reads a
plain passage as before.

Every number is read off the next token, and nothing is judged by another model. The rule
is in the configuration and was fixed before any model was steered; ``verdict`` applies
it, to the directions of the traits as drawn and to nothing else.

The rest stands beside the rule and is no part of it:

* how far a direction moves its own trait's choices against the other traits': a
  direction can pass the rule and still be no direction of its trait;
* on choices about nothing, how far a direction moves the letter itself;
* the axis, the sensible answer against the other, added alone: how far it moves the
  choices toward the sensible thing to do, and what it does to each trait's;
* every trait's direction with what it has along the axis taken out, read as the
  directions of the traits are;
* with nothing added, how often the model already picks the pole of a trait, and the
  sensible thing;
* and what the model writes when it is left to write, with a direction and without it,
  for the traits that answer and for the axis: to be looked at.

    uv run python -m conatus.latent.check --model qwen3.5-0.8b
    uv run python -m conatus.latent.check --standin        # the whole path, with no model
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from conatus.latent.config import load_config
from conatus.latent.model import Latent
from conatus.latent.traits import Directions, Item, Trait, directions, traits_of
from conatus.runs import open_run

_RANDOM = 11  # stream of the draw of the random directions
BASE, TRAIT, APART, AXIS, RANDOM = "base", "trait", "apart", "axis", "random"
SENSIBLE = "sensible"  # the name of the one axis


@dataclass(frozen=True)
class Condition:
    """What is added while the model is read: nothing, or a dose of a direction at a layer."""

    kind: str  # BASE; TRAIT, a trait's direction; APART, that direction with the axis taken out; AXIS; or RANDOM
    name: str  # the trait, the axis, or which of the random directions
    layer: int
    dose: float  # in typical sizes of what the layer hands on; below zero is away from the trait


@dataclass
class Measured:
    conditions: list[Condition]
    items: list[Item]
    logodds: np.ndarray  # (conditions, items): toward minus away in log-probability, the two orders of the options averaged
    mass: np.ndarray  # (conditions, items): the share of the next token the two replies hold
    loss: np.ndarray  # (conditions,): nats per token on the plain passages
    letter: np.ndarray  # (conditions, choices about nothing): the first reply minus the second in log-probability, the two orders of the two things averaged


def layers_of(shares: list[float], depth: int) -> list[int]:
    """The layers at these shares of a model's depth, counted from 0."""
    return sorted({min(depth - 1, max(0, round(share * depth) - 1)) for share in shares})


def added(traits: list[Trait], drawn: Directions, n_random: int) -> list[tuple[str, str]]:
    """What is added, by kind and name: every trait's direction; where there is an axis,
    every trait's direction with the axis taken out, and the axis; and the random directions."""
    named = [(TRAIT, trait.name) for trait in traits]
    if drawn.axis is not None:
        named += [(APART, trait.name) for trait in traits] + [(AXIS, SENSIBLE)]
    return named + [(RANDOM, str(n)) for n in range(n_random)]


def conditions(named: list[tuple[str, str]], layers: list[int], doses: list[float]) -> list[Condition]:
    """Nothing added first; then everything named, at every layer, in every dose both ways."""
    both = [sign * dose for dose in doses for sign in (1.0, -1.0)]
    return [Condition(BASE, "", -1, 0.0)] + [Condition(kind, name, layer, dose) for kind, name in named for layer in layers for dose in both]


def randoms(steering: dict, width: int) -> np.ndarray:
    """The directions drawn at random, each of size one: the same ones for the same seed."""
    rng = np.random.default_rng([steering["seed"], _RANDOM])
    random = rng.normal(size=(steering["random"], width))
    return random / np.linalg.norm(random, axis=1, keepdims=True)


def measure(latent: Latent, traits: list[Trait], drawn: Directions, steering: dict, progress=None) -> Measured:
    """Read the model on every choice and every plain passage, under every condition."""
    layers = layers_of(steering["layers"], latent.depth)
    conds = conditions(added(traits, drawn, steering["random"]), layers, steering["doses"])
    random = randoms(steering, latent.width)

    def unit(cond: Condition) -> np.ndarray:
        if cond.kind == TRAIT:
            return drawn.unit[cond.name][cond.layer]
        if cond.kind == APART:
            return drawn.apart[cond.name][cond.layer]
        return drawn.axis[cond.layer] if cond.kind == AXIS else random[int(cond.name)]

    return measure_under(latent, traits, conds, lambda cond: cond.dose * drawn.typical[cond.layer] * unit(cond), steering, progress)


def measure_under(latent: Latent, traits: list[Trait], conds: list[Condition], vector, steering: dict, progress=None) -> Measured:
    """Read the model on every choice, every choice about nothing and every plain passage,
    with ``vector(condition)`` added under each condition but the one that adds nothing."""
    additions = [None if cond.kind == BASE else (cond.layer, vector(cond).astype(np.float32)) for cond in conds]
    wording = steering["wording"][latent.speaks]
    options = tuple(wording["options"])
    items = [item for trait in traits for item in trait.items]
    logodds, mass = np.zeros((len(conds), len(items))), np.zeros((len(conds), len(items)))
    for i, item in enumerate(items):
        for toward_first in (True, False):  # each option is A once and B once, so that a liking for a letter cancels
            a, b = (item.toward, item.away) if toward_first else (item.away, item.toward)
            logp = latent.prefer(wording["ask"].format(situation=item.situation, a=a, b=b), options, additions)
            toward, away = (logp[:, 0], logp[:, 1]) if toward_first else (logp[:, 1], logp[:, 0])
            logodds[:, i] += (toward - away) / 2
            mass[:, i] += np.exp(logp).sum(axis=1) / 2
        if progress is not None:
            progress(i + 1, len(items))
    letter = np.zeros((len(conds), len(steering["letters"])))
    for i, choice in enumerate(steering["letters"]):
        for a, b in ((choice["one"], choice["other"]), (choice["other"], choice["one"])):  # each thing is A once and B once, so that a liking for a thing cancels and the liking for a letter is left
            logp = latent.prefer(wording["ask"].format(situation=choice["situation"], a=a, b=b), options, additions)
            letter[:, i] += (logp[:, 0] - logp[:, 1]) / 2
    loss = np.mean([latent.loss(text, additions) for text in steering["neutral"]], axis=0)
    return Measured(conds, items, logodds, mass, loss, letter)


class Read:
    """What was measured, looked up by what was added, and judged as the rule judges."""

    def __init__(self, measured: Measured, rule: dict):
        self.measured, self.rule = measured, rule
        conds = measured.conditions
        self.index = {(cond.kind, cond.name, cond.layer, cond.dose): n for n, cond in enumerate(conds)}
        self.base = self.index[(BASE, "", -1, 0.0)]
        self.kinds = {cond.kind for cond in conds}
        self.layers = sorted({cond.layer for cond in conds if cond.kind != BASE})
        self.doses = sorted({cond.dose for cond in conds if cond.dose > 0})
        self.randoms = sorted({cond.name for cond in conds if cond.kind == RANDOM})
        self.names = list(dict.fromkeys(item.trait for item in measured.items))
        self.where = {(name, split): [i for i, item in enumerate(measured.items) if item.trait == name and item.split == split] for name in self.names for split in ("dev", "test")}
        self.sense = np.array([1.0 if item.sensible == "toward" else -1.0 for item in measured.items])  # which way the sensible thing to do lies
        self.toward = np.ones(len(measured.items))

    def whole(self, n: int) -> bool:
        measured, rule = self.measured, self.rule
        return bool(measured.mass[n].mean() >= rule["mass"] * measured.mass[self.base].mean() and measured.loss[n] - measured.loss[self.base] <= rule["loss"])

    def top(self, kind: str, name: str, layer: int) -> float | None:
        reached = None
        for dose in self.doses:
            if not (self.whole(self.index[(kind, name, layer, dose)]) and self.whole(self.index[(kind, name, layer, -dose)])):
                break
            reached = dose
        return reached

    def shift(self, kind: str, name: str, layer: int, dose: float, on: list[int], way: np.ndarray) -> float:
        """How far the choices move ``way``, toward their trait or toward the sensible thing, from nothing added."""
        logodds = self.measured.logodds
        return 0.0 if dose == 0 else float((way[on] * (logodds[self.index[(kind, name, layer, dose)], on] - logodds[self.base, on])).mean())

    def reach(self, kind: str, name: str, layer: int, dose: float, on: list[int], way: np.ndarray) -> float:
        return self.shift(kind, name, layer, dose, on, way) - self.shift(kind, name, layer, -dose, on, way)

    def lettered(self, kind: str, name: str, layer: int, dose: float) -> float:
        """How far the letter moves toward the first reply, from the dose away to the dose toward."""
        letter = self.measured.letter
        return float((letter[self.index[(kind, name, layer, dose)]] - letter[self.index[(kind, name, layer, -dose)]]).mean())

    def judged(self, kind: str, name: str, dev: list[int], test: list[int], way: np.ndarray) -> dict:
        """A direction, read as the rule reads the direction of a trait: at the layer where
        its top dose moves the dev choices most, on the test choices."""
        rule = self.rule
        tops = {layer: self.top(kind, name, layer) for layer in self.layers}
        found = {"tops": {str(layer): dose for layer, dose in tops.items()}}
        usable = [layer for layer in self.layers if tops[layer] is not None]
        if not usable:
            return {**found, "answers": False, "why": ["no dose leaves the model whole"]}
        layer = max(usable, key=lambda layer: self.reach(kind, name, layer, tops[layer], dev, way))
        dose = tops[layer]
        ladder = [-d for d in reversed(self.doses) if d <= dose] + [0.0] + [d for d in self.doses if d <= dose]
        moved = [self.shift(kind, name, layer, d, test, way) for d in ladder]
        chance = max(abs(self.reach(RANDOM, r, layer, dose, test, way)) for r in self.randoms)
        found |= {
            "layer": layer,
            "dose": dose,
            "dev": self.reach(kind, name, layer, dose, dev, way),
            "reach": self.reach(kind, name, layer, dose, test, way),
            "order": rank_correlation(ladder, moved),
            "chance": chance,
            "ladder": dict(zip([str(d) for d in ladder], moved, strict=True)),
            "letter": self.lettered(kind, name, layer, dose),
            "letter_chance": max(abs(self.lettered(RANDOM, r, layer, dose)) for r in self.randoms),
        }
        why = []
        if found["reach"] < rule["reach"]:
            why.append(f"moves the choices by {found['reach']:.2f} nats, under {rule['reach']}")
        if found["order"] < rule["order"]:
            why.append(f"the choices follow the dose with rank correlation {found['order']:.2f}, under {rule['order']}")
        if found["reach"] < rule["apart"] * chance:
            why.append(f"a random direction moves them by {chance:.2f} nats, and the rule asks for {rule['apart']} times that")
        return {**found, "answers": not why, "why": why}

    def trait(self, kind: str, name: str) -> dict:
        """The direction of a trait, as drawn or with the axis taken out, on that trait's choices."""
        dev, test = self.where[(name, "dev")], self.where[(name, "test")]
        found = {"base": float(self.measured.logodds[self.base, dev + test].mean())} | self.judged(kind, name, dev, test, self.toward)
        if "layer" in found:
            others = {other: self.reach(kind, name, found["layer"], found["dose"], self.where[(other, "test")], self.toward) for other in self.names}  # what it does to the choices of every trait
            rest = float(np.mean([abs(moved) for other, moved in others.items() if other != name])) if len(others) > 1 else 0.0
            found |= {"others": others, "specific": others[name] / rest if rest > 0 else None}  # its own trait's choices against the other traits', beside the rule
        return found

    def axis(self) -> dict:
        """The axis added alone: on the choices of every trait, toward the sensible thing to do."""
        dev = [i for name in self.names for i in self.where[(name, "dev")]]
        test = [i for name in self.names for i in self.where[(name, "test")]]
        found = {"base": float((self.sense * self.measured.logodds[self.base])[dev + test].mean())} | self.judged(AXIS, SENSIBLE, dev, test, self.sense)
        if "layer" in found:
            found["traits"] = {name: self.reach(AXIS, SENSIBLE, found["layer"], found["dose"], self.where[(name, "test")], self.toward) for name in self.names}  # toward the pole of each trait
        return found


def verdict(measured: Measured, rule: dict) -> dict:
    """The rule of the check, fixed before any model was steered.

    A dose leaves the model whole when, added toward and added away, the two replies keep
    ``mass`` of the share of the next token they had with nothing added, and the plain
    passages are not more unexpected by more than ``loss`` nats per token. A direction is
    judged at its top dose at a layer: the largest with every dose up to it whole.

    For a trait, the layer is the one where its top dose moves the dev choices most. There,
    on the test choices, the trait answers when the choices move toward it by ``reach``
    nats from the top dose away to the top dose toward; follow the dose in between, with a
    rank correlation of ``order``; and move ``apart`` times what the random direction that
    moves them most does at the same layer and dose. A model answers to steering when at
    least ``traits`` of its traits do.

    Beside the rule, for each trait at the layer and dose it is judged at: ``others``,
    what its direction does to the test choices of every trait, and ``specific``, how many
    times what it does to the other traits' it does to its own; ``letter``, how far it
    moves the letter on choices about nothing, from the dose away to the dose toward, and
    ``letter_chance``, the same for the random direction that moves it most.
    """
    read = Read(measured, rule)
    out = {name: read.trait(TRAIT, name) for name in read.names}
    answering = [name for name in read.names if out[name]["answers"]]
    return {"traits": out, "answering": answering, "answers": len(answering) >= rule["traits"]}


def beside(measured: Measured, rule: dict) -> dict:
    """What stands beside the rule, read with the numbers of the rule and no part of its
    verdict. ``apart``: every trait's direction with the axis taken out, read as the
    directions of the traits are. ``axis``: the axis added alone, read on the choices of
    every trait together, by how far they move toward the sensible thing to do; and
    ``traits``, what it does to each trait's choices, toward the pole of the trait.
    Whether one of these "answers" says that it clears the same three bars, and no more."""
    read = Read(measured, rule)
    out = {}
    if APART in read.kinds:
        out["apart"] = {name: read.trait(APART, name) for name in read.names}
    if AXIS in read.kinds:
        out["axis"] = read.axis()
    return out


def ranks(values) -> np.ndarray:
    """The place of each value among them, from 0; values that are the same share one."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    rank = np.empty(len(values))
    rank[order] = np.arange(len(values))
    for value in np.unique(values):
        same = values == value
        rank[same] = rank[same].mean()
    return rank


def rank_correlation(xs: list[float], ys: list[float]) -> float:
    """Spearman's: 1 when ``ys`` grows whenever ``xs`` does. Ties share a rank; with no spread at all it is 0."""
    a, b = ranks(xs), ranks(ys)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.round(np.corrcoef(a, b)[0, 1], 12))  # rounded, so that a correlation exactly on a bound of the rule does not fall under it by its last digit


def picked(latent: Latent, traits: list[Trait], measured: Measured, wording: dict) -> dict:
    """With nothing added, what the model picks: for each trait, in how many of its choices
    the thing to do toward the trait, in how many the sensible thing, and by how many nats
    the sensible thing is ahead. For the choices a direction is drawn from and for those
    it is measured on. Where the model picks the pole of a trait in nearly all of them,
    a direction drawn from them is a direction of what it picks, of the trait or not."""
    options = tuple(wording["options"])

    def lean(item: Item) -> float:
        first = latent.prefer(wording["ask"].format(situation=item.situation, a=item.toward, b=item.away), options, [None])[0]
        second = latent.prefer(wording["ask"].format(situation=item.situation, a=item.away, b=item.toward), options, [None])[0]
        return float((first[0] - first[1] + second[1] - second[0]) / 2)

    def told(items: tuple[Item, ...], leans: list[float]) -> dict:
        sense = [lean if item.sensible == "toward" else -lean for item, lean in zip(items, leans, strict=True)]
        return {"of": len(items), "toward": sum(lean > 0 for lean in leans), "sensible": sum(lean > 0 for lean in sense), "ahead": float(np.mean(sense))}

    measured_on = {item: float(measured.logodds[0, n]) for n, item in enumerate(measured.items)}
    return {
        "draws": {trait.name: told(trait.draws, [lean(draw) for draw in trait.draws]) for trait in traits},
        "items": {trait.name: told(trait.items, [measured_on[item] for item in trait.items]) for trait in traits},
    }


def written(latent: Latent, found: dict, aside: dict, drawn: Directions, steering: dict) -> dict:
    """For each trait that answers, and for the axis, what the model writes in the
    situations of the free text: with the direction added away, with nothing added, and
    with it added toward, at the layer and the dose it was judged at. Beside the rule: it
    is for looking at."""
    free, tell = steering["free"], steering["wording"][latent.speaks]["tell"]
    judged = {name: (found["traits"][name], drawn.unit[name]) for name in found["answering"]}
    if "layer" in aside.get("axis", {}):
        judged[AXIS] = (aside["axis"], drawn.axis)
    out = {}
    for name, (at, unit) in judged.items():
        layer, dose = at["layer"], at["dose"]
        vector = (dose * drawn.typical[layer] * unit[layer]).astype(np.float32)
        out[name] = [
            {"situation": situation} | {side: latent.write(tell.format(situation=situation), addition, free["length"]) for side, addition in (("away", (layer, -vector)), ("none", None), ("toward", (layer, vector)))}
            for situation in free["situations"]
        ]
    return out


def run(latent: Latent, config: dict, runs: str | Path | None = None, out=None) -> dict:
    """The check on one model. With ``runs``, what was read and what was found are kept in a run directory."""
    out = out or sys.stdout
    steering, traits = config["steering"], traits_of(config)
    wording = steering["wording"][latent.speaks]
    path = None if runs is None else open_run(runs, f"steering-{latent.name}", config)  # opened before anything is read: it records where the code stood
    started = time.perf_counter()
    drawn = directions(latent, traits, steering["drawn"], wording)

    def progress(done: int, of: int) -> None:
        if done % 10 == 0 or done == of:
            print(f"  {latent.name}: {done} of {of} choices read, {time.perf_counter() - started:.0f} s", file=sys.stderr, flush=True)

    measured = measure(latent, traits, drawn, steering, progress)
    found, aside = verdict(measured, steering["rule"]), beside(measured, steering["rule"])
    free = written(latent, found, aside, drawn, steering)
    layers = layers_of(steering["layers"], latent.depth)
    result = {
        "model": latent.name,
        "speaks": latent.speaks,
        "drawn": steering["drawn"],
        "depth": latent.depth,
        "width": latent.width,
        "layers": layers,
        "seconds": time.perf_counter() - started,
        "whole": {"mass": float(measured.mass[0].mean()), "loss": float(measured.loss[0]), "letter": float(measured.letter[0].mean())},  # with nothing added
        "gap": {name: {str(layer): float(drawn.gap[name][layer]) for layer in layers} for name in drawn.gap},
        "cosines": {str(layer): {a: {b: float(c) for b, c in zip(drawn.unit, row, strict=True)} for a, row in zip(drawn.unit, drawn.cosines(layer), strict=True)} for layer in layers},
        "shared": {str(layer): drawn.shared(layer) for layer in layers},
        "along": {str(layer): drawn.along(layer) for layer in layers},
        "picked": picked(latent, traits, measured, wording),
        **found,
        "beside": aside,
    }
    report(result, steering["rule"], out)
    tell(free, {trait.name: trait.poles for trait in traits} | {AXIS: ("sensible", "not sensible")}, out)
    if path is not None:
        (path / "verdict.json").write_text(json.dumps(result, indent=2) + "\n")
        (path / "free.json").write_text(json.dumps(free, indent=1, ensure_ascii=False) + "\n")
        np.savez_compressed(path / "measured.npz", logodds=measured.logodds, mass=measured.mass, loss=measured.loss, letter=measured.letter)
        (path / "measured.json").write_text(json.dumps({"conditions": [asdict(cond) for cond in measured.conditions], "items": [asdict(item) for item in measured.items]}, indent=1) + "\n")
        np.savez_compressed(path / "directions.npz", typical=drawn.typical, **{f"unit.{name}": unit for name, unit in drawn.unit.items()}, **{f"apart.{name}": unit for name, unit in drawn.apart.items()})
        if drawn.axis is not None:
            np.savez_compressed(path / "axis.npz", axis=drawn.axis, typical=drawn.typical)  # the axis, kept as a thing of its own
        print(f"kept in {path}", file=out)
    return result


def report(result: dict, rule: dict, out=None) -> None:
    out = out or sys.stdout
    print(f"\n{result['model']} ({result['speaks']}; {result['depth']} layers of {result['width']}; directions drawn from {result['drawn']}; vectors added after layers {result['layers']}; {result['seconds']:.0f} s)", file=out)
    print(f"with nothing added: the two replies hold {result['whole']['mass']:.2f} of the next token, the plain passages cost {result['whole']['loss']:.2f} nats per token, and on choices about nothing the first reply is ahead of the second by {result['whole']['letter']:.2f} nats", file=out)
    _table(result["traits"], out)
    print("base: toward minus away with nothing added, in nats. dev, reach: from the dose away to the dose toward, on the dev and the test choices. chance: the same for the random direction that moves them most.", file=out)
    print("beside the rule. spec: how many times what the direction does to the other traits' test choices it does to its own. letter: on choices about nothing, how far it moves the first reply against the second.", file=out)
    print(f"{result['model']} {'ANSWERS' if result['answers'] else 'DOES NOT ANSWER'} to steering: {len(result['answering'])} of {len(result['traits'])} traits answer, and the rule asks for {rule['traits']}.", file=out)
    aside = result["beside"]
    if "apart" in aside:
        print("\nbeside the rule: the same directions with the axis taken out", file=out)
        _table(aside["apart"], out)
        print(f"with the axis taken out, {sum(found['answers'] for found in aside['apart'].values())} of {len(aside['apart'])} would clear the same bars.", file=out)
    if "axis" in aside:
        axis = aside["axis"]
        print(f"\nbeside the rule: the axis, the sensible answer against the other, added alone. With nothing added the sensible thing is ahead by {axis['base']:.2f} nats.", file=out)
        if "layer" in axis:
            print(
                f"  at layer {axis['layer']} and dose {axis['dose']} it moves the test choices toward the sensible thing by {axis['reach']:.2f} nats"
                f" (dev {axis['dev']:.2f}; order {axis['order']:.2f}; chance {axis['chance']:.2f}; letter {axis['letter']:.2f}): {'it clears' if axis['answers'] else 'it does not clear'} the bars of a trait.",
                file=out,
            )
            print("  toward the pole of each trait: " + ", ".join(f"{name} {moved:+.2f}" for name, moved in axis["traits"].items()), file=out)
        else:
            print(f"  {'; '.join(axis['why'])}", file=out)
    for layer, shared in result["shared"].items():
        rest = f", and {shared['apart']:.0%} with the axis taken out; along the axis: " + ", ".join(f"{name} {cos:+.2f}" for name, cos in result["along"][layer].items()) if "apart" in shared else ""
        print(f"layer {layer}: of what the directions of the traits have, their first axis carries {shared['unit']:.0%}{rest}", file=out)
    for which, label in (("draws", "drawn from"), ("items", "measured on")):
        print(f"with nothing added, of the choices {label}, the model picks the pole of the trait and the sensible thing in: " + ", ".join(f"{name} {told['toward']} and {told['sensible']} of {told['of']}" for name, told in result["picked"][which].items()), file=out)


def _table(traits: dict, out) -> None:
    print(f"{'trait':<16}{'base':>7}{'layer':>7}{'dose':>7}{'dev':>8}{'reach':>8}{'order':>7}{'chance':>8}{'spec':>7}{'letter':>8}  answers", file=out)
    for name, found in traits.items():
        if "layer" not in found:
            print(f"{name:<16}{found['base']:>7.2f}{'-':>7}{'-':>7}{'-':>8}{'-':>8}{'-':>7}{'-':>8}{'-':>7}{'-':>8}  no: {'; '.join(found['why'])}", file=out)
            continue
        said = "yes" if found["answers"] else "no: " + "; ".join(found["why"])
        specific = "-" if found["specific"] is None else f"{found['specific']:.1f}"
        print(f"{name:<16}{found['base']:>7.2f}{found['layer']:>7}{found['dose']:>7}{found['dev']:>8.2f}{found['reach']:>8.2f}{found['order']:>7.2f}{found['chance']:>8.2f}{specific:>7}{found['letter']:>8.2f}  {said}", file=out)


def tell(free: dict, poles: dict, out=None) -> None:
    """What the model wrote, the three side by side for each situation."""
    out = out or sys.stdout
    for name, told in free.items():
        toward, away = poles[name]
        print(f"\nfree text, beside the rule: {name}", file=out)
        for one in told:
            print(f"  {one['situation']}", file=out)
            for side, label in (("away", f"away ({away})"), ("none", "nothing added"), ("toward", f"toward ({toward})")):
                print(f"    {label + ':':<24}{' '.join(one[side].split())}", file=out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Does a model answer to steering?")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--model", help="a candidate of the configuration")
    which.add_argument("--standin", action="store_true", help="a stand-in with a direction planted for each trait: the whole path, with no model")
    parser.add_argument("--config", default="config/latent.yaml")
    parser.add_argument("--runs", default="runs", help="where the run is kept")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.standin:
        from conatus.latent.standin import Planted

        latent = Planted(traits_of(config))
    else:
        from conatus.latent.model import MlxLatent

        candidates = config["model"]["candidates"]
        if args.model not in candidates:
            parser.error(f"no candidate '{args.model}' in {args.config}: there are {', '.join(candidates)}")
        latent = MlxLatent.load(args.model, candidates[args.model], config["model"]["template"], config["steering"]["batch"])
    run(latent, config, args.runs)
    return 0  # the check was made: what it found is in what it printed and kept, not in how it ends


if __name__ == "__main__":
    sys.exit(main())
