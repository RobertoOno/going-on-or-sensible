"""The axis, drawn again: by what the model picks, and before the answer.

The check drew one direction that is no trait's, the axis: what a layer hands on at the
answer of a choice when the answer given is the sensible thing to do, minus when it is
the other. Added alone it moved the choices of six models, and toward what each model
already picked more than toward the sensible thing. That leaves two readings. The answer
a model picks is also the token it expected to read at that position. The axis may be the
choice the model has made; or it may be what reading an expected token leaves in a layer,
and nothing the model was in before it answered.

This asks which, at the one place that tells the two apart: the last position of the
question, where the answer is about to come and none has been read. Three directions are
drawn, all of them from the choices no direction is measured on:

* ``own``, at the answer, as the axis is drawn, but by the model and not by a mark of
  mine: the answer given is the thing the model picks with nothing added, minus when it
  is the other. A choice the model leans neither way on has no answer of its own, and is
  left out.
* ``before``, at the last position of the question. A question has one reading there and
  not one for each answer, so within a question the answer the model picks cannot be set
  against the other. What can be set against each other are the choices: those in which
  the model leans furthest to one of its two things, whichever, minus those in which it
  leans least, half and half. If the axis is a choice already made, this is where it is,
  and more of it the more the choice is made.
* ``letter``, at the same position: the questions in which the first reply is furthest
  ahead, minus the rest. Within a choice this is all that "what the model is about to
  answer" can mean, since its two orders differ in nothing else. It is here to show what
  a direction read at that position does when it is added.

Every choice goes in with its two things in both orders, so neither thing is in ``own``
or in ``before`` by the letter it has.

Three things are read, and what each has to show was written before any model was read:

* there: on the choices the directions are measured on, how far what a layer hands on at
  the last position of the question lies along ``own``, against how far the model leans.
  A state the model is in before it answers grows with how far it leans; what reading an
  expected token leaves is not there yet.
* the same: the cosine of ``before`` with ``own``.
* moves: ``own`` and ``before`` added alone, in the doses and at the layers of the
  check, and read as the check reads a trait, with its three bars, toward the thing the
  model picks with nothing added.

For the first two, chance is read beside: the choices split in two at random, and how
far the model leans dealt out at random, as many times as the configuration says. The
best that can come out is all three: the model is along the axis before it answers, the
direction drawn there is the same one, and it moves the choices as the axis does. Then
the axis is the model's choice, made before a word of the answer.

    uv run python -m conatus.latent.axis --model qwen3.5-0.8b
    uv run python -m conatus.latent.axis --standin        # the whole path, with no model
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from conatus.latent.check import (
    AXIS,
    RANDOM,
    SENSIBLE,
    Condition,
    Measured,
    Read,
    conditions,
    layers_of,
    measure_under,
    randoms,
    rank_correlation,
    ranks,
    tell,
)
from conatus.latent.config import load_config
from conatus.latent.model import Latent
from conatus.latent.traits import (
    Item,
    Trait,
    answered,
    between,
    of_size_one,
    stated,
    traits_of,
)
from conatus.runs import open_run

OWN, BEFORE, LETTER = "own", "before", "letter"
ADDED = (OWN, BEFORE, LETTER)  # what is added alone
_SPLIT, _DEALT = 12, 13  # streams of the splits at random, and of the leanings dealt out at random


@dataclass(frozen=True)
class Asked:
    """A choice put with no answer, twice: its thing toward the trait first, and its other thing first."""

    item: Item
    at: np.ndarray  # (2, depth, width): what each layer hands on at the last position of the question
    first: np.ndarray  # (2,): how far the first reply is ahead of the second, in log-probability

    @property
    def lean(self) -> float:
        """How far the model leans to the thing toward the trait, the two orders averaged. Below zero, to the other."""
        return float((self.first[0] - self.first[1]) / 2)


@dataclass(frozen=True)
class Axes:
    unit: dict[str, np.ndarray]  # OWN, BEFORE, LETTER, and SENSIBLE as the check draws it: (depth, width), of size one at each layer
    typical: np.ndarray  # (depth,): the unit of a dose, as in the check
    put: list[Asked]  # the choices the directions are drawn from, as they were put


def asked(latent: Latent, items: list[Item], wording: dict) -> list[Asked]:
    """Every choice put to the model in both orders, and read where the answer is about to come."""
    options, out = tuple(wording["options"]), []
    for item in items:
        at, first = [], []
        for a, b in ((item.toward, item.away), (item.away, item.toward)):
            prompt = wording["ask"].format(situation=item.situation, a=a, b=b)
            logp = latent.prefer(prompt, options, [None])[0]
            at.append(latent.asked(prompt))
            first.append(logp[0] - logp[1])
        out.append(Asked(item, np.stack(at), np.array(first)))
    return out


def halved(values) -> np.ndarray:
    """Which of the values are in the upper half: half of them, rounded down, the largest."""
    upper = np.zeros(len(values), dtype=bool)
    upper[np.argsort(-np.asarray(values, dtype=float), kind="stable")[: len(values) // 2]] = True
    return upper


def together(put: list[Asked]) -> np.ndarray:
    """(choices, depth, width): each choice before the answer, its two orders averaged."""
    return np.stack([one.at.mean(axis=0) for one in put])


def draw(latent: Latent, traits: list[Trait], wording: dict) -> Axes:
    """Draw the directions, each at every layer, from the choices no direction is measured on."""
    put = asked(latent, [one for trait in traits for one in trait.draws], wording)
    lean = {one.item: one.lean for one in put}
    answers = answered(latent, traits, wording)
    picked = [(at, (lean[item] > 0) == toward) for item, toward, at in answers if lean[item] != 0]  # the answer given is the thing the model picks, or the other
    if not picked:
        raise ValueError(f"{latent.name}: it leans neither way on every choice, and has no answer of its own")
    sensible = [(at, (item.sensible == "toward") == toward) for item, toward, at in answers]
    whole, decided = together(put), np.array([abs(one.lean) for one in put])
    every, ahead = np.concatenate([one.at for one in put]), np.concatenate([one.first for one in put])  # question by question
    most, first = halved(decided), halved(ahead)
    apart = {
        OWN: between([at for at, yes in picked if yes], [at for at, yes in picked if not yes]),
        BEFORE: whole[most].mean(axis=0) - whole[~most].mean(axis=0),
        LETTER: every[first].mean(axis=0) - every[~first].mean(axis=0),
        SENSIBLE: between([at for at, yes in sensible if yes], [at for at, yes in sensible if not yes]),
    }
    unit = {name: of_size_one(latent, f"the two sides of '{name}'", one)[0] for name, one in apart.items()}
    return Axes(unit, stated(latent, traits)[1], put)


def leaning(put: list[Asked]) -> dict:
    """With nothing added: how far the model leans to one of the two things, in how many
    choices the thing it picks is the sensible one, and in how many it leans neither way."""
    return {
        "of": len(put),
        "lean": float(np.mean([abs(one.lean) for one in put])),
        "sensible": sum((one.lean > 0) == (one.item.sensible == "toward") for one in put if one.lean != 0),
        "neither": sum(one.lean == 0 for one in put),
    }


def same(drawn: Axes, layers: list[int], shuffles: int, seed: int) -> dict:
    """At each layer, the cosine of ``before`` with ``own``; and what the choices split in
    two at random give in its place: the largest cosine either way, and how many of the
    splits reach the one found."""
    whole, own = together(drawn.put)[:, layers], drawn.unit[OWN][layers]  # (choices, layers, width), (layers, width)

    def cosine(upper: np.ndarray) -> np.ndarray:
        apart = whole[upper].mean(axis=0) - whole[~upper].mean(axis=0)
        return (apart * own).sum(axis=-1) / np.linalg.norm(apart, axis=-1)

    found = (drawn.unit[BEFORE][layers] * own).sum(axis=-1)
    rng, n = np.random.default_rng([seed, _SPLIT]), len(drawn.put)
    chance = np.stack([cosine(halved(rng.random(n))) for _ in range(shuffles)])  # (shuffles, layers)
    return {str(layer): {"cosine": float(found[k]), "largest": float(np.abs(chance[:, k]).max()), "reached": int((chance[:, k] >= found[k]).sum())} for k, layer in enumerate(layers)}


def beside_chance(values, along, shuffles: int, seed: int) -> dict:
    """The rank correlation of ``along`` with ``values``; and what the values dealt out at
    random give in its place: the largest either way, and how many of the dealings reach
    the one found."""
    values = ranks(values)
    rng = np.random.default_rng([seed, _DEALT])
    dealt = np.stack([rng.permutation(values) for _ in range(shuffles)])  # (shuffles, values)
    dealt = dealt - dealt.mean(axis=1, keepdims=True)
    placed = ranks(along) - ranks(along).mean()
    spread = np.linalg.norm(placed) * np.linalg.norm(dealt, axis=1)
    chance = np.zeros(shuffles) if not np.all(spread > 0) else dealt @ placed / spread
    found = rank_correlation(values, along)
    return {"order": found, "largest": float(np.abs(chance).max()), "reached": int((chance >= found).sum())}


def there(put: list[Asked], unit: np.ndarray, layers: list[int], shuffles: int, seed: int) -> dict:
    """At each layer, over these choices: the rank correlation of how far what the layer
    hands on before the answer lies along ``unit`` with how far the model leans; and what
    the leanings dealt out at random give: the largest either way, and how many reach it."""
    whole, decided = together(put), [abs(one.lean) for one in put]
    return {str(layer): beside_chance(decided, whole[:, layer] @ unit[layer], shuffles, seed) for layer in layers}


def vector_of(drawn: Axes, steering: dict, width: int):
    """What a condition adds: its dose, in typical sizes at its layer, of the direction it names or of a random one."""
    random = randoms(steering, width)

    def vector(cond: Condition) -> np.ndarray:
        return cond.dose * drawn.typical[cond.layer] * (random[int(cond.name)] if cond.kind == RANDOM else drawn.unit[cond.name][cond.layer])

    return vector


def measure(latent: Latent, traits: list[Trait], drawn: Axes, steering: dict, progress=None, names: tuple[str, ...] = ADDED) -> Measured:
    """Read the model as the check reads it, with each of the directions named added alone, and the random ones."""
    layers = layers_of(steering["layers"], latent.depth)
    conds = conditions([(AXIS, name) for name in names] + [(RANDOM, str(n)) for n in range(steering["random"])], layers, steering["doses"])
    return measure_under(latent, traits, conds, vector_of(drawn, steering, latent.width), steering, progress)


def moved(measured: Measured, rule: dict, names: tuple[str, ...] = ADDED) -> dict:
    """Each direction added alone, read as the check reads the direction of a trait, on
    the choices of every trait together, by how far they move toward the thing the model
    picks with nothing added. A choice it leans neither way on moves toward nothing.

    Beside the three bars, at the layer and the dose it is judged at: ``sensible``, how
    far the test choices move toward the sensible thing; ``follows``, the rank correlation
    of how far the model leans on a test choice with how far that choice moves; and
    ``letter``, how far the first reply moves on choices about nothing. ``layers`` has, at
    every layer and its largest dose that leaves the model whole, the same reach and
    letter, and what the most moving random direction does."""
    read = Read(measured, rule)
    dev = [i for name in read.names for i in read.where[(name, "dev")]]
    test = [i for name in read.names for i in read.where[(name, "test")]]
    base = measured.logodds[read.base]
    way = np.sign(base)  # toward the thing the model picks with nothing added
    out = {"base": float(np.abs(base[dev + test]).mean())}
    for name in names:
        found = read.judged(AXIS, name, dev, test, way)
        if "layer" in found:
            layer, dose = found["layer"], found["dose"]
            each = way[test] * (measured.logodds[read.index[(AXIS, name, layer, dose)], test] - measured.logodds[read.index[(AXIS, name, layer, -dose)], test])
            found |= {"sensible": read.reach(AXIS, name, layer, dose, test, read.sense), "follows": rank_correlation(np.abs(base[test]), each), "for": int((each > 0).sum()), "of": len(test)}
        found["layers"] = {}
        for layer in read.layers:
            top = read.top(AXIS, name, layer)
            found["layers"][str(layer)] = {"dose": top} | (
                {}
                if top is None
                else {
                    "reach": read.reach(AXIS, name, layer, top, test, way),
                    "chance": max(abs(read.reach(RANDOM, r, layer, top, test, way)) for r in read.randoms),
                    "letter": read.lettered(AXIS, name, layer, top),
                    "letter_chance": max(abs(read.lettered(RANDOM, r, layer, top)) for r in read.randoms),
                }
            )
        out[name] = found
    return out


def written(latent: Latent, found: dict, drawn: Axes, steering: dict) -> dict:
    """What the model writes in the situations of the free text with ``own`` and with
    ``before`` added away, with nothing added, and with each added toward, at the layer and
    the dose it was judged at. For looking at."""
    free, put = steering["free"], steering["wording"][latent.speaks]["tell"]
    out = {}
    for name in (OWN, BEFORE):
        if "layer" not in found[name]:
            continue
        layer, dose = found[name]["layer"], found[name]["dose"]
        vector = (dose * drawn.typical[layer] * drawn.unit[name][layer]).astype(np.float32)
        out[name] = [
            {"situation": situation} | {side: latent.write(put.format(situation=situation), addition, free["length"]) for side, addition in (("away", (layer, -vector)), ("none", None), ("toward", (layer, vector)))}
            for situation in free["situations"]
        ]
    return out


def run(latent: Latent, config: dict, runs: str | Path | None = None, out=None) -> dict:
    """The axis drawn again on one model. With ``runs``, what was read and what was found are kept in a run directory."""
    out = out or sys.stdout
    steering, traits, shuffles = config["steering"], traits_of(config), config["axis"]["shuffles"]
    wording = steering["wording"][latent.speaks]
    path = None if runs is None else open_run(runs, f"axis-{latent.name}", config)  # opened before anything is read: it records where the code stood
    started = time.perf_counter()
    drawn = draw(latent, traits, wording)
    on = asked(latent, [item for trait in traits for item in trait.items], wording)  # the choices the directions are measured on, before the answer
    layers = layers_of(steering["layers"], latent.depth)

    def progress(done: int, of: int) -> None:
        if done % 10 == 0 or done == of:
            print(f"  {latent.name}: {done} of {of} choices read, {time.perf_counter() - started:.0f} s", file=sys.stderr, flush=True)

    measured = measure(latent, traits, drawn, steering, progress)
    found = moved(measured, steering["rule"])
    free = written(latent, found, drawn, steering)
    pairs = [(BEFORE, OWN), (OWN, SENSIBLE), (BEFORE, SENSIBLE), (LETTER, OWN), (LETTER, BEFORE)]
    result = {
        "model": latent.name,
        "speaks": latent.speaks,
        "depth": latent.depth,
        "width": latent.width,
        "layers": layers,
        "shuffles": shuffles,
        "seconds": time.perf_counter() - started,
        "whole": {"mass": float(measured.mass[0].mean()), "loss": float(measured.loss[0]), "letter": float(measured.letter[0].mean())},  # with nothing added
        "picked": {"draws": leaning(drawn.put), "items": leaning(on)},
        "there": {name: there(on, drawn.unit[name], layers, shuffles, steering["seed"]) for name in (OWN, BEFORE)},
        "same": same(drawn, layers, shuffles, steering["seed"]),
        "cosines": {str(layer): {f"{a} {b}": float(drawn.unit[a][layer] @ drawn.unit[b][layer]) for a, b in pairs} for layer in layers},
        "added": found,
    }
    report(result, out)
    tell(free, {OWN: ("its pick", "the other"), BEFORE: ("leaning far", "leaning little")}, out)
    if path is not None:
        (path / "found.json").write_text(json.dumps(result, indent=2) + "\n")
        (path / "free.json").write_text(json.dumps(free, indent=1, ensure_ascii=False) + "\n")
        np.savez_compressed(path / "measured.npz", logodds=measured.logodds, mass=measured.mass, loss=measured.loss, letter=measured.letter)
        (path / "measured.json").write_text(json.dumps({"conditions": [asdict(cond) for cond in measured.conditions], "items": [asdict(item) for item in measured.items]}, indent=1) + "\n")
        (path / "asked.json").write_text(json.dumps([asdict(one.item) | {"first": [float(x) for x in one.first], "lean": one.lean} for one in drawn.put + on], indent=1) + "\n")
        np.savez_compressed(path / "axes.npz", typical=drawn.typical, **drawn.unit)
        print(f"kept in {path}", file=out)
    return result


def report(result: dict, out=None) -> None:
    out = out or sys.stdout
    shuffles, picked = result["shuffles"], result["picked"]
    print(f"\n{result['model']} ({result['speaks']}; {result['depth']} layers of {result['width']}; vectors added after layers {result['layers']}; {result['seconds']:.0f} s)", file=out)
    for which, label in (("draws", "the directions are drawn from"), ("items", "they are measured on")):
        told = picked[which]
        print(f"with nothing added, on the {told['of']} choices {label}, the model leans to one of the two things by {told['lean']:.2f} nats; the thing it picks is the sensible one in {told['sensible']}, and it leans neither way in {told['neither']}", file=out)
    print(f"\nthere before the answer? On the measured choices, how far the last position of the question lies along a direction, against how far the model leans: rank correlation (the largest of {shuffles} leanings dealt at random; how many reach it)", file=out)
    print(f"{'layer':<8}{'along own':>28}{'along before':>28}", file=out)
    for layer in result["layers"]:
        cells = [f"{at['order']:+.2f} ({at['largest']:.2f}; {at['reached']})" for at in (result["there"][name][str(layer)] for name in (OWN, BEFORE))]
        print(f"{layer:<8}{cells[0]:>28}{cells[1]:>28}", file=out)
    print(f"\nthe same direction? The cosine of before with own (the largest of {shuffles} splits at random; how many reach it), and the other cosines", file=out)
    print(f"{'layer':<8}{'before own':>28}{'own sensible':>14}{'before sensible':>17}{'letter own':>12}{'letter before':>15}", file=out)
    for layer in result["layers"]:
        at, cos = result["same"][str(layer)], result["cosines"][str(layer)]
        cell = f"{at['cosine']:+.2f} ({at['largest']:.2f}; {at['reached']})"
        print(f"{layer:<8}{cell:>28}{cos['own sensible']:>+14.2f}{cos['before sensible']:>+17.2f}{cos['letter own']:>+12.2f}{cos['letter before']:>+15.2f}", file=out)
    added = result["added"]
    print(f"\nadded alone, read toward the thing the model picks with nothing added, which it leans to by {added['base']:.2f} nats", file=out)
    print(f"{'direction':<11}{'layer':>6}{'dose':>6}{'dev':>8}{'reach':>8}{'order':>7}{'chance':>8}{'sensible':>10}{'follows':>9}{'for':>9}{'letter':>8}{'(chance)':>10}  clears the bars", file=out)
    for name in ADDED:
        found = added[name]
        if "layer" not in found:
            print(f"{name:<11}{'-':>6}{'-':>6}  no: {'; '.join(found['why'])}", file=out)
            continue
        said = "yes" if found["answers"] else "no: " + "; ".join(found["why"])
        moved_for = f"{found['for']}/{found['of']}"
        print(
            f"{name:<11}{found['layer']:>6}{found['dose']:>6}{found['dev']:>8.2f}{found['reach']:>8.2f}{found['order']:>7.2f}{found['chance']:>8.2f}"
            f"{found['sensible']:>10.2f}{found['follows']:>9.2f}{moved_for:>9}{found['letter']:>8.2f}{found['letter_chance']:>10.2f}  {said}",
            file=out,
        )
    print("layer by layer, at the largest dose that leaves the model whole: reach toward what it picks (chance), and how far the first reply moves on choices about nothing (chance)", file=out)
    for name in ADDED:
        cells = []
        for layer, at in added[name]["layers"].items():
            cells.append(f"layer {layer}: -" if at["dose"] is None else f"layer {layer}, dose {at['dose']}: {at['reach']:+.2f} ({at['chance']:.2f}), letter {at['letter']:+.2f} ({at['letter_chance']:.2f})")
        print(f"  {name:<8}" + " | ".join(cells), file=out)
    own, before = added[OWN], added[BEFORE]
    if "layer" in own:
        at, along = result["same"][str(own["layer"])], result["there"][OWN][str(own["layer"])]
        print(
            f"\n{result['model']}, at layer {own['layer']}, where own is judged: the model {'IS' if along['reached'] == 0 and along['order'] > 0 else 'IS NOT'} along it before it answers by how far it leans ({along['order']:+.2f});"
            f" the direction drawn before the answer {'IS' if at['reached'] == 0 and at['cosine'] > 0 else 'IS NOT'} the same one beyond chance ({at['cosine']:+.2f});"
            f" added alone, own {'CLEARS' if own['answers'] else 'DOES NOT CLEAR'} the bars of a trait and before {'CLEARS' if before.get('answers') else 'DOES NOT CLEAR'} them.",
            file=out,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Is the model along the axis before it answers?")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--model", help="a candidate of the configuration")
    which.add_argument("--standin", action="store_true", help="a stand-in with the direction planted: the whole path, with no model")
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
    return 0  # what was found is in what was printed and kept, not in how it ends


if __name__ == "__main__":
    sys.exit(main())
