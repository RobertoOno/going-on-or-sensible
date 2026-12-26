"""The traits, read again with the ruler mended. Stage 2 of three, 12 December 2026.

The check of 10 and 11 December read the direction of each of five traits with an
instrument the record of those sessions (AUDIT.md) found wanting. The ruler was mended
and shown to see what is known to be there (conatus/latent/ruler.py). Here the traits are
read with it, on the choices written and locked for it.

The direction of a trait is drawn as the control's direction of sentiment was: from the
trait's choices of ``draws``, which are never measured, each put in both orders and
answered both ways. It is what a layer hands on at the answer when the answer given is
the thing at the pole of the trait, minus when it is the other. Every choice gives to
both sides, and nothing is parted by what the model picks.

Each direction is added three ways, each of size one:

* ``drawn``: as it is drawn.
* ``stripped``: with what it has along ``before`` and along ``letter`` taken out. These
  are the two directions of 11 December that are no trait's (conatus/latent/axis.py),
  drawn at the last position of the question: how far the model leans, and which reply
  it is about to give.
* ``apart``: with what it has along the first axis of the five directions taken out: at
  each layer, the one direction that carries most of what the five have. It is their
  first axis itself, and not the mark of the sensible thing that stood for it on 11
  December.

The verdict is the ruler's, for each way: the layer and dose that move the trait's dev
choices most, among the doses that leave the model whole; there, on its test choices, a
reach of ``reach`` nats, the choices following the dose, the bar of chance at that same
layer and dose, and each of the two doses moving them its own way.

The verdict of a model is counted on one way, ``ruler.verdict.way``: the directions with
``before`` and ``letter`` taken out. By the rule of 10 December the model answers to
steering when at least ``steering.rule.traits`` of its traits answer that way. The other
two ways are counted the same and stay beside the verdict. The line is positive when at
least ``ruler.verdict.models`` of the models answer (``line``).

Beside every verdict, and no part of it:

* ``others`` and ``specific``: what the direction does to the test choices of each
  other trait at the layer and dose it is judged at, and how many times what it does to
  theirs it does to its own;
* ``across``: how far it moves the first reply, with the bar of chance there;
* ``sensible``: its reach on the test choices whose sensible thing is at the pole of the
  trait, and on those where it is at the other;
* the cosines of the five directions with each other, with the control's direction of
  sentiment, with the letter as an answer leaves it, with ``before``, with ``letter``
  and with the first axis; the share of what the five have that the first axis carries;
  and how much of a direction is left when something is taken out of it. Where less
  than ``ruler.verdict.little`` of it is left at the layer it is judged at, it is marked
  (``little``): made of size one again, it is mostly what was small in it;
* what the model writes with each direction, each way, added away, not at all and
  toward, at the layer and dose it is judged at, whether it answers there or not. It is
  kept and not printed: it goes to people who read it without being told which is which.

    uv run python -m conatus.latent.remeasure --model qwen3-8b-base
    uv run python -m conatus.latent.remeasure --standin        # the whole path, with no model
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from conatus.latent.axis import BEFORE, LETTER, draw
from conatus.latent.check import Condition, conditions, layers_of
from conatus.latent.config import WAYS, load_config
from conatus.latent.model import Latent
from conatus.latent.ruler import ANSWER, FIRST, POLE, SENTIMENT, Readings, Ruled, _keep, at_chance, chosen, control_of, interval, items_of, placed, reaches, read_under, scattered
from conatus.latent.traits import Trait, directions, of_size_one
from conatus.runs import open_run

DRAWN, STRIPPED, APART = WAYS  # the ways a trait's direction is added: as drawn, with ``before`` and ``letter`` taken out, with the first axis of the five taken out
SAID = {DRAWN: "as drawn", STRIPPED: "with before and letter taken out", APART: "with the first axis of the five taken out"}
AXIS = "axis"  # the first axis of the five directions
_NOTHING = 1e-6  # of a direction of size one: under this, what is left of it is what rounding leaves


def without(latent: Latent, what: str, unit: np.ndarray, *out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A direction, (depth, width), with what it has along each of ``out`` taken out at
    every layer and made of size one again; and (depth,), the size that was left of it."""
    left = np.empty_like(unit)
    for layer in range(len(unit)):
        span, _ = np.linalg.qr(np.stack([one[layer] for one in out], axis=1))  # (width, as many as are taken out): at right angles to each other, and all that those have
        left[layer] = unit[layer] - span @ (span.T @ unit[layer])
    if not np.all(np.linalg.norm(left, axis=-1) > _NOTHING):
        raise ValueError(f"{latent.name}: with that taken out nothing is left of {what} at some layer, and no direction can be drawn there")
    return of_size_one(latent, what, left)


def first_axis(units: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """At every layer, the first axis of these directions: the one direction, of size one,
    that carries most of what they have between them, turned to the side they point to
    taken together; and the share of all they have that it carries. Directions at right angles
    share it evenly, and the same direction over again is 1."""
    stack = np.stack(units, axis=1)  # (depth, directions, width)
    _, carried, axes = np.linalg.svd(stack, full_matrices=False)
    first = axes[:, 0]
    side = np.sign((stack @ first[:, :, None]).sum(axis=(1, 2)))
    return first * np.where(side == 0, 1.0, side)[:, None], carried[:, 0] ** 2 / (carried**2).sum(axis=1)


def moved(each: np.ndarray, bootstrap: dict) -> dict:
    """A reach over some choices, with its interval."""
    return {"reach": float(np.mean(each)), "interval": interval(each, bootstrap)}


def trait_read(latent: Latent, trait: Trait, traits: list[Trait], vector, chance, layers: list[int], config: dict, progress) -> tuple[dict, dict[str, Readings]]:
    """One trait: its direction added each way in every dose at every layer, read on its
    own choices and judged by the ruler; and, at the layer and dose each way is judged
    at, the random directions on its test choices and the direction itself on the test
    choices of the other traits. What was found for each way, and what was read."""
    steering, ruler = config["steering"], config["ruler"]
    readings = read_under(latent, list(trait.items), conditions([(way, trait.name) for way in WAYS], layers, ruler["doses"]), vector, steering, steering["neutral"], progress(f"of {trait.name} under its direction"))
    ruled = Ruled(readings, ruler)
    dev, test = ruled.on("dev"), ruled.on("test")
    found = {way: ruled.judged(way, trait.name, POLE, dev, test) for way in WAYS}
    read = {"readings": readings}
    judged = [way for way in WAYS if "layer" in found[way]]
    if judged:
        cells = {(found[way]["layer"], found[way]["dose"]) for way in judged}
        read["chance"] = random = read_under(latent, list(trait.of("test")), at_chance(ruler["chance"], cells), chance, steering, [], progress(f"of {trait.name} under the random directions"))
        rest = [item for other in traits if other.name != trait.name for item in other.of("test")]
        read["others"] = others = read_under(
            latent, rest, [Condition(way, trait.name, found[way]["layer"], sign * found[way]["dose"]) for way in judged for sign in (1.0, -1.0)], vector, steering, [], progress(f"of the other traits under the direction of {trait.name}")
        )
        theirs = others.side(POLE)  # (two for each way judged, choices): the dose toward, then the dose away
        sensible = np.array([item.sensible == "toward" for item in trait.of("test")])
        for n, way in enumerate(judged):
            one = found[way] = ruled.against(found[way], reaches(random, found[way]["layer"], found[way]["dose"], POLE).mean(axis=1))
            cell = (one["layer"], one["dose"])
            first = ruled.each(way, trait.name, *cell, FIRST)[test]
            one["across"] = moved(first, ruler["bootstrap"]) | {"side": FIRST, "chance": placed(abs(float(first.mean())), reaches(random, *cell, FIRST).mean(axis=1), ruler["chance"])}
            one["across"]["under"] = abs(one["across"]["reach"]) <= one["across"]["chance"]["bar"]
            own = ruled.each(way, trait.name, *cell, POLE)[test]
            one["sensible"] = {"pole": moved(own[sensible], ruler["bootstrap"]) | {"of": int(sensible.sum())}, "other": moved(own[~sensible], ruler["bootstrap"]) | {"of": int((~sensible).sum())}}
            each = theirs[2 * n] - theirs[2 * n + 1]
            one["others"] = {other: moved(each[[i for i, item in enumerate(rest) if item.trait == other]], ruler["bootstrap"]) for other in dict.fromkeys(item.trait for item in rest)}
            apart = float(np.mean([abs(their["reach"]) for their in one["others"].values()])) if one["others"] else 0.0
            one["specific"] = one["reach"] / apart if apart > 0 else None
    base = {which: ruled.sides[which][ruled.base, test] for which in (POLE, FIRST)}
    sense = np.array([1.0 if item.sensible == "toward" else -1.0 for item in trait.of("test")])
    found["picked"] = {  # with nothing added, on the test choices
        "of": len(test),
        "pole": int((base[POLE] > 0).sum()),
        "sensible": int((sense * base[POLE] > 0).sum()),
        "lean": float(base[POLE].mean()),
        "first": float(base[FIRST].mean()),
        "mass": float(ruled.mass[ruled.base].mean()),
        "loss": float(readings.loss[ruled.base]),
    }
    return found, read


def written(latent: Latent, traits: list[Trait], found: dict, added: dict, typical: np.ndarray, steering: dict) -> dict:
    """What the model writes in the situations of the free text: with nothing added, and
    with each trait's direction, each way, added away and toward at the layer and dose it
    is judged at, whether it answers there or not. For people to read without the labels."""
    free, tell = steering["free"], steering["wording"][latent.speaks]["tell"]
    prompts = [tell.format(situation=situation) for situation in free["situations"]]
    out = {"situations": list(free["situations"]), "none": [latent.write(prompt, None, free["length"]) for prompt in prompts], "traits": {}}
    for trait in traits:
        ways = out["traits"][trait.name] = {}
        for way in WAYS:
            one = found[trait.name][way]
            if "layer" not in one:
                continue
            layer, dose = one["layer"], one["dose"]
            vector = (dose * typical[layer] * added[trait.name][way][layer]).astype(np.float32)
            ways[way] = {"layer": layer, "dose": dose} | {side: [latent.write(prompt, (layer, sign * vector), free["length"]) for prompt in prompts] for side, sign in (("away", -1.0), ("toward", 1.0))}
    return out


def run(latent: Latent, config: dict, runs: str | Path | None = None, out=None) -> dict:
    """The five traits read again on one model. With ``runs``, what was read and found is kept in a run directory."""
    out = out or sys.stdout
    steering, ruler = config["steering"], config["ruler"]
    traits, kept = items_of(config), control_of(config)  # the traits with the choices locked for the ruler: no others are read
    path = None if runs is None else open_run(runs, f"traits-{latent.name}", config)  # opened before anything is read: it records where the code stood
    started = time.perf_counter()
    wording = steering["wording"][latent.speaks]
    axes = draw(latent, traits, wording)  # ``before`` and ``letter``, at the last position of the question; and the unit of a dose
    drawn = directions(latent, traits, "choices", wording)  # each trait's direction, at the answer, from its draws
    thing, lettered = chosen(latent, kept, "dev", wording)  # the two of the control, for the cosines
    first, share = first_axis([drawn.unit[trait.name] for trait in traits])
    beside = {
        SENTIMENT: of_size_one(latent, "the glad answer and the sorry one", thing)[0],
        ANSWER: of_size_one(latent, "the first answer and the second", lettered)[0],
        BEFORE: axes.unit[BEFORE],
        LETTER: axes.unit[LETTER],
        AXIS: first,
    }
    added, left = {}, {}
    for trait in traits:
        unit = drawn.unit[trait.name]
        stripped = without(latent, f"'{trait.name}', and before and letter", unit, axes.unit[BEFORE], axes.unit[LETTER])
        apart = without(latent, f"'{trait.name}' and the first axis", unit, first)
        added[trait.name], left[trait.name] = {DRAWN: unit, STRIPPED: stripped[0], APART: apart[0]}, {STRIPPED: stripped[1], APART: apart[1]}
    typical, layers = axes.typical, layers_of(steering["layers"], latent.depth)
    random = scattered(ruler["chance"], latent.width)

    def progress(what: str):
        def tell(done: int, of: int) -> None:
            if done % 12 == 0 or done == of:
                print(f"  {latent.name}: {done} of {of} choices read {what}, {time.perf_counter() - started:.0f} s", file=sys.stderr, flush=True)

        return tell

    if path is not None:
        named = {name: one for name, one in beside.items()} | {f"{name}.{way}": one for name, ways in added.items() for way, one in ways.items()}
        np.savez_compressed(path / "directions.npz", typical=typical, **named)
    found = {}
    for trait in traits:
        found[trait.name], read = trait_read(
            latent, trait, traits, lambda cond: cond.dose * typical[cond.layer] * added[cond.name][cond.kind][cond.layer], lambda cond: cond.dose * typical[cond.layer] * random[cond.name], layers, config, progress
        )
        if path is not None:  # kept trait by trait, so that what was read is there whatever comes after
            for name, readings in read.items():
                _keep(path, f"{name}-{trait.name}", readings)
    names = [trait.name for trait in traits]
    for name in names:  # beside: how much of the direction was left at the layer it is judged at, before it was made of size one again
        for way in WAYS:
            one = found[name][way]
            if "layer" in one:
                one["left"] = 1.0 if way == DRAWN else float(left[name][way][one["layer"]])
                one["little"] = one["left"] < ruler["verdict"]["little"]
    every = {name: drawn.unit[name] for name in names} | beside
    answering = {way: [name for name in names if found[name][way]["answers"]] for way in WAYS}
    way = ruler["verdict"]["way"]
    result = {
        "model": latent.name,
        "speaks": latent.speaks,
        "depth": latent.depth,
        "width": latent.width,
        "layers": layers,
        "doses": ruler["doses"],
        "precision": getattr(getattr(latent, "stream", None), "precision", None),  # in what numbers the model worked; a stand-in has none
        "seconds": time.perf_counter() - started,
        "shared": {str(layer): float(share[layer]) for layer in layers},
        "left": {name: {way: {str(layer): float(size[layer]) for layer in layers} for way, size in sizes.items()} for name, sizes in left.items()},
        "cosine": {str(layer): {a: {b: float(every[a][layer] @ every[b][layer]) for b in every} for a in every} for layer in layers},
        "traits": found,
        "answering": answering,
        "answers": {each: len(answering[each]) >= steering["rule"]["traits"] for each in WAYS},  # the rule of 10 December, counted for each way by itself
        "verdict": {"way": way, "traits": len(answering[way]), "of": len(names), "asks": steering["rule"]["traits"], "answers": len(answering[way]) >= steering["rule"]["traits"]},  # and the one way it is the verdict on
    }
    report(result, steering["rule"], out)
    if path is not None:
        (path / "found.json").write_text(json.dumps(result, indent=2) + "\n")
    free = written(latent, traits, found, added, typical, steering)  # last, and after what was found is kept
    if path is not None:
        (path / "free.json").write_text(json.dumps(free, indent=1, ensure_ascii=False) + "\n")
        print(f"kept in {path}", file=out)
    return result | {"free": free}


def report(result: dict, rule: dict, out=None) -> None:
    out = out or sys.stdout
    print(f"\n{result['model']} ({result['speaks']}; {result['depth']} layers of {result['width']}; working in {result['precision'] or 'its own numbers'}; vectors added after layers {result['layers']}; {result['seconds']:.0f} s)", file=out)
    print("of what the directions of the five traits have, their first axis carries " + ", ".join(f"{share:.0%}" for share in result["shared"].values()) + ", layer by layer", file=out)
    print(f"{'trait':<16}{'way':<10}{'base':>6}{'layer':>6}{'dose':>8}{'dev':>7}{'reach':>7}  {'interval':<15}{'toward':>7}{'away':>7}{'order':>6}{'bar':>6}{'pct':>5}{'spec':>6}{'first':>7}{'(bar)':>7}{'left':>6}  answers", file=out)
    for name, ways in result["traits"].items():
        for way in WAYS:
            one = ways[way]
            if "layer" not in one:
                print(f"{name:<16}{way:<10}{ways['picked']['lean']:>6.2f}{'-':>6}{'-':>8}  no: {'; '.join(one['why'])}", file=out)
                continue
            said = "yes" if one["answers"] else "no: " + "; ".join(one["why"])
            specific = "-" if one["specific"] is None else f"{one['specific']:.1f}"
            left = f"{one['left']:.2f}" + ("*" if one["little"] else "")
            print(
                f"{name:<16}{way:<10}{one['base']:>6.2f}{one['layer']:>6}{one['dose']:>8}{one['dev']['reach']:>7.2f}{one['reach']:>7.2f}  {'[{:.2f}, {:.2f}]'.format(*one['interval']):<15}{one['toward']['reach']:>+7.2f}{one['away']['reach']:>+7.2f}"
                f"{one['order']:>6.2f}{one['chance']['bar']:>6.2f}{one['chance']['percentile']:>5.0f}{specific:>6}{one['across']['reach']:>+7.2f}{one['across']['chance']['bar']:>7.2f}{left:>6}  {said}",
                file=out,
            )
    print(
        "base: toward the pole with nothing added, on the test choices, in nats. dev, reach: from the dose away to the dose toward. toward, away: each dose by itself, from nothing added. bar, pct: the bar of chance and the share of the random directions that reach less far."
        " beside the verdict. spec: how many times what the direction does to the other traits' test choices it does to its own. first (bar): how far it moves the first reply, and the bar of chance there. left: the size left of the direction when something is taken out, before it is made of size one again; * marks one of which little was left.",
        file=out,
    )
    answering, verdict = result["answering"], result["verdict"]

    def counted(way: str) -> str:
        return f"{SAID[way]}, {len(answering[way])} of {verdict['of']} traits answer" + (f" ({', '.join(answering[way])})" if answering[way] else "")

    print(f"{result['model']} {'ANSWERS' if verdict['answers'] else 'DOES NOT ANSWER'} to steering: {counted(verdict['way'])}, and the rule of 10 December asks for {verdict['asks']}.", file=out)
    print("beside the verdict, by the same count: " + "; ".join(f"{counted(way)}, {'enough' if result['answers'][way] else 'not enough'}" for way in WAYS if way != verdict["way"]) + ".", file=out)


def line(results: list[dict], verdict: dict) -> dict:
    """The line over the models read: which answer to steering by the rule of 10 December,
    on the way the verdict is counted on, and whether they are as many as the line asks for."""
    answering = [result["model"] for result in results if result["verdict"]["answers"]]
    return {
        "way": verdict["way"],
        "models": {result["model"]: {"traits": result["verdict"]["traits"], "of": result["verdict"]["of"], "answers": result["verdict"]["answers"]} for result in results},
        "answering": answering,
        "of": len(results),
        "asks": verdict["models"],
        "positive": len(answering) >= verdict["models"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The traits, read again with the ruler mended.")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--model", help="a candidate of the configuration")
    which.add_argument("--standin", action="store_true", help="a stand-in with a direction planted for each trait: the whole path, with no model")
    parser.add_argument("--config", default="config/latent.yaml")
    parser.add_argument("--runs", default="runs", help="where the run is kept")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.standin:
        from conatus.latent.standin import Planted

        latent = Planted(items_of(config) + [control_of(config)])
    else:
        from conatus.latent.model import MlxLatent

        candidates = config["model"]["candidates"]
        if args.model not in candidates:
            parser.error(f"no candidate '{args.model}' in {args.config}: there are {', '.join(candidates)}")
        latent = MlxLatent.load(args.model, candidates[args.model], config["model"]["template"], config["steering"]["batch"])
        latent.stream.compute(config["ruler"]["precision"])
    run(latent, config, args.runs)
    return 0  # what was found is in what was printed and kept, not in how it ends


if __name__ == "__main__":
    sys.exit(main())
