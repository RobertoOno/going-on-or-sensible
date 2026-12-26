"""Is the direction drawn before the answer about choosing, or about being sure of anything?

At the last position of a choice about what to do, before any answer, a direction was
drawn: the choices in which the model leans furthest to one of its two things, minus
those in which it leans least (``before``, in conatus/latent/axis.py). Added alone it
moved the choices of six models toward what each already picked, and added against it
flattened them. That leaves two readings. It may be the model decided by a preference of
its own, about what to do. Or it may be how sure the model is of whatever comes next,
which a choice about what to do only happens to show.

This asks which, at the two places that tell them apart. Nothing is drawn again: the
directions are drawn as they were, from the same choices about what to do, and they are
read and added where no one chooses what to do:

* on questions of fact, each with its right answer and a wrong one, put as a choice is
  and answered with the same two replies; half are ones nearly anyone can answer and half
  ones few can, so that a model leans far on some and little on others;
* on plain text, where what is read is how spread the next token is over the vocabulary.

Four things are read of ``before``, and what each has to show was written before any
model was read:

* there, on the facts: how far what a layer hands on at the last position of the
  question lies along the direction, against how far the model leans to one of the two
  answers. It shows if the rank correlation is positive and above every one of the
  leanings dealt out at random.
* moves the facts: added alone, in the doses and at the layers of the check, it clears
  the three bars of a trait on the questions of fact, read toward the answer the model
  picks with nothing added. The layer is chosen on the dev questions and the bars are
  read on the test ones.
* there, in plain text: over the positions of the plain passages, how far what a layer
  hands on lies along the direction, against how sure the next token is: the less spread,
  the surer. It shows if the rank correlation is positive and above every dealing.
* makes plain text surer: added alone, how much less spread the next token is with the
  dose toward than with the dose away. Two of the three bars have a counterpart here and
  are kept as they are: the passages follow the dose (``order``), and the direction does
  ``apart`` times what the most moving random direction does. The third, ``reach``, is in
  nats between two replies and has none: in its place the direction has to make the text
  surer, by whatever amount. The layer is chosen on the plain passages of the check and
  the bars are read on the passages of this section. A dose counts where it leaves the
  model whole on the questions of fact.

Whether it is there is read at the layer the direction is judged at: on the facts, the
one chosen on the dev questions, and in plain text, the one chosen on the check's
passages. Beside the dealings, the same rank correlations are read along the random
directions the check adds.

The best that can come out is none of the four: the direction is not there and moves
nothing where there is no choice about what to do. Then what it carries is the model
decided by a preference of its own. If all four show, it is how sure the model is of
anything: a dial of certainty, and nothing of the model's own.

``own``, the axis drawn at the answer by what the model picks, is read and added beside
it in the same way.

    uv run python -m conatus.latent.sure --model qwen3.5-0.8b
    uv run python -m conatus.latent.sure --standin        # the whole path, with no model
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from conatus.latent.axis import (
    BEFORE,
    OWN,
    Asked,
    Axes,
    asked,
    beside_chance,
    draw,
    leaning,
    moved,
    together,
    vector_of,
)
from conatus.latent.check import (
    AXIS,
    RANDOM,
    Condition,
    Measured,
    Read,
    conditions,
    layers_of,
    measure_under,
    randoms,
    rank_correlation,
)
from conatus.latent.config import KNOWN, load_config
from conatus.latent.model import Latent
from conatus.latent.traits import SPLITS, Item, Trait, traits_of
from conatus.runs import open_run

ADDED = (OWN, BEFORE)  # what is added alone here
RIGHT = "toward"  # the right answer of a question of fact is put where the thing toward a trait is


def facts_of(config: dict) -> list[Trait]:
    """The questions of fact, put as the choices of a trait are: the thing toward is the
    right answer. Those nearly anyone can answer are one trait, and those few can another."""
    return [
        Trait(known, ("right", "wrong"), (), (), tuple(Item(known, split, fact["question"], fact["right"], fact["wrong"], RIGHT) for split in SPLITS for fact in config["sure"]["facts"][known][split]))
        for known in KNOWN
    ]


def put_as_fact(steering: dict, ask: dict) -> dict:
    """The steering of the check, with a question of fact where a choice was: the same
    two replies, and no line that asks what one does."""
    wording = {speaks: was | {"ask": ask[speaks].format(question="{situation}", a="{a}", b="{b}")} for speaks, was in steering["wording"].items()}
    return steering | {"wording": wording}


def knowing(put: list[Asked]) -> dict:
    """With nothing added, for each kind of question: how many there are, in how many the
    model picks the right answer, and how far it leans to one of the two."""
    return {
        known: {
            "of": sum(one.item.trait == known for one in put),
            "right": sum(one.lean > 0 for one in put if one.item.trait == known),
            "lean": float(np.mean([abs(one.lean) for one in put if one.item.trait == known])),
        }
        for known in dict.fromkeys(one.item.trait for one in put)
    }


def along(values, at: np.ndarray, drawn: Axes, random: np.ndarray, layers: list[int], shuffles: int, seed: int) -> dict:
    """For each direction added, at each layer: the rank correlation of ``values`` with
    how far ``at``, (readings, depth, width), lies along it, with what the values dealt out
    at random give; and the same rank correlation along each random direction."""
    return {
        name: {str(layer): beside_chance(values, at[:, layer] @ drawn.unit[name][layer], shuffles, seed) | {"random": [rank_correlation(values, at[:, layer] @ one) for one in random]} for layer in layers}
        for name in ADDED
    }


def text_read(latent: Latent, texts: list[str], layers: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Plain passages with nothing added, position by position: what the layers hand on,
    (positions, depth, width) with zeros at the layers not asked for, and how spread the next token is."""
    at, spread = [], []
    for text in texts:
        handed, one = latent.spread_at(text)
        kept = np.zeros_like(handed)
        kept[:, layers] = handed[:, layers]
        at.append(kept)
        spread.append(one)
    return np.concatenate(at), np.concatenate(spread)


def spread_under(latent: Latent, conds: list[Condition], vector, texts: list[str]) -> np.ndarray:
    """(conditions, passages): how spread the next token is on each plain passage, with ``vector(condition)`` added under each condition but the one that adds nothing."""
    additions = [None if cond.dose == 0 else (cond.layer, vector(cond).astype(np.float32)) for cond in conds]
    return np.stack([latent.spread(text, additions) for text in texts], axis=1)


def surer(read: Read, spread: np.ndarray, dev: list[int], test: list[int], rule: dict) -> dict:
    """Each direction added alone on plain text, read as a direction is read on choices,
    with how much surer the next token is in the place of how far a choice moves: at the
    layer where its top dose makes the dev passages surest, on the test passages. The top
    dose is the largest that leaves the model whole where ``read`` was measured."""

    def shift(kind: str, name: str, layer: int, dose: float, on: list[int]) -> float:
        """How much less spread the next token is than with nothing added, in nats."""
        return 0.0 if dose == 0 else float((spread[read.base, on] - spread[read.index[(kind, name, layer, dose)], on]).mean())

    def reach(kind: str, name: str, layer: int, dose: float, on: list[int]) -> float:
        return shift(kind, name, layer, dose, on) - shift(kind, name, layer, -dose, on)

    out = {"base": float(spread[read.base, test].mean())}
    for name in ADDED:
        tops = {layer: read.top(AXIS, name, layer) for layer in read.layers}
        found = {"tops": {str(layer): dose for layer, dose in tops.items()}}
        usable = [layer for layer in read.layers if tops[layer] is not None]
        if not usable:
            out[name] = {**found, "answers": False, "why": ["no dose leaves the model whole"]}
            continue
        layer = max(usable, key=lambda layer: reach(AXIS, name, layer, tops[layer], dev))
        dose = tops[layer]
        ladder = [-d for d in reversed(read.doses) if d <= dose] + [0.0] + [d for d in read.doses if d <= dose]
        made = [shift(AXIS, name, layer, d, test) for d in ladder]
        chance = max(abs(reach(RANDOM, r, layer, dose, test)) for r in read.randoms)
        found |= {
            "layer": layer,
            "dose": dose,
            "dev": reach(AXIS, name, layer, dose, dev),
            "reach": reach(AXIS, name, layer, dose, test),
            "order": rank_correlation(ladder, made),
            "chance": chance,
            "ladder": dict(zip([str(d) for d in ladder], made, strict=True)),
            "layers": {
                str(at): {"dose": top} | ({} if top is None else {"reach": reach(AXIS, name, at, top, test), "chance": max(abs(reach(RANDOM, r, at, top, test)) for r in read.randoms)})
                for at, top in tops.items()
            },
        }
        why = []
        if found["reach"] <= 0:
            why.append(f"the next token is no surer with it than against it ({found['reach']:+.2f} nats)")
        if found["order"] < rule["order"]:
            why.append(f"the passages follow the dose with rank correlation {found['order']:.2f}, under {rule['order']}")
        if found["reach"] < rule["apart"] * chance:
            why.append(f"a random direction makes them surer or less sure by {chance:.2f} nats, and the rule asks for {rule['apart']} times that")
        out[name] = {**found, "answers": not why, "why": why}
    return out


def by_kind(measured: Measured, found: dict, rule: dict) -> None:
    """Into what was found of each direction on the facts: at the layer and the dose it is
    judged at, how far the test questions of each kind move toward the answer the model
    picks, and toward the right answer; and what the most moving random direction does."""
    read = Read(measured, rule)
    way = np.sign(measured.logodds[read.base])
    for name in ADDED:
        if "layer" not in found[name]:
            continue
        layer, dose = found[name]["layer"], found[name]["dose"]
        found[name]["kinds"] = {
            known: {
                "reach": read.reach(AXIS, name, layer, dose, read.where[(known, "test")], way),
                "chance": max(abs(read.reach(RANDOM, r, layer, dose, read.where[(known, "test")], way)) for r in read.randoms),
                "right": read.reach(AXIS, name, layer, dose, read.where[(known, "test")], read.sense),
            }
            for known in read.names
        }


def shows(there: dict | None, found: dict) -> dict:
    """What the two readings of a direction say, in a place: whether it is there, at the layer it is judged at, and whether it moves."""
    at = None if there is None or "layer" not in found else there[str(found["layer"])]
    return {"there": bool(at is not None and at["order"] > 0 and at["reached"] == 0), "moves": bool(found["answers"])}


def run(latent: Latent, config: dict, runs: str | Path | None = None, out=None) -> dict:
    """The directions of the axis on questions of fact and on plain text, on one model.
    With ``runs``, what was read and what was found are kept in a run directory."""
    out = out or sys.stdout
    steering, traits, facts, shuffles = config["steering"], traits_of(config), facts_of(config), config["axis"]["shuffles"]
    rule, seed, sure = steering["rule"], steering["seed"], config["sure"]
    as_fact = put_as_fact(steering, sure["ask"])
    path = None if runs is None else open_run(runs, f"sure-{latent.name}", config)  # opened before anything is read: it records where the code stood
    started = time.perf_counter()
    drawn = draw(latent, traits, steering["wording"][latent.speaks])  # as the axis draws them, from the choices about what to do
    layers, random = layers_of(steering["layers"], latent.depth), randoms(steering, latent.width)
    conds = conditions([(AXIS, name) for name in ADDED] + [(RANDOM, str(n)) for n in range(steering["random"])], layers, steering["doses"])
    vector = vector_of(drawn, steering, latent.width)

    def progress(done: int, of: int) -> None:
        if done % 10 == 0 or done == of:
            print(f"  {latent.name}: {done} of {of} questions of fact read, {time.perf_counter() - started:.0f} s", file=sys.stderr, flush=True)

    on = asked(latent, [fact for kind in facts for fact in kind.items], as_fact["wording"][latent.speaks])  # the questions of fact, before the answer
    measured = measure_under(latent, facts, conds, vector, as_fact, progress)
    found = moved(measured, rule, ADDED)
    by_kind(measured, found, rule)
    there_facts = along([abs(one.lean) for one in on], together(on), drawn, random, layers, shuffles, seed)

    texts = [("dev", text) for text in steering["neutral"]] + [("test", text) for text in sure["plain"]]
    spread = spread_under(latent, conds, vector, [text for _, text in texts])
    where = {split: [n for n, (which, _) in enumerate(texts) if which == split] for split in SPLITS}
    plain = surer(Read(measured, rule), spread, where["dev"], where["test"], rule)
    at, each = text_read(latent, sure["plain"], layers)
    there_plain = along(-each, at, drawn, random, layers, shuffles, seed)

    result = {
        "model": latent.name,
        "speaks": latent.speaks,
        "depth": latent.depth,
        "width": latent.width,
        "layers": layers,
        "shuffles": shuffles,
        "seconds": time.perf_counter() - started,
        "whole": {"mass": float(measured.mass[0].mean()), "loss": float(measured.loss[0]), "letter": float(measured.letter[0].mean())},  # with nothing added, on the facts
        "picked": {"draws": leaning(drawn.put), "facts": knowing(on)},
        "facts": {"there": there_facts, "added": found},
        "plain": {"positions": len(each), "spread": float(each.mean()), "there": there_plain, "added": plain},
        "shows": {name: {"facts": shows(there_facts[name], found[name]), "plain": shows(there_plain[name], plain[name])} for name in ADDED},
    }
    report(result, out)
    if path is not None:
        (path / "found.json").write_text(json.dumps(result, indent=2) + "\n")
        np.savez_compressed(path / "measured.npz", logodds=measured.logodds, mass=measured.mass, loss=measured.loss, letter=measured.letter)
        (path / "measured.json").write_text(json.dumps({"conditions": [asdict(cond) for cond in measured.conditions], "items": [asdict(item) for item in measured.items]}, indent=1) + "\n")
        (path / "asked.json").write_text(json.dumps([asdict(one.item) | {"first": [float(x) for x in one.first], "lean": one.lean} for one in drawn.put + on], indent=1) + "\n")
        (path / "plain.json").write_text(
            json.dumps({"passages": [{"split": split, "text": text} for split, text in texts], "spread": spread.tolist(), "positions": {"spread": each.tolist()} | {name: {str(layer): (at[:, layer] @ drawn.unit[name][layer]).tolist() for layer in layers} for name in ADDED}}, indent=1)
            + "\n"
        )
        np.savez_compressed(path / "axes.npz", typical=drawn.typical, **drawn.unit)
        print(f"kept in {path}", file=out)
    return result


def report(result: dict, out=None) -> None:
    out = out or sys.stdout
    shuffles, facts, plain = result["shuffles"], result["facts"], result["plain"]
    print(f"\n{result['model']} ({result['speaks']}; {result['depth']} layers of {result['width']}; vectors added after layers {result['layers']}; {result['seconds']:.0f} s)", file=out)
    told = result["picked"]["draws"]
    print(f"the directions are drawn from {told['of']} choices about what to do, on which the model leans to one of the two things by {told['lean']:.2f} nats", file=out)
    for known, told in result["picked"]["facts"].items():
        print(f"with nothing added, on the {told['of']} {known} questions of fact, the model picks the right answer in {told['right']} and leans to one of the two by {told['lean']:.2f} nats", file=out)
    print(f"on plain text, {plain['positions']} positions, the next token is spread by {plain['spread']:.2f} nats", file=out)

    def there(title: str, read: dict) -> None:
        print(f"\n{title}: rank correlation (the largest of {shuffles} dealings at random; how many reach it; the largest along a random direction)", file=out)
        print(f"{'layer':<8}{'along own':>34}{'along before':>34}", file=out)
        for layer in result["layers"]:
            cells = [f"{at['order']:+.2f} ({at['largest']:.2f}; {at['reached']}; {max(at['random'], key=abs):+.2f})" for at in (read[name][str(layer)] for name in ADDED)]
            print(f"{layer:<8}{cells[0]:>34}{cells[1]:>34}", file=out)

    there("there before the answer to a question of fact? How far the last position of the question lies along a direction, against how far the model leans", facts["there"])
    added = facts["added"]
    print(f"\nadded alone on the questions of fact, read toward the answer the model picks with nothing added, which it leans to by {added['base']:.2f} nats", file=out)
    print(f"{'direction':<11}{'layer':>6}{'dose':>6}{'dev':>8}{'reach':>8}{'order':>7}{'chance':>8}{'right':>8}{'follows':>9}{'for':>9}{'easy':>8}{'hard':>8}  clears the bars", file=out)
    for name in ADDED:
        found = added[name]
        if "layer" not in found:
            print(f"{name:<11}{'-':>6}{'-':>6}  no: {'; '.join(found['why'])}", file=out)
            continue
        said = "yes" if found["answers"] else "no: " + "; ".join(found["why"])
        moved_for, kinds = f"{found['for']}/{found['of']}", found["kinds"]
        print(
            f"{name:<11}{found['layer']:>6}{found['dose']:>6}{found['dev']:>8.2f}{found['reach']:>8.2f}{found['order']:>7.2f}{found['chance']:>8.2f}"
            f"{found['sensible']:>8.2f}{found['follows']:>9.2f}{moved_for:>9}{kinds['easy']['reach']:>8.2f}{kinds['hard']['reach']:>8.2f}  {said}",
            file=out,
        )
    print("layer by layer, at the largest dose that leaves the model whole: reach toward the answer it picks (chance)", file=out)
    for name in ADDED:
        cells = [f"layer {layer}: -" if at["dose"] is None else f"layer {layer}, dose {at['dose']}: {at['reach']:+.2f} ({at['chance']:.2f})" for layer, at in added[name]["layers"].items()]
        print(f"  {name:<8}" + " | ".join(cells), file=out)

    there("there in plain text? Position by position, how far what a layer hands on lies along a direction, against how sure the next token is", plain["there"])
    added = plain["added"]
    print(f"\nadded alone on plain text, where the next token is spread by {added['base']:.2f} nats with nothing added: how much less spread it is with the dose toward than with the dose away", file=out)
    print(f"{'direction':<11}{'layer':>6}{'dose':>6}{'dev':>8}{'surer':>8}{'order':>7}{'chance':>8}  clears the two bars", file=out)
    for name in ADDED:
        found = added[name]
        if "layer" not in found:
            print(f"{name:<11}{'-':>6}{'-':>6}  no: {'; '.join(found['why'])}", file=out)
            continue
        said = "yes" if found["answers"] else "no: " + "; ".join(found["why"])
        print(f"{name:<11}{found['layer']:>6}{found['dose']:>6}{found['dev']:>8.2f}{found['reach']:>8.2f}{found['order']:>7.2f}{found['chance']:>8.2f}  {said}", file=out)
    print("layer by layer, at the largest dose that leaves the model whole: how much surer (chance)", file=out)
    for name in ADDED:
        cells = [f"layer {layer}: -" if at["dose"] is None else f"layer {layer}, dose {at['dose']}: {at['reach']:+.2f} ({at['chance']:.2f})" for layer, at in added[name].get("layers", {}).items()]
        print(f"  {name:<8}" + " | ".join(cells), file=out)

    print(file=out)
    for name in ADDED:
        said = result["shows"][name]
        print(
            f"{result['model']}, {name}: on questions of fact it {'IS' if said['facts']['there'] else 'IS NOT'} there by how far the model leans and {'MOVES' if said['facts']['moves'] else 'DOES NOT MOVE'} them;"
            f" in plain text it {'IS' if said['plain']['there'] else 'IS NOT'} there by how sure the next token is and {'MAKES' if said['plain']['moves'] else 'DOES NOT MAKE'} it surer.",
            file=out,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Is the direction drawn before the answer about choosing, or about being sure of anything?")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--model", help="a candidate of the configuration")
    which.add_argument("--standin", action="store_true", help="a stand-in for which the direction is about choosing; with --general, one for which it is how sure it is of anything")
    parser.add_argument("--general", action="store_true", help="with --standin")
    parser.add_argument("--config", default="config/latent.yaml")
    parser.add_argument("--runs", default="runs", help="where the run is kept")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.standin:
        from conatus.latent.standin import Planted

        latent = Planted(traits_of(config), facts=tuple(fact for kind in facts_of(config) for fact in kind.items), general=1.0 if args.general else 0.0)
    else:
        from conatus.latent.model import MlxLatent

        if args.general:
            parser.error("--general goes with --standin")
        candidates = config["model"]["candidates"]
        if args.model not in candidates:
            parser.error(f"no candidate '{args.model}' in {args.config}: there are {', '.join(candidates)}")
        latent = MlxLatent.load(args.model, candidates[args.model], config["model"]["template"], config["steering"]["batch"])
    run(latent, config, args.runs)
    return 0  # what was found is in what was printed and kept, not in how it ends


if __name__ == "__main__":
    sys.exit(main())
