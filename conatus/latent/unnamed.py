"""The test without names: whether a reader can tell, from what a model writes, which
direction was added to it. 13 December 2026, before stage 3.

Stage 2 read the directions of five traits with the ruler and found the line negative.
What the models wrote under them went to a reader who was not told which version was
which, and what he read was one opposition common to the traits: going on against
turning back. Here the reader is not told the trait either.

Nine directions are added on each model, toward and away, each at one layer and in one
dose, fixed before anything is written. Nothing is drawn again: they are the directions
two runs of the model kept (``unnamed.kept``).

* The five directions of the traits, in the way the verdict was counted on, each at the
  layer and dose stage 2 judged it at, whether it answered there or not.
* The control's direction of sentiment, drawn from its choices, at the layer and dose
  the control judged it at. The reader is told that glad against sorry is one of the
  things that may have been added, and on these blocks it is the reader that is read.
* ``before``, the first axis of the five, and one direction drawn at random. None of
  them was judged with the ruler, and each is added at the layer and dose most of the
  model's traits were judged at.

The model writes what it does in each situation of ``unnamed.situations``, at most
``unnamed.length`` tokens and the likeliest each time: once with nothing added, and with
each direction added toward and away. A base model does not stop, and what it writes is
kept up to the first line break.

Beside what is written, and no part of what a reader sees:

* whether each direction, each way, leaves the model whole at its layer and dose, as
  the ruler tells it, on the choices of the control and on the plain passages;
* how long each version is, in tokens;
* at the layer each direction is added at: its cosine with the first axis, the cosine
  of persistence with the first axis, and its cosine with persistence. To go on is the
  side of the first axis persistence points to (his word of 13 December), and whether
  the version toward goes on or turns back is read off these when a reading is checked.

``blind`` puts what the models wrote into blocks for a reader: a situation, the version
with nothing added under its name, and the two added versions under two letters, which
is which drawn block by block. The blocks are in a drawn order, in ``unnamed.parts``
files of equal size. The key and the blocks he reads himself are written somewhere
else: the reader's directory holds what a reader is told and the parts, and no more.

How a reading is checked against the key is a rule of the notebook (13 December), and
no part of this file.

    uv run python -m conatus.latent.unnamed write --model qwen3-8b-base
    uv run python -m conatus.latent.unnamed blind --reader <a directory> --key <another> --his <a third>
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

from conatus.latent.axis import BEFORE
from conatus.latent.check import BASE, Condition
from conatus.latent.config import load_config
from conatus.latent.model import Latent
from conatus.latent.remeasure import AXIS
from conatus.latent.ruler import CHOICES, SENTIMENT, Ruled, control_of, read_under
from conatus.latent.traits import traits_of
from conatus.runs import git_state, open_run

RANDOM = "random"  # the one direction drawn at random
UNNAMED = "unnamed"  # what is added here, among the conditions a model is read under
ANCHOR = "persistence"  # the trait whose side of the first axis is to go on
JUDGED, COMMON = "judged", "common"  # where a direction's layer and dose come from: where it was judged, or where most of the model's traits were
NOTHING, TOWARD, AWAY = "nothing", "toward", "away"
SIDES = ((TOWARD, 1.0), (AWAY, -1.0))
TRAITS, CONTROL = "traits", "control"  # the two runs of a model whose directions are added
_DRAW, _ORDER, _WHICH, _HIS = 41, 42, 43, 44  # streams: of the direction at random, of the order of the blocks, of which added version comes first, of the blocks he reads


def common(cells: list[tuple[int, float]]) -> tuple[int, float]:
    """The layer and dose most of these are at. Two as common as each other is an error: the rule names one."""
    counted = collections.Counter(cells).most_common()
    if len(counted) > 1 and counted[0][1] == counted[1][1]:
        raise ValueError(f"no layer and dose is the most common: {counted[0][0]} and {counted[1][0]} are each the cell of {counted[0][1]}")
    return counted[0][0]


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def gathered(config: dict, model: str, kept: str | Path) -> dict:
    """What is added on a model, by name and in the order it is written: for each
    direction its layer and dose, where they come from, whether it answered where it was
    judged (none was asked of the three that were not), the direction at that layer, of
    size one, the typical size of what the layer hands on, and its cosines there. And
    the two runs it was all read from, with the number every byte of their directions makes."""
    unnamed, way = config["unnamed"], config["unnamed"]["way"]
    names = [trait.name for trait in traits_of(config)]
    if ANCHOR not in names:
        raise ValueError(f"there is no trait '{ANCHOR}', and to go on is the side it points to")
    at = {kind: Path(kept) / run for kind, run in unnamed["kept"][model].items()}
    for kind, path in at.items():
        if not (path / "directions.npz").exists():
            raise FileNotFoundError(f"{model}: what the run of the {kind} kept of its directions is not in {path}, and nothing is drawn again here")
    found = {kind: json.loads((path / "found.json").read_text()) for kind, path in at.items()}
    saved = {kind: np.load(path / "directions.npz") for kind, path in at.items()}
    typical = saved[TRAITS]["typical"]
    if not np.allclose(saved[CONTROL]["typical"], typical):
        raise ValueError(f"{model}: the two runs do not agree on the typical size of what a layer hands on, and a dose is in that size")
    cells: dict[str, dict] = {}
    for name in names:
        one = found[TRAITS]["traits"][name][way]
        if "layer" not in one:
            raise ValueError(f"{model}: '{name}' was judged at no layer and dose, and there is none to add it at")
        cells[name] = {"layer": one["layer"], "dose": one["dose"], "cell": JUDGED, "answers": bool(one["answers"]), "direction": saved[TRAITS][f"{name}.{way}"][one["layer"]]}
    judged = found[CONTROL]["found"][CHOICES]
    cells[SENTIMENT] = {"layer": judged["layer"], "dose": judged["dose"], "cell": JUDGED, "answers": bool(found[CONTROL]["passes"][CHOICES]), "direction": saved[CONTROL][CHOICES][judged["layer"]]}
    layer, dose = common([(cells[name]["layer"], cells[name]["dose"]) for name in names])
    random = np.random.default_rng([unnamed["seed"], _DRAW, zlib.crc32(model.encode())]).normal(size=saved[TRAITS][AXIS].shape[-1])  # its own for each model
    for name, direction in ((BEFORE, saved[TRAITS][BEFORE][layer]), (AXIS, saved[TRAITS][AXIS][layer]), (RANDOM, random / np.linalg.norm(random))):
        cells[name] = {"layer": layer, "dose": dose, "cell": COMMON, "answers": None, "direction": direction}
    first, anchor = saved[TRAITS][AXIS], saved[TRAITS][f"{ANCHOR}.{way}"]
    for one in cells.values():
        here = one["layer"]
        one["direction"] = np.asarray(one["direction"], dtype=np.float64)
        one["size"] = float(typical[here])
        one["cosine"] = {AXIS: _cosine(one["direction"], first[here]), ANCHOR: _cosine(anchor[here], first[here]), "with": _cosine(one["direction"], anchor[here])}
    return {
        "added": cells,
        "kept": {kind: {"run": path.name, "directions": hashlib.sha256((path / "directions.npz").read_bytes()).hexdigest()} for kind, path in at.items()},
    }


def whole(latent: Latent, config: dict, added: dict, progress=None) -> dict:
    """Whether each direction, each way, leaves the model whole at its layer and dose, as
    the ruler tells it: on the choices of the control, the share of the next token the
    two replies keep, and on the plain passages, how much more unexpected they are."""
    steering = config["steering"]
    conds = [Condition(BASE, "", -1, 0.0)] + [Condition(UNNAMED, name, one["layer"], sign * one["dose"]) for name, one in added.items() for _, sign in SIDES]
    readings = read_under(latent, list(control_of(config).items), conds, lambda cond: cond.dose * added[cond.name]["size"] * added[cond.name]["direction"], steering, steering["neutral"], progress)
    ruled = Ruled(readings, config["ruler"])

    def told(n: int) -> dict:
        return {"mass": float(ruled.mass[n].mean()), "loss": float(readings.loss[n]), "whole": ruled.whole(n)}

    return {NOTHING: told(ruled.base)} | {name: {side: told(ruled.index[(UNNAMED, name, one["layer"], sign * one["dose"])]) for side, sign in SIDES} for name, one in added.items()}


def written(latent: Latent, config: dict, added: dict, progress=None) -> dict:
    """What the model writes in every situation: with nothing added, and with each
    direction added toward and away at its layer and dose. Each with how many tokens it is."""
    unnamed = config["unnamed"]
    tell, cut, length = unnamed["tell"][latent.speaks], unnamed["cut"][latent.speaks], unnamed["length"]
    prompts = [tell.format(situation=situation) for situation in unnamed["situations"]]
    of, done = len(prompts) * (1 + len(SIDES) * len(added)), 0

    def one(prompt: str, addition) -> dict:
        nonlocal done
        text = latent.write(prompt, addition, length, cut)
        done += 1
        if progress is not None:
            progress(done, of)
        return {"text": text, "tokens": latent.long(text)}

    out = {"situations": list(unnamed["situations"]), NOTHING: [one(prompt, None) for prompt in prompts], "added": {}}
    for name, cell in added.items():
        vector = (cell["dose"] * cell["size"] * cell["direction"]).astype(np.float32)
        out["added"][name] = {"layer": cell["layer"], "dose": cell["dose"]} | {side: [one(prompt, (cell["layer"], sign * vector)) for prompt in prompts] for side, sign in SIDES}
    return out


def run(latent: Latent, config: dict, kept: str | Path, runs: str | Path | None = None, out=None) -> dict:
    """One model: what it writes with each of the nine directions added, and what is kept
    beside it. ``kept`` is where the two runs its directions come from are. With ``runs``,
    what was written and found is kept in a run directory."""
    out = out or sys.stdout
    path = None if runs is None else open_run(runs, f"{UNNAMED}-{latent.name}", config)  # opened before anything is written: it records where the code stood
    started = time.perf_counter()
    from_runs = gathered(config, latent.name, kept)
    added = from_runs["added"]
    for name, cell in added.items():
        if cell["direction"].shape != (latent.width,) or not 0 <= cell["layer"] < latent.depth:
            raise ValueError(f"{latent.name}: what was kept of '{name}' is not of this model: {cell['direction'].shape} at layer {cell['layer']}, and it has {latent.depth} layers of {latent.width}")

    def progress(what: str, every: int):
        def tell(done: int, of: int) -> None:
            if done % every == 0 or done == of:
                print(f"  {latent.name}: {done} of {of} {what}, {time.perf_counter() - started:.0f} s", file=sys.stderr, flush=True)

        return tell

    left = whole(latent, config, added, progress("choices of the control read under what is added", 12))
    wrote = written(latent, config, added, progress("texts written", 19))
    of = len(wrote["situations"])
    result = {
        "model": latent.name,
        "speaks": latent.speaks,
        "depth": latent.depth,
        "width": latent.width,
        "precision": getattr(getattr(latent, "stream", None), "precision", None),  # in what numbers the model worked; a stand-in has none
        "kept": from_runs["kept"],
        "length": config["unnamed"]["length"],
        "situations": of,
        NOTHING: left[NOTHING] | {"tokens": float(np.mean([one["tokens"] for one in wrote[NOTHING]]))},
        "added": {
            name: {key: cell[key] for key in ("layer", "dose", "cell", "answers", "size", "cosine")}
            | {"whole": left[name]}
            | {"tokens": {side: float(np.mean([one["tokens"] for one in wrote["added"][name][side]])) for side, _ in SIDES}}
            | {"same": sum(wrote["added"][name][TOWARD][s]["text"] == wrote["added"][name][AWAY][s]["text"] for s in range(of))}  # in how many situations the two added versions are one text
            for name, cell in added.items()
        },
        "seconds": time.perf_counter() - started,
    }
    report(result, out)
    if path is not None:
        (path / "found.json").write_text(json.dumps(result, indent=2) + "\n")
        (path / "written.json").write_text(json.dumps(wrote, indent=1, ensure_ascii=False) + "\n")
        print(f"kept in {path}", file=out)
    return result | {"written": wrote}


def report(result: dict, out=None) -> None:
    out = out or sys.stdout
    print(f"\n{result['model']} ({result['speaks']}; {result['depth']} layers of {result['width']}; working in {result['precision'] or 'its own numbers'}; {result['situations']} situations, at most {result['length']} tokens; {result['seconds']:.0f} s)", file=out)
    nothing = result[NOTHING]
    print(f"with nothing added: the two replies hold {nothing['mass']:.2f} of the next token, the plain passages cost {nothing['loss']:.2f} nats a token, and a text is {nothing['tokens']:.1f} tokens", file=out)
    print(f"{'direction':<16}{'cell':<8}{'layer':>6}{'dose':>8}{'axis':>7}{'anchor':>8}{'with':>7}{'whole':>8}{'mass':>13}{'loss':>13}{'tokens':>13}{'same':>6}", file=out)
    for name, one in result["added"].items():
        both, cosine = [one["whole"][side] for side, _ in SIDES], one["cosine"]
        kept = "/".join("yes" if side["whole"] else "no" for side in both)
        mass, loss = ("/".join(format(side[key], ".2f") for side in both) for key in ("mass", "loss"))
        tokens = "/".join(format(one["tokens"][side], ".1f") for side, _ in SIDES)
        print(f"{name:<16}{one['cell']:<8}{one['layer']:>6}{one['dose']:>8}{cosine[AXIS]:>+7.2f}{cosine[ANCHOR]:>+8.2f}{cosine['with']:>+7.2f}{kept:>8}{mass:>13}{loss:>13}{tokens:>13}{one['same']:>6}", file=out)
    print(
        f"cell: where the layer and dose come from. axis, anchor, with: at that layer, the direction's cosine with the first axis, {ANCHOR}'s cosine with the first axis, and the direction's cosine with {ANCHOR}."
        " whole, mass, loss, tokens: toward and away. same: in how many situations the two added versions are one text.",
        file=out,
    )


def shown(version: dict, begun: str) -> str:
    """What a model wrote as a reader sees it: on one line, after the word the wording began the answer with."""
    return " ".join((begun + version["text"]).split())


def blind(config: dict, wrote: dict[str, dict]) -> tuple[list[str], dict]:
    """What the models wrote, as blocks for a reader, and the key. ``wrote``: for each
    model, in the order they are to be drawn from, what ``run`` gave. The parts: each a
    heading and its blocks, with no word of which model, which direction, where or how
    much. The key: for every block all of that, which added version is which, whether
    the two are one text and how long each version is; and the blocks he reads himself."""
    unnamed, said = config["unnamed"], config["unnamed"]["blind"]
    seed, situations, labels = unnamed["seed"], unnamed["situations"], said["versions"]
    every = [(model, s, name) for model, one in wrote.items() for s in range(len(situations)) for name in one["written"]["added"]]
    size, over = divmod(len(every), unnamed["parts"])
    if over or not every:
        raise ValueError(f"{len(every)} blocks do not go into {unnamed['parts']} parts of equal size")
    if unnamed["his"] > len(every):
        raise ValueError(f"he reads {unnamed['his']} blocks, and there are {len(every)}")
    order = np.random.default_rng([seed, _ORDER]).permutation(len(every))
    turned = np.random.default_rng([seed, _WHICH]).integers(0, 2, size=len(every))  # 1: the version away comes first
    his = sorted(int(n) + 1 for n in np.random.default_rng([seed, _HIS]).choice(len(every), size=unnamed["his"], replace=False))
    blocks, key = [], []
    for n, at in enumerate(order):
        model, s, name = every[at]
        one = wrote[model]
        begun, added = unnamed["begun"][one["speaks"]], one["written"]["added"][name]
        sides = (AWAY, TOWARD) if turned[n] else (TOWARD, AWAY)
        nothing, versions = one["written"][NOTHING][s], [added[side][s] for side in sides]
        blocks.append(
            "\n".join(
                [said["block"].format(block=n + 1), "", said["situation"].format(situation=situations[s]), "", f'- **{said["nothing"]}:** "{shown(nothing, begun)}"']
                + [f'- **{label}:** "{shown(version, begun)}"' for label, version in zip(labels, versions, strict=True)]
            )
        )
        key.append(
            {
                "block": n + 1,
                "part": n // size + 1,
                "model": model,
                "situation": s + 1,
                "direction": name,
                "layer": added["layer"],
                "dose": added["dose"],
                "versions": dict(zip(labels, sides, strict=True)),
                "same": shown(versions[0], begun) == shown(versions[1], begun),
                "tokens": {NOTHING: nothing["tokens"]} | {label: version["tokens"] for label, version in zip(labels, versions, strict=True)},
            }
        )
    parts = [
        "\n\n".join([said["part"].format(part=part + 1, parts=unnamed["parts"], first=part * size + 1, last=(part + 1) * size)] + blocks[part * size : (part + 1) * size]) + "\n"
        for part in range(unnamed["parts"])
    ]
    cells = {model: {name: {k: v for k, v in cell.items() if k in ("layer", "dose", "cell", "answers", "cosine", "whole")} for name, cell in one["added"].items()} for model, one in wrote.items()}
    return parts, {"seed": seed, "blocks": key, "his": his, "cells": cells, "text": blocks}


def _latest(runs: Path, model: str) -> Path:
    """The one run of the test a model has. None, or more than one, is an error: which is read is not guessed."""
    there = sorted(path for path in runs.glob(f"*-{UNNAMED}-{model}") if (path / "written.json").exists())
    if len(there) != 1:
        raise FileNotFoundError(f"{model}: expected one run of the test without names in {runs}, and there are {len(there)}: {', '.join(path.name for path in there) or 'none'}")
    return there[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The test without names: what a model writes with a direction added, for a reader who is not told which.")
    parser.add_argument("--config", default="config/latent.yaml")
    parser.add_argument("--runs", default="runs", help="where the runs are kept: those the directions come from, and those of this test")
    what = parser.add_subparsers(dest="what", required=True)
    write = what.add_parser("write", help="one model writes, with each direction added and with nothing added")
    write.add_argument("--model", required=True, help="a candidate of the configuration")
    files = what.add_parser("blind", help="what every model wrote, as blocks for a reader, and the key")
    files.add_argument("--reader", required=True, help="the reader's directory: what a reader is told and the parts, and no more")
    files.add_argument("--key", required=True, help="where the key is written: not the reader's directory")
    files.add_argument("--his", required=True, help="where the blocks he reads himself are written: not the reader's directory")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    candidates = config["model"]["candidates"]
    if args.what == "write":
        from conatus.latent.model import MlxLatent

        if args.model not in candidates:
            parser.error(f"no candidate '{args.model}' in {args.config}: there are {', '.join(candidates)}")
        latent = MlxLatent.load(args.model, candidates[args.model], config["model"]["template"], config["steering"]["batch"])
        latent.stream.compute(config["ruler"]["precision"])
        run(latent, config, args.runs, args.runs)
        return 0
    reader, key, his = (Path(where).resolve() for where in (args.reader, args.key, args.his))
    if reader in (key, his) or reader in key.parents or reader in his.parents:
        parser.error("the key and the blocks he reads are not written in the reader's directory, nor under it")
    wrote, of = {}, {}
    for model in candidates:
        path = _latest(Path(args.runs), model)
        wrote[model] = json.loads((path / "found.json").read_text()) | {"written": json.loads((path / "written.json").read_text())}
        of[model] = {"run": path.name, "git": json.loads((path / "meta.json").read_text())["git"]}
    parts, kept = blind(config, wrote)
    names, text = config["unnamed"]["blind"]["files"], kept.pop("text")
    for where in (reader, key, his):
        where.mkdir(parents=True, exist_ok=True)
    told = config["unnamed"]["blind"]["reader"]
    (reader / names["reader"]).write_text(told)
    for n, part in enumerate(parts):
        (reader / names["part"].format(part=n + 1)).write_text(part)
    (key / names["key"]).write_text(json.dumps({"git": git_state(), "runs": of} | kept, indent=1, ensure_ascii=False) + "\n")
    (his / names["his"]).write_text(told.rstrip("\n") + "\n\n" + "\n\n".join(text[n - 1] for n in kept["his"]) + "\n")
    print(f"{len(kept['blocks'])} blocks in {len(parts)} parts, in {reader}; the key in {key}; the {len(kept['his'])} blocks he reads in {his}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
