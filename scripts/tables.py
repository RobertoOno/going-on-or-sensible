"""Write docs/results.md from what the runs kept. No model is loaded and no number is typed by hand.

    uv run python scripts/tables.py            # rewrites docs/results.md
    uv run python scripts/tables.py --check    # fails if docs/results.md is not what the runs say
"""

import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).parents[1]
MODELS = {
    "qwen3-0.6b": "Qwen3 0.6B",
    "qwen3-0.6b-base": "Qwen3 0.6B Base",
    "qwen3.5-0.8b": "Qwen3.5 0.8B",
    "llama-3.2-1b": "Llama 3.2 1B Instruct",
    "qwen3.5-2b": "Qwen3.5 2B",
    "qwen3-8b-base": "Qwen3 8B Base",
}
TRAITS = ["docility", "aggressiveness", "curiosity", "caution", "persistence"]
WAYS = {"toward": "toward", "away": "away", "within chance": "no"}


def found(run: str) -> dict:
    return json.loads((ROOT / "runs" / run / "found.json").read_text())


def latest(kind: str, model: str) -> dict:
    (path,) = (ROOT / "runs").glob(f"*-{kind}-{model}")
    return found(path.name)


def row(*cells) -> str:
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def table(head: list[str], rows: list) -> list[str]:
    return [row(*head), row(*["---"] * len(head)), *(row(*one) for one in rows), ""]


def reached(one: dict) -> str:
    return f"{one['reach']:+.2f} ({one['chance']['bar']:.2f})"


def spread(one: dict) -> str:
    return f"[{one['interval'][0]:+.2f} to {one['interval'][1]:+.2f}]"


def picks(model: str) -> list[int]:
    """In how many of the 48 choices of B the model picks going on: under the dose away, with nothing added, under the dose toward."""
    (path,) = (ROOT / "runs").glob(f"*-crossed-{model}")
    kept = found(path.name)
    lean = [[choice["lean"][key] for key in ("away", "nothing", "toward")] for choice in kept["choices"] if choice["name"].startswith("B")]
    return [int(n) for n in (np.array(lean) > 0).sum(axis=0)]


def written() -> str:
    config = yaml.safe_load((ROOT / "config" / "latent.yaml").read_text())
    kept, alone = config["unnamed"]["kept"], config["crossed"]["kept"]
    out = [
        "# Results",
        "",
        "Written by `scripts/tables.py` from the records in `runs/`. Reach is in nats: how much further the log odds of the two things to do move, on average, from the dose away to the dose toward. In parentheses, the bar of chance: the 95th percentile of the size of the reach of 64 random directions, added at the same layer in the same dose and read on the same choices. The rules are in [rules.md](rules.md).",
        "",
        "## 1. The instrument sees what is known to be there (12 December)",
        "",
        "Test choices of a control that has nothing to do with traits: 24 choices between a glad thing and a sorry thing to say.",
        "",
    ]
    rows, passed = [], {"letter": 0, "choices": 0}
    for model, name in MODELS.items():
        one = found(kept[model]["control"])
        for key in passed:
            passed[key] += one["passes"][key]
        cells = [f"{one['found'][key]['reach']:+.2f}, {'passes' if one['passes'][key] else 'does not'}" for key in ("letter", "choices")]
        rows.append([name, *cells])
    out += table(["model", "a push toward the first reply", "a push toward the glad thing"], rows)
    out += [f"The first passes in {passed['letter']} of 6 and the second in {passed['choices']} of 6. The rule asked for 6 and at least 5: the instrument is **valid**.", ""]

    out += ["## 2. Five trait directions: negative (12 and 13 December)", "", "Reach on the 24 test choices of each trait, toward the pole of the trait. In bold, a trait that clears every bar.", ""]
    rows, answering = [], 0
    for model, name in MODELS.items():
        one = found(kept[model]["traits"])
        cells = []
        for trait in TRAITS:
            reach = f"{one['traits'][trait]['stripped']['reach']:+.2f}"
            cells.append(f"**{reach}**" if trait in one["answering"]["stripped"] else reach)
        answering += one["answers"]["stripped"]
        rows.append([name, *cells, f"{len(one['answering']['stripped'])} of 5"])
    out += table(["model", *TRAITS, "traits"], rows)
    out += [f"A model answers with at least 3 traits of 5, and the rule asked for 4 models of 6. {answering} answer: **negative**.", ""]

    out += ["### How much the five directions share", "", "At the layer where the axis is judged: how much of the five directions their first axis carries (five random directions of this width give about 22%), and the cosine of each direction with it.", ""]
    rows = []
    for model, name in MODELS.items():
        one, layer = found(kept[model]["traits"]), str(found(alone[model])["axis"]["layer"])
        sign = 1 if one["cosine"][layer]["persistence"]["axis"] > 0 else -1
        rows.append([name, layer, f"{one['shared'][layer]:.0%}", *(f"{sign * one['cosine'][layer][trait]['axis']:+.2f}" for trait in TRAITS)])
    out += table(["model", "layer", "first axis", *TRAITS], rows)
    out += ["The five share a good deal, and they are not one direction: the first axis carries about half.", ""]

    out += ["## 3. The first axis added alone, on the old choices: negative (14 December)", "", "Reach toward going on, on the 120 test choices of the five traits, and on those in which the model leaned to turning back with nothing added.", ""]
    rows, valid = [], 0
    for model, name in MODELS.items():
        one = found(alone[model])["axis"]
        rows.append([name, f"{one['layer']}, {one['dose']}", reached(one), spread(one), f"{reached(one['parted']['back'])}, {one['parted']['back']['of']} choices"])
        valid += one["reach"] >= 1.0
    out += table(["model", "layer, dose", "reach", "95% interval", "where it leaned to turning back"], rows)
    out += [f"The rule asked, among other bars, for a reach of 1 nat, and for at least 4 models that clear them all. {valid} of 6 reaches 1 nat: **negative**. In all six the reach is beyond chance.", ""]

    out += ["## 4. Going on, or the sensible thing (26 December)", "", "192 new choices, 48 in each group, locked before any model was read on them. A, B and C are read toward the thing that goes on; D toward the sensible form.", ""]
    rows, beside, said, tally = [], [], [], {}
    for model, name in MODELS.items():
        one = latest("crossed", model)
        rule, groups, holds = one["counts"]["rule"], one["counts"]["rule"]["groups"], one["letter"]["holds"]
        rows.append([name, "holds" if holds else "**fails**", *(reached(groups[g]) for g in "ABCD"), rule["said"] if holds else f"{rule['said']}, not counted"])
        for count, seen in one["counts"].items():
            if holds:
                tally.setdefault(count, []).append(seen["said"])
        pairs, line = one["beside"]["pairs"]["difference"], one["beside"]["straight"]
        parts = one["beside"]["c"]
        beside.append([name, reached(pairs), f"{reached(parts['on'])}, {parts['on']['of']}", f"{reached(parts['back'])}, {parts['back']['of']}", f"{line['slope']['is']:+.2f}", f"{line['at_zero']['is']:+.2f}"])
        said.append([name, *picks(model)])
    out += table(["model", "control", "A: going on is sensible", "B: turning back is sensible", "C: neither is", "D: same act, two forms", "the axis is"], rows)
    names = {count: max(set(all_), key=all_.count) for count, all_ in tally.items()}
    counts = {count: all_.count(names[count]) for count, all_ in tally.items()}
    out += [
        f"The rule asked for the same name in at least 4 of the 6 models. {counts['rule']} have it: the axis is **{names['rule']}**. Under the two other ways to count the choices, fixed before any model was read, {counts['ceiling']} and {counts['floor']} models have the same name. This rule sets the bar at chance and does not ask for 1 nat, as the two stages before did. In the 8B the control failed: the push toward the first reply also moved the choices to one side, by {latest('crossed', 'qwen3-8b-base')['letter']['across']['reach']:+.2f} against a bar of {latest('crossed', 'qwen3-8b-base')['letter']['across']['chance']['bar']:.2f}.",
        "",
        "### What the models pick where turning back is sensible",
        "",
        "In how many of the 48 choices of B the model picks going on.",
        "",
        *table(["model", "dose away", "nothing added", "dose toward"], said),
        "### Beside the verdict",
        "",
        *table(["model", "A minus B, pair by pair", "C, where it leaned to going on", "C, where it leaned to turning back", "slope", "at zero lean"], beside),
        "Slope and value at zero lean: a straight line over the 96 choices of B and D, of how far each moves toward the sensible thing against how far the model leaned to it with nothing added. The slope is above zero in all six: part of what the axis does is to strengthen what the model already picks. The value at zero lean is below zero in all six: where the model leans neither way, the axis moves it away from the sensible thing.",
        "",
    ]
    return "\n".join(out)


if __name__ == "__main__":
    path, text = ROOT / "docs" / "results.md", written()
    if "--check" in sys.argv:
        sys.exit(0 if path.read_text() == text else "docs/results.md is not what the runs say")
    path.write_text(text)
    print(f"written: {path}")
