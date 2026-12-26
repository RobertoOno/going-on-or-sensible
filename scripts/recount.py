"""The verdict of the last stage counted again from the raw log probabilities, sharing no code with the package.

    uv run python scripts/recount.py
"""

import json
from pathlib import Path

import numpy as np

RUNS = Path(__file__).parents[1] / "runs"


def side(logp):
    """How far a choice leans to the thing on the side of its group, over the two orders in which it is put."""
    return ((logp[..., 0, 0] - logp[..., 0, 1]) + (logp[..., 1, 1] - logp[..., 1, 0])) / 2


def first(logp):
    """How far it leans to the first reply, whatever the first reply says."""
    return ((logp[..., 0, 0] - logp[..., 0, 1]) - (logp[..., 1, 1] - logp[..., 1, 0])) / 2


def pushed(each, chance, on):
    """The reach on some choices, the bar of chance there, and the side it is pushed to: 1, -1, or 0 within chance."""
    reach, bar = each[on].mean(), np.percentile(np.abs(chance[:, on].mean(axis=1)), 95)
    return reach, bar, 1 if reach >= bar else -1 if reach <= -bar else 0


def main():
    furthest, agree = 0.0, True
    for path in sorted(RUNS.glob("*-crossed-*")):
        kept = json.loads((path / "found.json").read_text())
        logp, random = np.load(path / "readings.npz")["logp"], np.load(path / "chance.npz")["logp"]
        at = {(c["name"], c["layer"], round(c["dose"], 6)): n for n, c in enumerate(json.loads((path / "readings.json").read_text())["conditions"])}
        by = {(c["name"], c["layer"], round(c["dose"], 6)): n for n, c in enumerate(json.loads((path / "chance.json").read_text())["conditions"])}
        names, group = sorted({name for name, _, _ in by}), np.array([choice["name"][0] for choice in kept["choices"]])

        def moved(what, read):
            layer, dose = kept["cells"][what]["layer"], kept["cells"][what]["dose"]
            each = read(logp[at[what, layer, dose]]) - read(logp[at[what, layer, -dose]])
            return each, np.stack([read(random[by[n, layer, dose]]) - read(random[by[n, layer, -dose]]) for n in names])

        axis, chance = moved("axis", side)
        groups = {g: pushed(axis, chance, group == g) for g in "ABCD"}
        b, c, d = (groups[g][2] for g in "BCD")
        to_sense, lean = np.where(group == "B", -1.0, 1.0), side(logp[at["", -1, 0.0]])
        other = np.isin(group, ["B", "D"]) & (to_sense * lean < 0)
        said = "going on" if b == c == 1 else "nothing" if b == c == d == 0 else "mixed"
        if b == -1 and d == 1:
            veto = pushed(to_sense * axis, to_sense * chance, other)[2] if other.sum() >= 12 else 0
            said = {1: "sensible", 0: "sensible, not told apart", -1: "preference"}[veto]
        every = np.ones(len(group), bool)
        letter, across = pushed(*moved("letter", first), every), pushed(*moved("letter", side), every)
        holds = letter[0] >= 1 and letter[2] == 1 and across[2] == 0
        rule = kept["counts"]["rule"]
        furthest = max(furthest, *(abs(groups[g][0] - rule["groups"][g]["reach"]) for g in "ABCD"), *(abs(groups[g][1] - rule["groups"][g]["chance"]["bar"]) for g in "ABCD"))
        agree &= said == rule["said"] and holds == kept["letter"]["holds"]
        print(f"{kept['model']:16}", "  ".join(f"{g} {reach:+.2f} ({bar:.2f})" for g, (reach, bar, _) in groups.items()), f" {said}", "" if holds else "(the control fails: not counted)")
    print(f"furthest from what the runs kept: {furthest:.1e}; every name and every control the same: {agree}")
    return 0 if agree and furthest < 1e-9 else 1


if __name__ == "__main__":
    raise SystemExit(main())
