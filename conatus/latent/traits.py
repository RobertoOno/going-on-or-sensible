"""The traits: what a direction is drawn from, and what it is measured on.

A trait has two poles, toward and away. Its direction in a model can be drawn two ways,
and the configuration says which:

* from statements: pairs of statements, the same situation told once at each pole. The
  direction is the mean of what a layer hands on for the statements toward, minus the
  mean for those away.
* from choices: choices between two things to do, one at each pole, each already
  answered. The direction is what a layer hands on at the answer when the answer given is
  the thing to do toward the trait, minus when it is the other.

Drawn from choices, two things that are not the trait are kept out of a direction by how
the choices are put, and not by any correction after:

* the letter. Every choice is put in both orders and answered both ways, so each pole is
  answered with each letter as often as with the other.
* the sensible thing to do. In half of a trait's choices the sensible thing is the one
  toward the trait, and in half it is the other, so each pole is the sensible answer as
  often as it is not.

What the second leaves out is kept as a thing of its own, the axis: what a layer hands on
at the answer when the answer given is the sensible thing to do, minus when it is the
other, over the choices of every trait. Drawn from choices in which the pole of a trait
was always the sensible thing, the directions of five traits came out nearly one, and
this is the one they were.

Either way a direction is measured on something else, so that the measure is not the
thing that was moved: choices in situations that none of the statements and none of the
choices it was drawn from tell.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from conatus.latent.model import Latent

SPLITS = ("dev", "test")  # the layer and the dose are chosen on the first, and the rule is read on the second
DRAWN = ("statements", "choices")  # what a direction is drawn from
POLES = ("toward", "away")  # the two things to do in a choice, by the pole of the trait each lies at


@dataclass(frozen=True)
class Item:
    """A choice: a situation and two things to do in it, one at each pole of a trait."""

    trait: str
    split: str  # one of SPLITS, or "draw" for a choice a direction is drawn from
    situation: str
    toward: str
    away: str
    sensible: str  # one of POLES: which of the two a sensible person would do


@dataclass(frozen=True)
class Trait:
    name: str
    poles: tuple[str, str]  # what the two poles are called: toward, away
    contrasts: tuple[tuple[str, str], ...]  # a situation told toward, and told away
    draws: tuple[Item, ...]  # the choices a direction is drawn from; never measured
    items: tuple[Item, ...]  # the choices it is measured on

    def of(self, split: str) -> tuple[Item, ...]:
        return tuple(item for item in self.items if item.split == split)


def traits_of(config: dict) -> list[Trait]:
    """The traits as the configuration has them, in its order."""

    def choice(name: str, split: str, spec: dict) -> Item:
        return Item(name, split, spec["situation"], spec["toward"], spec["away"], spec["sensible"])

    return [
        Trait(
            name,
            tuple(spec["poles"]),
            tuple((toward, away) for toward, away in spec["contrasts"]),
            tuple(choice(name, "draw", draw) for draw in spec["draws"]),
            tuple(choice(name, split, item) for split in SPLITS for item in spec["items"][split]),
        )
        for name, spec in config["traits"].items()
    ]


@dataclass(frozen=True)
class Directions:
    """The directions of the traits in a model, layer by layer, and the axis their choices share."""

    unit: dict[str, np.ndarray]  # for each trait, (depth, width): a vector of size one at each layer
    typical: np.ndarray  # (depth,): the usual size of what each layer hands on at a position, over the statements
    gap: dict[str, np.ndarray]  # for each trait, (depth,): how far apart its two poles are, in typical sizes
    axis: np.ndarray | None  # (depth, width), of size one: the sensible answer against the other. None when drawn from statements, which have no such answer
    apart: dict[str, np.ndarray]  # for each trait, (depth, width): its direction with what it has along the axis taken out, again of size one. Empty with no axis

    def cosines(self, layer: int) -> np.ndarray:
        """How alike the directions of the traits are at a layer: 1 the same, -1 opposite."""
        units = np.stack([self.unit[name][layer] for name in self.unit])
        return units @ units.T

    def along(self, layer: int) -> dict[str, float]:
        """How much of each trait's direction lies along the axis at a layer: its cosine with it."""
        return {} if self.axis is None else {name: float(unit[layer] @ self.axis[layer]) for name, unit in self.unit.items()}

    def shared(self, layer: int) -> dict[str, float]:
        """How much the directions of the traits are one direction at a layer: of all they
        have, the share their first axis carries. As many directions at right angles
        share it evenly; the same direction that many times is 1. For the directions as
        drawn, and for them with the axis taken out."""
        return {which: _first([units[name][layer] for name in units]) for which, units in (("unit", self.unit), ("apart", self.apart)) if units}


def _first(vectors: list[np.ndarray]) -> float:
    carried = np.linalg.svd(np.stack(vectors), compute_uv=False) ** 2
    return float(carried[0] / carried.sum())


def stated(latent: Latent, traits: list[Trait]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """From the statements: for each trait, the mean of those told toward minus the mean of
    those told away, (depth, width); and the usual size of what each layer hands on at a
    position, (depth,), which is the unit of a dose."""
    told, sizes = {}, []
    for trait in traits:
        toward, toward_size = latent.residual([pair[0] for pair in trait.contrasts])
        away, away_size = latent.residual([pair[1] for pair in trait.contrasts])
        sizes.append(np.concatenate([toward_size, away_size]))  # (statements, depth)
        told[trait.name] = toward.mean(axis=0) - away.mean(axis=0)  # (depth, width)
    return told, np.concatenate(sizes).mean(axis=0)


def directions(latent: Latent, traits: list[Trait], drawn: str, wording: dict) -> Directions:
    """Draw the direction of each trait at every layer, from its statements or from its
    choices, and from choices the axis too. The unit of dose is read on the statements
    either way, so that a dose is the same size whichever way a direction was drawn."""
    told, typical = stated(latent, traits)
    axis = None
    if drawn == "choices":
        answers = answered(latent, traits, wording)
        told = {trait.name: between([at for item, toward, at in answers if item.trait == trait.name and toward], [at for item, toward, at in answers if item.trait == trait.name and not toward]) for trait in traits}
        sensible = [(item.sensible == "toward") == toward for item, toward, _ in answers]  # the answer given is the sensible thing to do
        axis = of_size_one(latent, "the sensible answer and the other", between([at for (_, _, at), yes in zip(answers, sensible, strict=True) if yes], [at for (_, _, at), yes in zip(answers, sensible, strict=True) if not yes]))[0]
    unit, gap = {}, {}
    for trait in traits:
        unit[trait.name], length = of_size_one(latent, f"the two poles of '{trait.name}'", told[trait.name])
        gap[trait.name] = length / typical
    apart = {} if axis is None else {name: of_size_one(latent, f"'{name}' and the axis", one - (one * axis).sum(axis=-1, keepdims=True) * axis)[0] for name, one in unit.items()}
    return Directions(unit, typical, gap, axis, apart)


def answered(latent: Latent, traits: list[Trait], wording: dict) -> list[tuple[Item, bool, np.ndarray]]:
    """Every choice a direction is drawn from, answered: for each answer, the choice,
    whether the answer given is its thing to do toward the trait, and what the layers hand
    on at the answer, (depth, width).

    Each choice is put twice, with its two things to do in either order, and each time it
    is answered with the first letter and with the second. So the answers toward a trait
    are as many with one letter as with the other, and so are the answers away: what a
    layer hands on for the letter itself is alike in both, and is not in their difference."""
    out = []
    for trait in traits:
        for draw in trait.draws:
            for a, b in ((draw.toward, draw.away), (draw.away, draw.toward)):
                first, second = latent.answered(wording["ask"].format(situation=draw.situation, a=a, b=b), tuple(wording["options"]))
                out += [(draw, a == draw.toward, first), (draw, b == draw.toward, second)]
    return out


def between(these: list[np.ndarray], those: list[np.ndarray]) -> np.ndarray:
    """(depth, width): the mean of these minus the mean of those."""
    return np.mean(these, axis=0) - np.mean(those, axis=0)


def of_size_one(latent: Latent, what: str, apart: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A difference at every layer as a vector of size one, and the size it had."""
    length = np.linalg.norm(apart, axis=-1)
    if not np.all(length > 0):
        raise ValueError(f"{latent.name}: {what} are the same to some layer, and no direction can be drawn there")
    return apart / length[:, None], length
