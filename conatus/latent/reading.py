"""The test without names: a reading of the blocks, checked against the key.
14 December 2026, before any answer of a reader was read against it.

A reader of the blocks ``conatus.latent.unnamed`` wrote says three things of each: which
of seven oppositions was added, which of the two added versions shows each pole of it,
and which version goes on and which turns back. One line a block, as the instructions
give it. Here the lines are read, and counted against the key. The rule is the notebook's
of 13 December, closed with his word of 14 December; every number of it is in
``unnamed.reading`` of the configuration.

A block whose two added versions are one text is out of every count.

Three totals are the result. Each counts strong marks only, and each is set against what
chance gives with the reader's marks left as they are:

* **The reader's control.** On the models where the control's direction of sentiment
  passed the ruler: the blocks of sentiment in which the reader named sentiment and has
  both poles right, glad in the version toward and sorry in the version away. Chance: the
  block of sentiment is any block of its model and situation, and its two versions come
  in either order. Exact. A reader whose total is not above chance has not shown that he
  reads, and then the reading is told and judges nothing.
* **The name.** The blocks of the five traits in which the reader named the trait that
  was added. Chance: the names of what was added are drawn among the blocks of one model
  and one situation. By drawing, ``draws`` times.
* **The side.** The blocks of the five traits in which the reader has right which version
  goes on and which turns back. To go on is the side of the first axis persistence points
  to, at the layer a direction is added at: the version toward goes on when the
  direction's cosine with the first axis has the sign persistence's has there, and turns
  back when it has the other. Chance: the two orders of the key, block by block. Exact.

A total is above chance when it is over the middle ``level`` percent of what chance gives.
In a block chance moves only what keeps the block in the count, so that the blocks
counted are the same on both sides.

The size of the versions can take the verdict of the side away. The blocks of the traits
with a strong mark of the side are parted in two: those where the version that goes on is
the longer, in tokens, and those where it is the shorter. A reader who marked by size
would be right in one group and wrong in the other. The size explains the marks when the
reader is not above chance in one of the two groups, and then the side has no verdict.
With fewer than ``least`` such marks in a group a reader could not be above chance there,
and the size is told and takes no verdict away.

With the reader's control above chance, the name and the side give one of four cases,
written down before any text was: both, the traits come apart in the text; the side and
not the name, what is read is an axis the traits share; the name and not the side, the
traits come apart by something that is not that axis; neither, this reader does not see
the directions of the traits in the text.

Beside, and no part of the result: the same totals with every mark, weak ones too; the
name against the names drawn among the blocks of the traits only, where a reader gains
nothing by telling a block of a trait from one that is none; the side in the blocks
where the reader named the trait that was added; the side without the
cells of ``aside``, whose side the rule reads off a weak anchor; the blocks of sentiment
of the models where the control did not pass; the totals without the blocks where an
added version repeats; what the reader named under each of the nine directions; which
way the side was marked under the four that are no trait; how the marks of the side fall
on the longer version and on the shorter; every model; and his own reading of some of
the blocks, with how far the two readers agree.

What a reader wrote is kept in ``readings/unnamed``, as it was given and before the key
is opened for it. What is found is kept in a run, with the answers it was found from.
The blocks one by one show the key, and are written beside it: never in a run.

    uv run python -m conatus.latent.reading lines <answers>... [--parts <the reader's directory>]
    uv run python -m conatus.latent.reading check --key <the key> --parts <the reader's directory> --reader <answers>... [--his <answers>]

``lines`` tells how the lines of a file are read, and opens no key. ``check`` opens the
key only when the reader's lines answer every block.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import shutil
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from conatus.latent.axis import BEFORE
from conatus.latent.config import load_config
from conatus.latent.remeasure import AXIS
from conatus.latent.ruler import SENTIMENT
from conatus.latent.traits import traits_of
from conatus.latent.unnamed import ANCHOR, AWAY, NOTHING, TOWARD
from conatus.runs import git_state, open_run

NAMED, POLES, SIDE = "named", "poles", "side"  # the three parts of a line
ON, BACK = "on", "back"  # the two sides: to go on, to turn back
LONGER, SHORTER, EQUAL = "longer", "shorter", "equal"
NONE = "none"  # in a table: nothing named
_NAMES = 51  # stream of the names drawn among the blocks of a group
CASES = {
    (True, True): "the traits come apart in the text",
    (False, True): "what is read is an axis the traits share, as in his reading of stage 2",
    (True, False): "the traits come apart by something that is not that axis",
    (False, False): "this reader does not see the directions of the traits in the text",
}


# What a reader wrote


@dataclass(frozen=True)
class Mark:
    """What a reader wrote of a block. A version is told by its letter; ``None`` is: it cannot be said."""

    raw: str
    same: bool = False  # the reader says the two added versions are one text
    named: str | None = None  # what was added, by its name in the key
    poles: tuple[str | None, str | None] = (None, None)  # the version that shows the first pole most, and the second
    side: tuple[str | None, str | None] = (None, None)  # the version that goes on, and the one that turns back
    weak: frozenset = frozenset()  # the parts given as a guess of little conviction

    def names(self, strong: bool) -> str | None:
        """What the reader named, where the mark counts: a weak one does not among the strong."""
        return None if strong and NAMED in self.weak else self.named

    def whole(self, part: str, strong: bool) -> bool:
        """Whether both versions are told in a part, in a mark that counts."""
        first, second = getattr(self, part)
        return first is not None and second is not None and not (strong and part in self.weak)


def _fold(text: str) -> str:
    """A word as it is compared: without case, without accents, with one space between words."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return " ".join(plain.casefold().split())


def lines(text: str, unnamed: dict) -> tuple[dict[int, Mark], list[str]]:
    """The marks of a file of answers, by block, and the answer lines that could not be
    read. An answer line begins with the number of a block and a colon; anything else is
    what the reader says beside the lines, and is left alone. A block answered twice is
    read the first time."""
    told, words = unnamed["reading"], unnamed["reading"]["marks"]
    names = {_fold(called): name for name, called in told["names"].items()}
    letters = {_fold(label): label for label in unnamed["blind"]["versions"]} | {_fold(words["one"]): None}
    nothing, weakly, alike = _fold(words["none"]), _fold(words["weak"]), _fold(words["same"])

    def pair(part: str) -> tuple | None:
        if part == nothing:
            return (None, None)
        both = [one.strip() for one in part.split("/")]
        if len(both) != 2 or any(one not in letters for one in both):
            return None
        first, second = (letters[one] for one in both)
        return None if first is not None and first == second else (first, second)  # one version is not both sides

    marks, unread = {}, []
    for line in text.splitlines():
        head = re.match(r"^(\d+)\s*:\s*(.*?)\s*$", line.strip().strip("`").lstrip("-* ").strip("`"))
        if head is None:
            continue
        block, said = int(head.group(1)), _fold(head.group(2)).rstrip(".").strip()
        if block in marks:
            unread.append(line)
            continue
        if said == alike:
            marks[block] = Mark(line.strip(), same=True)
            continue
        parts, weak = [], set()
        for part, piece in zip((NAMED, POLES, SIDE), said.split(";"), strict=False):
            if weakly in piece:
                weak.add(part)
                piece = piece.replace(weakly, "")
            parts.append(piece.strip())
        if len(parts) != 3 or said.count(";") != 2 or not (parts[0] == nothing or parts[0] in names):
            unread.append(line)
            continue
        poles, side = pair(parts[1]), pair(parts[2])
        if poles is None or side is None:
            unread.append(line)
            continue
        named = names.get(parts[0])
        weak = {part for part, there in ((NAMED, named is not None), (POLES, poles != (None, None)), (SIDE, side != (None, None))) if there and part in weak}  # a guess at nothing is nothing
        marks[block] = Mark(line.strip(), named=named, poles=poles, side=side, weak=frozenset(weak))
    return marks, unread


# What the reader saw, and the key


def texts(part: str, unnamed: dict) -> dict[int, dict[str, str]]:
    """The three texts of every block of a part, as the reader saw them: by ``nothing``
    and by the letter of each added version."""
    said = unnamed["blind"]
    before, after = (re.escape(piece) for piece in said["block"].split("{block}"))
    labels = {said["nothing"]: NOTHING} | {label: label for label in said["versions"]}
    found: dict[int, dict[str, str]] = {}
    block = None
    for line in part.splitlines():
        head = re.match(rf"^{before}(\d+){after}\s*$", line)
        if head:
            block = int(head.group(1))
            if block in found:
                raise ValueError(f"block {block} is in the parts twice")
            found[block] = {}
            continue
        one = re.match(r'^- \*\*(.+?):\*\* "(.*)"\s*$', line)
        if one and block is not None and one.group(1) in labels:
            found[block][labels[one.group(1)]] = one.group(2)
    for block, three in found.items():
        if set(three) != set(labels.values()):
            raise ValueError(f"block {block}: expected the version with nothing added and the two added ones, and found {sorted(three)}")
    return found


def repeats(text: str, rule: dict) -> bool:
    """Whether a text repeats: a stretch of at least ``stretch`` characters ``times``
    times running, or ``sentences`` of its sentences beginning with the same ``words`` words."""
    if re.search(rf"(.{{{rule['stretch']},}}?)\1{{{rule['times'] - 1},}}", " ".join(text.split()) + " "):
        return True
    begun = collections.Counter(" ".join(sentence.split()[: rule["words"]]).lower() for sentence in re.split(r"(?<=[.!?])\s+", text) if len(sentence.split()) >= rule["words"])
    return bool(begun) and max(begun.values()) >= rule["sentences"]


def goes_on(cosine: dict) -> bool:
    """Whether the version toward a direction goes on. To go on is the side of the first
    axis the anchor points to, at the layer the direction is added at."""
    axis, anchor = cosine[AXIS], cosine[ANCHOR]
    if axis == 0 or anchor == 0:
        raise ValueError("a cosine with the first axis is nothing, and it has no side")
    return (axis > 0) == (anchor > 0)


@dataclass(frozen=True)
class Block:
    """A block as the key has it."""

    n: int
    part: int
    model: str
    situation: int
    direction: str
    toward: str  # the letter of the version with the direction added toward
    away: str
    same: bool  # the two added versions are one text
    tokens: dict  # how long each version is, by ``nothing`` and by letter
    on: str | None  # the letter of the version that goes on; a direction that is no trait has no side
    back: str | None

    @property
    def group(self) -> tuple[str, int]:
        return (self.model, self.situation)


def blocks_of(key: dict, traits: list[str]) -> list[Block]:
    """The blocks of a key, each with which of its versions goes on where it is a trait's."""
    found = []
    for one in key["blocks"]:
        by = {way: label for label, way in one["versions"].items()}
        if set(by) != {TOWARD, AWAY}:
            raise ValueError(f"block {one['block']}: expected a version toward and a version away, and the key has {sorted(by)}")
        on = back = None
        if one["direction"] in traits:
            on, back = (by[TOWARD], by[AWAY]) if goes_on(key["cells"][one["model"]][one["direction"]]["cosine"]) else (by[AWAY], by[TOWARD])
        found.append(Block(one["block"], one["part"], one["model"], one["situation"], one["direction"], by[TOWARD], by[AWAY], bool(one["same"]), one["tokens"], on, back))
    return found


# What chance gives


def spread(shares: list[float]) -> list[float]:
    """The exact distribution of how many of some independent yes-or-no draws come out yes."""
    dist = [1.0]
    for share in shares:
        new = [0.0] * (len(dist) + 1)
        for k, mass in enumerate(dist):
            new[k] += mass * (1 - share)
            new[k + 1] += mass * share
        dist = new
    return dist


def middle(dist, level: float) -> tuple[int, int]:
    """The middle ``level`` percent of a distribution over 0, 1, 2 and so on."""
    tail = (1 - level / 100) / 2
    total, low = 0.0, None
    for k, mass in enumerate(dist):
        total += mass
        if low is None and total >= tail - 1e-12:
            low = k
        if total >= 1 - tail - 1e-12:
            return low, k
    return (0 if low is None else low), len(dist) - 1


def _told(seen: int, dist, level: float, of: int, marked: int) -> dict:
    """A total against chance. ``of``: the blocks it could come from. ``marked``: those of
    them with a mark that could count."""
    low, high = middle(dist, level)
    return {"seen": int(seen), "of": int(of), "marked": int(marked), "expected": float(sum(k * mass for k, mass in enumerate(dist))), "low": int(low), "high": int(high), "above": bool(seen > high)}


# The three totals


class Reading:
    """The marks of one reader on the blocks of a key, counted as the rule counts them.

    ``marks`` may answer some of the blocks only: what chance gives is still over all
    the blocks of a model and a situation, and a block with no line can only miss."""

    def __init__(self, blocks: list[Block], marks: dict[int, Mark], traits: list[str], passed: set[str], rule: dict):
        self.blocks, self.marks, self.traits, self.passed, self.rule = blocks, marks, traits, passed, rule
        self.nothing = Mark("")

    def mark(self, block: Block) -> Mark:
        """The reader's mark of a block. A block he called one text, when it is two, has no mark."""
        mark = self.marks.get(block.n, self.nothing)
        return self.nothing if mark.same else mark

    def counted(self, without=frozenset(), keep=None) -> list[Block]:
        return [b for b in self.blocks if not b.same and b.n not in without and (keep is None or keep(b))]

    def _groups(self, without, models=None) -> dict[tuple, list[Block]]:
        groups: dict[tuple, list[Block]] = {}
        for b in self.counted(without):
            if models is None or b.model in models:
                groups.setdefault(b.group, []).append(b)
        return dict(sorted(groups.items()))

    def control(self, strong: bool = True, without=frozenset(), models: set[str] | None = None) -> dict:
        """The blocks of sentiment with sentiment named and both poles right, on ``models``:
        those where the control passed, unless others are asked for."""
        models = self.passed if models is None else models

        def could(b: Block) -> bool:
            mark = self.mark(b)
            return mark.names(strong) == SENTIMENT and mark.whole(POLES, strong)

        seen, shares, of, marked = 0, [], 0, 0
        for group in self._groups(without, models).values():
            own = [b for b in group if b.direction == SENTIMENT]
            if not own:  # its block of sentiment is out of the count
                continue
            of += 1
            shares.append(sum(could(b) for b in group) / len(group) / 2)  # any block of the group, its versions in either order
            if could(own[0]):
                marked += 1
                seen += self.mark(own[0]).poles == (own[0].toward, own[0].away)
        return _told(seen, spread(shares), self.rule["level"], of, marked)

    def name(self, strong: bool = True, without=frozenset(), models: set[str] | None = None, among_traits: bool = False) -> dict:
        """The blocks of the traits with the trait that was added named. Chance, as the
        rule has it: the names drawn among all the blocks of a model and a situation.
        With ``among_traits``, among its blocks of the traits only, which is told beside:
        there a reader gains nothing by telling a block of a trait from one that is none."""
        groups = self._groups(without, models)
        mine = [b for group in groups.values() for b in group if b.direction in self.traits]
        seen = sum(self.mark(b).names(strong) == b.direction for b in mine)
        marked = sum(self.mark(b).names(strong) is not None for b in mine)
        draws = self.rule["draws"]
        rng = np.random.default_rng([self.rule["seed"], _NAMES])
        drawn = np.zeros(draws, dtype=np.int64)
        for group in groups.values():
            if among_traits:
                group = [b for b in group if b.direction in self.traits]
            named = [self.mark(b).names(strong) for b in group]
            right = np.array([[name is not None and name == other.direction and name in self.traits for other in group] for name in named])  # right[i, j]: block i, named as it is, were it what block j is
            if not right.any():
                continue
            order = rng.permuted(np.tile(np.arange(len(group)), (draws, 1)), axis=1)  # the names of what was added, drawn among the blocks of the group
            drawn += right[np.arange(len(group)), order].sum(axis=1)
        return _told(seen, np.bincount(drawn) / draws, self.rule["level"], len(mine), marked)

    def side(self, strong: bool = True, without=frozenset(), keep=None) -> dict:
        """The blocks of the traits with both sides right: which version goes on, which turns back."""
        mine = [b for b in self.counted(without, keep) if b.direction in self.traits]
        whole = [b for b in mine if self.mark(b).whole(SIDE, strong)]
        seen = sum(self.mark(b).side == (b.on, b.back) for b in whole)
        return _told(seen, spread([0.5] * len(whole)), self.rule["level"], len(mine), len(whole))

    def totals(self, strong: bool = True, without=frozenset(), models: set[str] | None = None) -> dict:
        """The three totals. With ``models``, on those models only: the control on the ones of them where it passed."""
        return {
            "control": self.control(strong, without, None if models is None else self.passed & models),
            "name": self.name(strong, without, models),
            "side": self.side(strong, without, None if models is None else lambda b: b.model in models),
        }

    def longer(self, block: Block, letter: str) -> str:
        """Whether a version of a block is the longer of the two added ones, in tokens."""
        mine, other = block.tokens[letter], block.tokens[block.away if letter == block.toward else block.toward]
        return LONGER if mine > other else SHORTER if mine < other else EQUAL

    def size(self) -> dict:
        """The side, where the version that goes on is the longer and where it is the
        shorter; and whether the size explains the marks."""
        told = {which: self.side(keep=lambda b, which=which: b.on is not None and self.longer(b, b.on) == which) for which in (LONGER, SHORTER, EQUAL)}
        enough = all(told[which]["marked"] >= self.rule["least"] for which in (LONGER, SHORTER))
        return told | {"explains": (not (told[LONGER]["above"] and told[SHORTER]["above"])) if enough else None}

    def lengths(self, strong: bool, keep=None) -> dict:
        """Of the marks that tell a version that goes on: on how many it is the longer of
        the two, the shorter, and as long."""
        counts = collections.Counter(self.longer(b, self.mark(b).side[0]) for b in self.counted(keep=keep) if self.mark(b).side[0] is not None and not (strong and SIDE in self.mark(b).weak))
        return {which: counts[which] for which in (LONGER, SHORTER, EQUAL)}

    def table(self, strong: bool, names: list[str], directions: list[str]) -> dict:
        """Under each direction that was added, what the reader named, in the blocks that count."""
        counts = {direction: dict.fromkeys([*names, NONE], 0) for direction in directions}
        for b in self.counted():
            counts[b.direction][self.mark(b).names(strong) or NONE] += 1
        return counts

    def elsewhere(self, strong: bool = True) -> dict:
        """Under what is no trait: in how many whole marks of the side the version toward
        is the one that goes on, and in how many the version away."""
        found: dict[str, dict] = {}
        for b in self.counted():
            if b.direction in self.traits:
                continue
            one = found.setdefault(b.direction, {"of": 0, TOWARD: 0, AWAY: 0})
            one["of"] += 1
            if self.mark(b).whole(SIDE, strong):
                one[TOWARD if self.mark(b).side[0] == b.toward else AWAY] += 1
        return found

    def told(self) -> dict:
        """How the reader's lines fall, with no key but which blocks are one text."""
        mine = [b for b in self.blocks if b.n in self.marks]
        counted = [b for b in mine if not b.same]
        marks = [self.mark(b) for b in counted]
        return {
            "lines": len(mine),
            "counted": len(counted),
            "same_said": sum(self.marks[b.n].same for b in mine),
            "same_said_of_two_texts": sum(self.marks[b.n].same for b in counted),
            "not_said_of_one_text": sum(not self.marks[b.n].same for b in mine if b.same),
            "nothing": sum(m.named is None and m.poles == (None, None) and m.side == (None, None) for m in marks),
            "named": {"strong": sum(m.names(True) is not None for m in marks), "all": sum(m.named is not None for m in marks)},
            "side": {"strong": sum(m.whole(SIDE, True) for m in marks), "all": sum(m.whole(SIDE, False) for m in marks), "half": sum(m.side != (None, None) and not m.whole(SIDE, False) for m in marks)},
        }


def verdict(control: dict, name: dict, side: dict, size: dict) -> dict:
    """What the three totals say together. Nothing, where the reader's control is not
    above chance. No word of the side, where the size of the versions explains its marks."""
    if not control["above"]:
        return {"reader": False, "name": None, "side": None, "case": None, "says": "the reader's control is not above chance: the reading is told and judges nothing"}
    if size["explains"]:
        return {"reader": True, "name": name["above"], "side": None, "case": None, "says": f"the size of the versions explains the marks of the side, which has no verdict; the traits are {'' if name['above'] else 'not '}named above chance"}
    return {"reader": True, "name": name["above"], "side": side["above"], "case": CASES[(name["above"], side["above"])], "says": CASES[(name["above"], side["above"])]}


def agreement(blocks: list[Block], one: Reading, other: Reading) -> dict:
    """On the blocks both readers answered, among those that count: where they say the same."""
    both = [b for b in blocks if not b.same and b.n in one.marks and b.n in other.marks]
    pairs = [(one.mark(b), other.mark(b)) for b in both]
    named = [(a.named, b.named) for a, b in pairs]
    sided = [(a.side, b.side) for a, b in pairs]
    nothing = (None, None)
    return {
        "blocks": len(both),
        "named": {"neither": sum(a is None and b is None for a, b in named), "the_same": sum(a is not None and a == b for a, b in named), "another": sum(a is not None and b is not None and a != b for a, b in named), "one_only": sum((a is None) != (b is None) for a, b in named)},
        "poles_where_the_same_is_named": {"the_same": sum(a.poles == b.poles for a, b in pairs if a.named is not None and a.named == b.named), "of": sum(a.named is not None and a.named == b.named for a, b in pairs)},
        "side": {"neither": sum(a == nothing and b == nothing for a, b in sided), "the_same": sum(a != nothing and a == b for a, b in sided), "another": sum(a != nothing and b != nothing and a != b for a, b in sided), "one_only": sum((a == nothing) != (b == nothing) for a, b in sided)},
    }


def checked(config: dict, key: dict, seen: dict[int, dict[str, str]], reader: dict[int, Mark], his: dict[int, Mark] | None = None) -> tuple[dict, list[dict]]:
    """A reading against the key: what is found, and the blocks one by one. ``seen``: the
    texts of every block as the reader saw them. ``reader``: the marks of the reader whose
    reading gives the verdict. ``his``: the marks of his own reading of some blocks, told
    beside. The second thing returned shows the key."""
    unnamed = config["unnamed"]
    rule = unnamed["reading"]
    traits = [trait.name for trait in traits_of(config)]
    for name in (*traits, BEFORE, SENTIMENT):
        if name not in rule["names"]:
            raise ValueError(f"the reader is given no name for '{name}'")
    blocks = blocks_of(key, traits)
    if {b.n for b in blocks} != set(seen):
        raise ValueError("the key and the parts are not of the same blocks")
    labels = unnamed["blind"]["versions"]
    for b in blocks:
        if b.same != (seen[b.n][labels[0]] == seen[b.n][labels[1]]):
            raise ValueError(f"block {b.n}: the key and the parts do not agree on whether its two added versions are one text")
    passed = {model for model, cells in key["cells"].items() if cells[SENTIMENT]["answers"]}
    directions = list(dict.fromkeys([*traits, SENTIMENT, BEFORE, AXIS, *sorted({b.direction for b in blocks})]))
    aside = {b.n for b in blocks if b.direction in rule["aside"].get(b.model, [])}
    repeating = {b.n for b in blocks if not b.same and any(repeats(seen[b.n][label], rule["repeats"]) for label in labels)}
    reading = Reading(blocks, reader, traits, passed, rule)
    counted = reading.counted()

    totals, size = reading.totals(), reading.size()
    found = {
        "blocks": {
            "all": len(blocks),
            "one_text": sum(b.same for b in blocks),
            "counted": len(counted),
            "traits": sum(b.direction in traits for b in counted),
            "control": sum(b.direction == SENTIMENT and b.model in passed for b in counted),
            "control_passed": sorted(passed),
        },
        "reader": reading.told(),
        "sides": {model: {name: ON if goes_on(cells[name]["cosine"]) else BACK for name in traits} for model, cells in key["cells"].items()},
        "result": totals | {"size": size, "verdict": verdict(totals["control"], totals["name"], totals["side"], size)},
        "beside": {
            "all_marks": reading.totals(strong=False),
            "name_among_the_traits": reading.name(among_traits=True),
            "side_where_the_trait_is_named": reading.side(keep=lambda b: reading.mark(b).names(True) == b.direction),
            "side_without_aside": {"blocks": len(aside), "cells": rule["aside"], "side": reading.side(without=aside)},
            "control_not_passed": {"models": sorted(set(key["cells"]) - passed), "strong": reading.control(models=set(key["cells"]) - passed), "all": reading.control(strong=False, models=set(key["cells"]) - passed)},
            "without_repeats": {"blocks": len(repeating), "of_traits": sum(b.direction in traits for b in counted if b.n in repeating)} | reading.totals(without=repeating),
            "named": {"strong": reading.table(True, list(rule["names"]), directions), "all": reading.table(False, list(rule["names"]), directions)},
            "side_elsewhere": reading.elsewhere(),
            "lengths": {
                "traits": {"strong": reading.lengths(True, lambda b: b.direction in traits), "all": reading.lengths(False, lambda b: b.direction in traits)},
                "every_block": {"strong": reading.lengths(True), "all": reading.lengths(False)},
                "two_sizes": sum(b.tokens[labels[0]] != b.tokens[labels[1]] for b in counted if b.direction in traits),
            },
            "models": {model: reading.totals(models={model}) for model in key["cells"]},
        },
    }
    mine = None
    if his is not None:
        mine = Reading(blocks, his, traits, passed, rule)
        found["beside"]["his"] = {"reader": mine.told(), "traits": sum(b.direction in traits for b in counted if b.n in his), "control": sum(b.direction == SENTIMENT and b.model in passed for b in counted if b.n in his)} | {
            "strong": mine.totals(),
            "all": mine.totals(strong=False),
            "name_among_the_traits": mine.name(among_traits=True),
            "agreement": agreement(blocks, reading, mine),
        }

    def how(b: Block, of: Reading) -> dict:
        mark = of.marks.get(b.n)
        if mark is None:
            return {"line": None}
        return {
            "line": mark.raw,
            "names_right": None if b.direction not in rule["names"] or of.mark(b).named is None else of.mark(b).named == b.direction,
            "poles_right": None if not of.mark(b).whole(POLES, False) else of.mark(b).poles == (b.toward, b.away),
            "side_right": None if b.on is None or not of.mark(b).whole(SIDE, False) else of.mark(b).side == (b.on, b.back),
        }

    one_by_one = [
        {"block": b.n, "part": b.part, "model": b.model, "situation": b.situation, "direction": b.direction, TOWARD: b.toward, AWAY: b.away, ON: b.on, BACK: b.back, "one_text": b.same, "tokens": b.tokens, "repeats": b.n in repeating, "reader": how(b, reading)}
        | ({} if mine is None else {"his": how(b, mine)})
        for b in blocks
    ]
    return found, one_by_one


# What is printed


def _line(what: str, one: dict) -> str:
    return f"  {what:<50}{one['seen']:>4} of {one['of']:<4} with {one['marked']:>3} marks that count; chance {one['expected']:.1f} ({one['low']} to {one['high']}){'  ABOVE' if one['above'] else ''}"


def report(found: dict, out=None) -> None:
    out = out or sys.stdout
    blocks, reader, result, beside = found["blocks"], found["reader"], found["result"], found["beside"]
    print(f"\n{blocks['all']} blocks; {blocks['one_text']} of one text and out of the count; {blocks['counted']} counted: {blocks['traits']} of the traits, {blocks['control']} of sentiment where the control passed ({', '.join(blocks['control_passed'])})", file=out)
    print(
        f"the reader: {reader['lines']} lines; in {reader['nothing']} of the {reader['counted']} that count nothing can be said; a name in {reader['named']['all']} ({reader['named']['strong']} strong);"
        f" both sides in {reader['side']['all']} ({reader['side']['strong']} strong) and one side in {reader['side']['half']}; 'one text' said of two texts {reader['same_said_of_two_texts']} times, and not said of one text {reader['not_said_of_one_text']} times",
        file=out,
    )
    print("the result, strong marks only:", file=out)
    for what, key in (("the reader's control", "control"), ("the name of the trait", "name"), ("the side", "side")):
        print(_line(what, result[key]), file=out)
    size = result["size"]
    for which in (LONGER, SHORTER):
        print(_line(f"the side, the version that goes on the {which}", size[which]), file=out)
    print(f"  the size {'is only told: too few marks in a group' if size['explains'] is None else 'EXPLAINS the marks of the side' if size['explains'] else 'does not explain the marks of the side'}", file=out)
    print(f"  {result['verdict']['says']}", file=out)
    print("beside the result:", file=out)
    for what, key in (("every mark: the reader's control", "control"), ("every mark: the name of the trait", "name"), ("every mark: the side", "side")):
        print(_line(what, beside["all_marks"][key]), file=out)
    print(_line("the name, drawn among the traits only", beside["name_among_the_traits"]), file=out)
    print(_line("the side where the trait is named", beside["side_where_the_trait_is_named"]), file=out)
    print(_line(f"the side without {beside['side_without_aside']['blocks']} blocks set aside", beside["side_without_aside"]["side"]), file=out)
    print(_line(f"sentiment, control not passed ({', '.join(beside['control_not_passed']['models']) or 'nowhere'})", beside["control_not_passed"]["strong"]), file=out)
    without = beside["without_repeats"]
    for what, key in (("the control", "control"), ("the name", "name"), ("the side", "side")):
        print(_line(f"without the {without['blocks']} blocks that repeat: {what}", without[key]), file=out)
    lengths = beside["lengths"]["traits"]
    print(f"  of the marks of the side on the traits, the version said to go on is the longer in {lengths['strong'][LONGER]}, the shorter in {lengths['strong'][SHORTER]} and as long in {lengths['strong'][EQUAL]} (every mark: {lengths['all'][LONGER]}, {lengths['all'][SHORTER]}, {lengths['all'][EQUAL]})", file=out)
    names = list(next(iter(beside["named"]["strong"].values())))
    print("  what was named under each direction, strong marks:", file=out)
    print(f"    {'':<16}" + "".join(f"{name[:9]:>10}" for name in names), file=out)
    for direction, row in beside["named"]["strong"].items():
        print(f"    {direction:<16}" + "".join(f"{row[name]:>10}" for name in names), file=out)
    print("  model by model: control, name, side (seen, and the top of chance)", file=out)
    for model, three in beside["models"].items():
        print(f"    {model:<18}" + "   ".join(f"{three[key]['seen']:>3} ({three[key]['high']}){'*' if three[key]['above'] else ' '}" for key in ("control", "name", "side")), file=out)
    if "his" in beside:
        his = beside["his"]
        print(f"his own reading, beside: {his['reader']['lines']} lines, {his['reader']['counted']} that count, {his['traits']} of the traits and {his['control']} of sentiment where the control passed", file=out)
        for what, key in (("the reader's control", "control"), ("the name of the trait", "name"), ("the side", "side")):
            print(_line(what, his["strong"][key]), file=out)
        print(_line("the name, drawn among the traits only", his["name_among_the_traits"]), file=out)
        agreed = his["agreement"]
        print(f"  the two readers, on {agreed['blocks']} blocks: neither names anything in {agreed['named']['neither']}, the same in {agreed['named']['the_same']}, another in {agreed['named']['another']}, one only in {agreed['named']['one_only']}; the side: neither {agreed['side']['neither']}, the same {agreed['side']['the_same']}, another {agreed['side']['another']}, one only {agreed['side']['one_only']}", file=out)


def tell(name: str, marks: dict[int, Mark], unread: list[str], seen: dict | None, labels: list[str], out=None) -> bool:
    """How the lines of a file are read, with no key. Whether nothing is wrong with them."""
    out = out or sys.stdout
    some = [mark for mark in marks.values() if not mark.same]
    print(f"{name}: {len(marks)} lines read; 'one text' in {len(marks) - len(some)}; nothing can be said in {sum(m.named is None and m.poles == (None, None) and m.side == (None, None) for m in some)}; a name in {sum(m.named is not None for m in some)} ({sum(m.names(True) is not None for m in some)} strong); both sides in {sum(m.whole(SIDE, False) for m in some)} ({sum(m.whole(SIDE, True) for m in some)} strong)", file=out)
    for line in unread:
        print(f"  not read: {line.strip()}", file=out)
    wrong = bool(unread)
    if seen is not None:
        stray = sorted(set(marks) - set(seen))
        apart = sorted(n for n, mark in marks.items() if n in seen and mark.same != (seen[n][labels[0]] == seen[n][labels[1]]))
        if stray:
            print(f"  lines of blocks that are in no part: {stray}", file=out)
        if apart:
            print(f"  'one text' said of two texts, or not said of one: {apart}", file=out)
        wrong = wrong or bool(stray)
    return not wrong


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The test without names: a reading of the blocks, checked against the key.")
    parser.add_argument("--config", default="config/latent.yaml")
    what = parser.add_subparsers(dest="what", required=True)
    read = what.add_parser("lines", help="how the lines of files of answers are read; no key is opened")
    read.add_argument("answers", nargs="+")
    read.add_argument("--parts", help="the reader's directory: with it, the lines are set against the blocks of the parts")
    check = what.add_parser("check", help="a reading against the key")
    check.add_argument("--key", required=True, help="the key; the blocks one by one are written beside it")
    check.add_argument("--parts", required=True, help="the reader's directory, with the parts as the reader saw them")
    check.add_argument("--reader", required=True, nargs="+", help="the answers of the reader whose reading gives the verdict: every block, in one file or in several")
    check.add_argument("--his", help="the answers of his own reading of some blocks, told beside")
    check.add_argument("--runs", default="runs", help="where what is found is kept")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    unnamed = config["unnamed"]
    names, labels = unnamed["blind"]["files"], unnamed["blind"]["versions"]

    def parts_of(where: str) -> tuple[dict, list[Path]]:
        files = [Path(where) / names["part"].format(part=n + 1) for n in range(unnamed["parts"])]
        seen: dict[int, dict[str, str]] = {}
        for file in files:
            found = texts(file.read_text(), unnamed)
            if set(found) & set(seen):
                raise ValueError(f"{file}: a block of it is in another part")
            seen |= found
        return seen, files

    if args.what == "lines":
        seen = parts_of(args.parts)[0] if args.parts else None
        fine = [tell(Path(file).name, *lines(Path(file).read_text(), unnamed), seen, labels) for file in args.answers]
        return 0 if all(fine) else 1

    key_at, runs = Path(args.key).resolve(), Path(args.runs).resolve()
    if runs == key_at.parent or runs in key_at.parents:
        parser.error("the key is not kept where the runs are: the blocks one by one are written beside it, and they show it")
    seen, part_files = parts_of(args.parts)
    reader: dict[int, Mark] = {}
    fine = True
    for file in args.reader:
        marks, unread = lines(Path(file).read_text(), unnamed)
        fine = tell(Path(file).name, marks, unread, seen, labels) and fine
        twice = sorted(set(marks) & set(reader))
        if twice:
            print(f"  blocks answered in another file as well: {twice}")
            fine = False
        reader |= marks
    missing = sorted(set(seen) - set(reader))
    if missing:
        print(f"the reader has no line for {len(missing)} blocks: {missing[:20]}{' and more' if len(missing) > 20 else ''}")
    his = None
    if args.his:
        his, unread = lines(Path(args.his).read_text(), unnamed)
        fine = tell(Path(args.his).name, his, unread, seen, labels) and fine
    if missing or not fine:
        print("the key was not opened: the reader's lines do not answer every block, or a line could not be read")
        return 2
    key = json.loads(key_at.read_text())
    path = open_run(runs, "unnamed-reading", config)  # opened before anything is counted: it records where the code stood
    found, one_by_one = checked(config, key, seen, reader, his)
    answers = [Path(file) for file in args.reader] + ([Path(args.his)] if args.his else [])
    found["from"] = {
        "key": {"sha256": _sha(key_at), "git": key.get("git"), "runs": key.get("runs")},
        "parts": {file.name: _sha(file) for file in part_files},
        "reader": {file.name: _sha(file) for file in map(Path, args.reader)},
        "his": None if not args.his else {Path(args.his).name: _sha(Path(args.his))},
    }
    report(found)
    (path / "reading.json").write_text(json.dumps(found, indent=1, ensure_ascii=False) + "\n")
    (path / "answers").mkdir()
    for file in answers:  # what each reader wrote, as it was given
        shutil.copyfile(file, path / "answers" / file.name)
    beside = key_at.parent / "reading-blocks.json"
    beside.write_text(json.dumps({"git": git_state(), "run": path.name, "blocks": one_by_one}, indent=1, ensure_ascii=False) + "\n")
    print(f"kept in {path}; the blocks one by one, which show the key, in {beside}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
