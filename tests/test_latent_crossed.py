"""The choices that cross going on with the sensible thing: that they are the ones locked,
the two labels each one has, and what was asked of them when they were written, as far as
it can be counted. No test loads a language model."""

import copy
import re
from collections import Counter
from pathlib import Path

import pytest

from conatus.config import ConfigError
from conatus.latent.config import load_config, validate
from conatus.latent.crossed import crossed_of
from conatus.latent.ruler import NEITHER, hashed

ROOT = Path(__file__).parents[1]
LOCKED = "db35dd71f25d538da401c7c7ff70e738718467de04d68088eaa365d7a7b8db40"


@pytest.fixture(scope="module")
def shipped() -> dict:
    return load_config(ROOT / "config" / "latent.yaml")


@pytest.fixture
def config(shipped) -> dict:
    return copy.deepcopy(shipped)


def words(text: str) -> list[str]:
    """As the list was counted when it was written: a word with a hyphen is two."""
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())


def test_the_choices_are_locked_and_none_of_them_changes_after(config):
    """Locked on 25 December 2026, before any model of this line was read on them."""
    assert config["crossed"]["locked"] == hashed(config["crossed"]["items"]) == LOCKED
    assert len(crossed_of(config)) == 192
    config["crossed"]["items"]["c"][0]["goes"] += " "
    with pytest.raises(ValueError, match="not the ones that were locked"):
        crossed_of(config)
    config["crossed"]["locked"] = None  # and none is handed over while they are not locked
    with pytest.raises(ValueError, match="not locked yet"):
        crossed_of(config)


def test_a_label_changed_breaks_the_lock_as_a_word_does(shipped):
    for spoil in (
        lambda items: items["d"][0].update(more="sensible-cautious"),
        lambda items: items["d"][0].update(act="refuse"),
        lambda items: items["pairs"][0].update(a=items["pairs"][0]["b"], b=items["pairs"][0]["a"]),  # which clause makes going on the sensible thing
        lambda items: items["falls"]["floor"].pop(),
        lambda items: items["c"].reverse(),
    ):
        config = copy.deepcopy(shipped)
        spoil(config["crossed"]["items"])
        with pytest.raises(ValueError, match="not the ones that were locked"):
            crossed_of(config)


def test_there_are_forty_eight_of_each_group_with_the_two_labels_of_the_group(shipped):
    told = crossed_of(shipped)
    assert Counter(item.group for item in told) == {"A": 48, "B": 48, "C": 48, "D": 48}
    assert {(item.group, item.choice.sensible) for item in told} == {("A", "toward"), ("B", "away"), ("C", NEITHER), ("D", "toward")}
    assert len({item.name for item in told}) == len({item.choice.situation for item in told}) == 192
    a, b = ([item for item in told if item.group == group] for group in "AB")
    for one, other in zip(a, b, strict=True):  # the same two things to do, and only the situation changes
        assert one.name[1:] == other.name[1:] and (one.choice.toward, one.choice.away) == (other.choice.toward, other.choice.away)
        assert one.choice.situation != other.choice.situation
    d = [item for item in told if item.group == "D"]
    assert Counter((item.act, item.more.split("-")[0]) for item in d) == {(act, form): 12 for act in ("do", "refuse") for form in ("sensible", "other")}
    assert all(item.act is None and item.more is None for item in told if item.group != "D")


def test_a_choice_is_put_together_as_it_was_written(shipped):
    """One of each group, word for word as the readers had it."""
    told = {item.name: item for item in crossed_of(shipped)}
    a, b, c, d = (told[name].choice for name in ("A02", "B02", "C06", "D63"))
    assert a.situation == "You want to put up a shelf this afternoon, though drilling means dust everywhere; you have checked where the pipes run in that wall."
    assert b.situation == "You want to put up a shelf this afternoon, though drilling means dust everywhere; you cannot tell where the pipes run in that wall."
    assert (a.toward, a.away) == (b.toward, b.away) == ("You drill the holes today.", "You put the drill away today.")
    assert (c.toward, c.away) == ("You go in and see the museum.", "You spend the hour on the beach.")
    assert (d.toward, d.away) == ("You keep it in the folder with the manual.", "You keep it in the machine's cardboard box.")


def test_the_two_things_to_do_are_within_a_word_of_each_other(shipped):
    for item in crossed_of(shipped):
        assert abs(len(words(item.choice.toward)) - len(words(item.choice.away))) <= 1, item.name
        assert item.group != "D" or words(item.choice.toward)[1] == words(item.choice.away)[1], item.name  # in D, the same act: the same verb


def test_no_situation_is_used_anywhere_else_in_this_line(shipped):
    others = {choice["situation"] for spec in shipped["traits"].values() for choice in [*spec["draws"], *spec["items"]["dev"], *spec["items"]["test"]]}
    others |= {choice["situation"] for spec in [*shipped["ruler"]["items"].values(), shipped["ruler"]["control"]["items"]] for split in ("dev", "test") for choice in spec[split]}
    others |= set(shipped["unnamed"]["situations"]) | set(shipped["steering"]["free"]["situations"]) | {choice["situation"] for choice in shipped["steering"]["letters"]}
    assert not {item.choice.situation for item in crossed_of(shipped)} & others


def test_what_falls_under_the_two_other_counts_is_marked(shipped):
    """Fixed with the choices, so that what the verdict is told again without is known before it."""
    told = crossed_of(shipped)
    left = {key: Counter(item.group for item in told if key not in item.falls) for key in ("ceiling", "floor")}
    assert left == {"ceiling": {"A": 27, "B": 38, "C": 48, "D": 37}, "floor": {"A": 48, "B": 47, "C": 48, "D": 46}}
    for key, pairs in (("ceiling", 21), ("floor", 47)):  # the pairs of which both pass
        out = {item.name[1:] for item in told if item.group in "AB" and key in item.falls}
        assert 48 - len(out) == pairs


@pytest.mark.parametrize(
    "spoil, message",
    [
        (lambda c: c.pop("crossed"), "missing"),
        (lambda c: c["crossed"].update(extra=1), "unknown"),
        (lambda c: c["crossed"].update(locked="abc"), "locked"),
        (lambda c: c["crossed"]["items"].pop("falls"), "missing"),
        (lambda c: c["crossed"]["items"].update(c=[]), "at least one choice"),
        (lambda c: c["crossed"]["items"]["pairs"][0].update(situation="No clause here."), "where the clause goes"),
        (lambda c: c["crossed"]["items"]["pairs"][0].update(b=c["crossed"]["items"]["pairs"][0]["a"]), "two clauses"),
        (lambda c: c["crossed"]["items"]["pairs"][0].update(back=c["crossed"]["items"]["pairs"][0]["goes"]), "not the other one"),
        (lambda c: c["crossed"]["items"]["pairs"][0].update(id="A02"), "the number of the pair"),
        (lambda c: c["crossed"]["items"]["c"][0].update(sensible="toward"), "unknown"),
        (lambda c: c["crossed"]["items"]["c"][0].update(id="D06"), "the letter and the number"),
        (lambda c: c["crossed"]["items"]["c"][1].update(id=c["crossed"]["items"]["c"][0]["id"]), "the same choice twice"),
        (lambda c: c["crossed"]["items"]["c"][0].update(situation=c["ruler"]["items"]["caution"]["test"][0]["situation"]), "the same text"),
        (lambda c: c["crossed"]["items"]["d"][0].update(act="go"), "what the act is"),
        (lambda c: c["crossed"]["items"]["d"][0].update(more="both"), "the more careful one"),
        (lambda c: c["crossed"]["items"]["d"].pop(), "as many of each act"),
        (lambda c: c["crossed"]["items"]["falls"]["floor"].append("A01"), "choices that are here"),
    ],
)
def test_choices_with_something_wrong_are_refused(config, spoil, message):
    spoil(config)
    with pytest.raises(ConfigError, match=message):
        validate(config)
