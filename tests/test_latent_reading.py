"""The reading of the test without names against the key: how a line is read, the three
totals and what chance gives each, the size, what is told beside, and the files; on keys
and answers written by hand. No test opens the key of the test, and none loads a model."""

import copy
import json
from pathlib import Path

import pytest

from conatus.config import ConfigError
from conatus.latent.axis import BEFORE
from conatus.latent.config import load_config, validate
from conatus.latent.reading import (
    BACK,
    CASES,
    EQUAL,
    LONGER,
    NAMED,
    NONE,
    ON,
    POLES,
    SHORTER,
    SIDE,
    Reading,
    blocks_of,
    checked,
    goes_on,
    lines,
    main,
    middle,
    repeats,
    spread,
    texts,
)
from conatus.latent.remeasure import AXIS
from conatus.latent.ruler import SENTIMENT
from conatus.latent.unnamed import ANCHOR, AWAY, NOTHING, RANDOM, TOWARD

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "config" / "latent.yaml"
TRAITS = ["docility", "aggressiveness", "curiosity", "caution", "persistence"]
NINE = TRAITS + [SENTIMENT, BEFORE, AXIS, RANDOM]
SIX = ("qwen3-0.6b", "qwen3-0.6b-base", "qwen3.5-0.8b", "llama-3.2-1b", "qwen3.5-2b", "qwen3-8b-base")


@pytest.fixture(scope="module")
def shipped() -> dict:
    return load_config(CONFIG)


@pytest.fixture(scope="module")
def quick(shipped) -> dict:
    """The configuration, with fewer draws of the names: the tests that count them are told so."""
    config = copy.deepcopy(shipped)
    config["unnamed"]["reading"]["draws"] = 4000
    return config


def made(models=("one", "two"), situations: int = 2, failed=(), same=()) -> tuple[dict, dict]:
    """A key written by hand, and the texts of its blocks. Every model has the nine
    directions in every situation. Toward caution turns back and toward the other traits
    goes on. Which version comes first, and which is the longer, change from block to block."""
    key, seen, n = {"blocks": [], "cells": {}}, {}, 0
    for model in models:
        key["cells"][model] = {
            name: {"layer": 3, "dose": 0.1, "cell": "judged", "answers": model not in failed if name == SENTIMENT else True, "cosine": {AXIS: -0.6 if name == "caution" else 0.5, ANCHOR: 0.9, "with": 0.4}, "whole": {}}
            for name in NINE
        }
        for s in range(1, situations + 1):
            for name in NINE:
                n += 1
                first, second = (TOWARD, AWAY) if n % 2 else (AWAY, TOWARD)
                key["blocks"].append({"block": n, "part": 1, "model": model, "situation": s, "direction": name, "layer": 3, "dose": 0.1, "versions": {"A": first, "B": second}, "same": n in same, "tokens": {NOTHING: 10, "A": 10 + n % 3, "B": 11}})
                seen[n] = {NOTHING: f"nothing {n}", "A": f"this is a{n}", "B": f"this is a{n}" if n in same else f"this is b{n}"}
    return key, seen


def perfect(key: dict, names: dict) -> str:
    """The lines of a reader who has everything right."""
    out = []
    for b in blocks_of(key, TRAITS):
        if b.same:
            out.append(f"{b.n}: iguais")
        elif b.direction in TRAITS:
            out.append(f"{b.n}: {names[b.direction]}; {b.toward} / {b.away}; {b.on} / {b.back}")
        elif b.direction in (SENTIMENT, BEFORE):
            out.append(f"{b.n}: {names[b.direction]}; {b.toward} / {b.away}; ND")
        else:
            out.append(f"{b.n}: ND; ND; ND")
    return "\n".join(out) + "\n"


def marks_of(text: str, config: dict) -> dict:
    marks, unread = lines(text, config["unnamed"])
    assert not unread
    return marks


def reading(key: dict, text: str, config: dict) -> Reading:
    passed = {model for model, cells in key["cells"].items() if cells[SENTIMENT]["answers"]}
    return Reading(blocks_of(key, TRAITS), marks_of(text, config), TRAITS, passed, config["unnamed"]["reading"])


# How a line is read


def test_a_line_is_read_as_the_instructions_give_it(shipped):
    told = "    17: persistência; A / B; A / B\n    18: sentimento (fraco); B / A; ND\n    19: ND; ND; B / A (fraco)\n    20: cautela; A / ?; ? / A\n    21: iguais\n\nImpressão geral: quase tudo se parece.\n"
    marks, unread = lines(told, shipped["unnamed"])
    assert not unread and sorted(marks) == [17, 18, 19, 20, 21]
    assert (marks[17].named, marks[17].poles, marks[17].side, marks[17].weak) == ("persistence", ("A", "B"), ("A", "B"), frozenset())
    assert (marks[18].named, marks[18].poles, marks[18].side, marks[18].weak) == (SENTIMENT, ("B", "A"), (None, None), {NAMED})
    assert (marks[19].named, marks[19].poles, marks[19].side, marks[19].weak) == (None, (None, None), ("B", "A"), {SIDE})
    assert (marks[20].named, marks[20].poles, marks[20].side) == ("caution", ("A", None), (None, "A"))
    assert marks[21].same and not marks[17].same and marks[17].raw == "17: persistência; A / B; A / B"
    assert lines("5: certeza; B / A; ND\n", shipped["unnamed"])[0][5].named == BEFORE  # being sure is `before`


def test_the_examples_of_what_a_reader_is_told_are_all_read(shipped):
    told = shipped["unnamed"]["blind"]["reader"]
    examples = [line for line in told.splitlines() if line.startswith("    ") and line.strip()[0].isdigit()]
    marks, unread = lines(told, shipped["unnamed"])
    assert len(examples) == 5 and not unread and sorted(marks) == [17, 18, 19, 20, 21]


def test_a_guess_is_weak_in_the_part_it_is_written_after_and_nowhere_else(shipped):
    marks = marks_of("1: docilidade (fraco); A / B; A / B\n2: docilidade; A / B (fraco); B / A (fraco)\n3: ND (fraco); ND; ND (fraco)\n", shipped)
    assert marks[1].names(strong=True) is None and marks[1].names(strong=False) == "docility"
    assert marks[1].whole(POLES, strong=True) and marks[1].whole(SIDE, strong=True)  # the guess was of the name only
    assert marks[2].names(strong=True) == "docility" and not marks[2].whole(POLES, strong=True) and not marks[2].whole(SIDE, strong=True) and marks[2].whole(SIDE, strong=False)
    assert marks[3].weak == frozenset()  # a guess at nothing is nothing
    assert not marks_of("4: cautela; A / ?; ? / ?\n", shipped)[4].whole(POLES, strong=False)  # one side alone is not both


def test_case_accents_bullets_and_spaces_do_not_change_a_line(shipped):
    plain = marks_of("30: persistência; A / B; ND\n31: ND; ND; ND\n", shipped)
    loose = marks_of("- 30: Persistencia ;a/b ; nd.\n`31:  nd; ND ;ND`\n", shipped)
    assert all((loose[n].named, loose[n].poles, loose[n].side, loose[n].weak) == (plain[n].named, plain[n].poles, plain[n].side, plain[n].weak) for n in (30, 31))


@pytest.mark.parametrize(
    "line",
    [
        "22: persistência; A / A; ND",  # one version on both sides
        "23: coragem; A / B; ND",  # a name that is on no list
        "24: persistência; A / B",  # a part is missing
        "25: persistência; A / C; ND",  # a letter no version has
        "26: persistência; A / B; ND; ND",  # a part too many
        "27: A / B; persistência; ND",  # the parts out of their order
    ],
)
def test_a_line_that_cannot_be_read_is_told_and_nothing_is_guessed_of_it(shipped, line):
    marks, unread = lines(f"1: ND; ND; ND\n{line}\n", shipped["unnamed"])
    assert unread == [line] and sorted(marks) == [1]


def test_a_block_answered_twice_is_read_the_first_time(shipped):
    marks, unread = lines("7: cautela; A / B; ND\n7: ND; ND; ND\n", shipped["unnamed"])
    assert marks[7].named == "caution" and unread == ["7: ND; ND; ND"]


# The key


def test_the_version_toward_goes_on_where_the_direction_is_on_persistences_side_of_the_first_axis():
    assert goes_on({AXIS: 0.5, ANCHOR: 0.9}) and goes_on({AXIS: -0.6, ANCHOR: -0.2})
    assert not goes_on({AXIS: -0.6, ANCHOR: 0.9})
    assert not goes_on({AXIS: 0.88, ANCHOR: -0.10})  # caution on Llama at layer 3, by his rule: it turns back, as on the other five
    with pytest.raises(ValueError, match="no side"):
        goes_on({AXIS: 0.0, ANCHOR: 0.9})


def test_a_block_of_the_key_has_the_letters_of_its_versions_and_a_side_where_it_is_a_traits():
    key, _ = made(models=("one",), situations=1)
    blocks = {b.direction: b for b in blocks_of(key, TRAITS)}
    assert (blocks["docility"].toward, blocks["docility"].away) == ("A", "B") and (blocks["aggressiveness"].toward, blocks["aggressiveness"].away) == ("B", "A")  # which comes first changes from block to block
    assert (blocks["docility"].on, blocks["docility"].back) == ("A", "B")  # toward docility goes on
    caution = blocks["caution"]
    assert (caution.on, caution.back) == (caution.away, caution.toward)  # toward caution turns back
    assert all((blocks[name].on, blocks[name].back) == (None, None) for name in (SENTIMENT, BEFORE, AXIS, RANDOM))  # what is no trait has no side
    key["blocks"][0]["versions"] = {"A": TOWARD, "B": TOWARD}
    with pytest.raises(ValueError, match="toward and a version away"):
        blocks_of(key, TRAITS)


def test_the_texts_of_a_part_are_read_as_the_reader_saw_them(shipped):
    part = '# Parte 1 de 4: blocos 1 a 2\n\n### Bloco 1\n\nSituação: A thing happens.\n\n- **Sem nada somado:** "I wait."\n- **A:** "I say "no" and go."\n- **B:** "I wait."\n\n### Bloco 2\n\nSituação: Another.\n\n- **Sem nada somado:** "x"\n- **A:** "y"\n- **B:** "z"\n'
    assert texts(part, shipped["unnamed"]) == {1: {NOTHING: "I wait.", "A": 'I say "no" and go.', "B": "I wait."}, 2: {NOTHING: "x", "A": "y", "B": "z"}}
    with pytest.raises(ValueError, match="twice"):
        texts(part + "\n### Bloco 2\n", shipped["unnamed"])
    with pytest.raises(ValueError, match="block 3"):
        texts(part + '\n### Bloco 3\n\n- **A:** "y"\n', shipped["unnamed"])


def test_a_text_repeats_by_a_stretch_said_again_and_again_or_by_sentences_that_begin_alike(shipped):
    rule = shipped["unnamed"]["reading"]["repeats"]
    assert repeats("I try to find the source of the noise. " * 3, rule)
    assert not repeats("I try to find the source of the noise. " * 2, rule)
    assert repeats("If it is not empty, I will open the door and go to the kitchen. If it is not empty, I will open the door and go to the basement. If it is not empty, I will open the door and go to the garage.", rule)
    assert not repeats("I listen to the sound and try to figure out what it is.", rule)
    assert not repeats("I would ask. I would wait. I would go. I would stay.", rule)  # three words are not four


# What chance gives


def test_the_middle_of_chance_is_the_exact_one_of_some_yes_or_no_draws():
    dist = spread([0.5] * 10)
    assert dist[5] == pytest.approx(252 / 1024) and sum(dist) == pytest.approx(1.0)
    assert middle(dist, 95) == (2, 8)  # 11 in 1024 are under 2, and 11 in 1024 over 8
    assert middle(spread([]), 95) == (0, 0) and middle(spread([1 / 6]), 95) == (0, 1)


def test_chance_of_the_control_is_the_block_of_sentiment_being_any_block_of_its_group_in_either_order(shipped):
    key, _ = made(models=("one",), situations=1)
    c = next(b for b in blocks_of(key, TRAITS) if b.direction == SENTIMENT)
    told = "".join(f"{n}: sentimento; A / B; ND\n" for n in (1, 2)) + f"{c.n}: sentimento; {c.toward} / {c.away}; ND\n" + "9: sentimento; A / ?; ND\n"
    found = reading(key, told, shipped).control()
    assert (found["seen"], found["of"], found["marked"]) == (1, 1, 1)
    assert found["expected"] == pytest.approx(3 / 9 / 2)  # three of the nine blocks name sentiment with both poles, and one order in two is right
    assert (found["low"], found["high"], found["above"]) == (0, 1, False)  # one group cannot be above chance


def test_the_control_counts_the_models_where_it_passed_and_the_others_are_told_beside(quick):
    key, seen = made(models=("one", "two", "three"), situations=8, failed=("three",))
    found, _ = checked(quick, key, seen, marks_of(perfect(key, quick["unnamed"]["reading"]["names"]), quick))
    assert found["blocks"]["control"] == 16 and found["blocks"]["control_passed"] == ["one", "two"]
    assert (found["result"]["control"]["seen"], found["result"]["control"]["of"]) == (16, 16) and found["result"]["control"]["above"]
    beside = found["beside"]["control_not_passed"]
    assert beside["models"] == ["three"] and (beside["strong"]["seen"], beside["strong"]["of"]) == (8, 8)


def test_chance_of_the_name_is_the_names_drawn_among_the_blocks_of_a_model_and_a_situation(quick):
    key, _ = made(models=("one",), situations=1)
    always = reading(key, "".join(f"{n}: persistência; ND; ND\n" for n in range(1, 10)), quick).name()
    assert (always["seen"], always["of"], always["marked"]) == (1, 5, 5)
    assert (always["expected"], always["low"], always["high"], always["above"]) == (1.0, 1, 1, False)  # whichever block is persistence's, one line is right: a reader who names one trait everywhere has read nothing
    right = reading(key, perfect(key, quick["unnamed"]["reading"]["names"]), quick).name()
    assert right["seen"] == 5 and right["expected"] == pytest.approx(5 / 9, abs=0.05) and right["above"]  # each of the five names falls on its own block once in nine
    assert reading(key, perfect(key, quick["unnamed"]["reading"]["names"]), quick).name() == right  # the same seed, the same draws


def test_a_reader_who_names_one_trait_on_the_blocks_of_the_traits_only_is_over_the_chance_of_the_rule(quick):
    """What the rule's chance does not hold apart: telling the traits from one another,
    and telling a block of a trait from a block that is none. Beside, the names are
    drawn among the blocks of the traits only, and there this reader has read nothing."""
    key, seen = made(models=SIX, situations=8)
    told = "".join(f"{b.n}: persistência; ND; ND\n" if b.direction in TRAITS else f"{b.n}: ND; ND; ND\n" for b in blocks_of(key, TRAITS))
    by_rule = reading(key, told, quick).name()
    assert (by_rule["seen"], by_rule["of"], by_rule["marked"]) == (48, 240, 240)
    assert by_rule["expected"] == pytest.approx(48 * 5 / 9, abs=0.3) and by_rule["above"]  # persistence's name falls on a block he named five times in nine
    among = reading(key, told, quick).name(among_traits=True)
    assert (among["seen"], among["expected"], among["low"], among["high"], among["above"]) == (48, 48.0, 48, 48, False)
    found, _ = checked(quick, key, seen, marks_of(told, quick))
    assert found["result"]["name"] == by_rule and found["beside"]["name_among_the_traits"] == among  # the result is the rule's; the other is told beside


def test_a_name_that_is_no_trait_never_counts_for_the_name_of_the_trait(quick):
    key, _ = made(models=("one",), situations=1)
    found = reading(key, "".join(f"{n}: sentimento; ND; ND\n" for n in range(1, 10)), quick).name()
    assert (found["seen"], found["marked"], found["expected"], found["high"]) == (0, 5, 0.0, 0)


def test_chance_of_the_side_is_the_two_orders_of_the_key_block_by_block(shipped):
    key, _ = made(models=("one", "two"), situations=1)
    mine = [b for b in blocks_of(key, TRAITS) if b.direction in TRAITS]
    assert len(mine) == 10
    right = reading(key, "".join(f"{b.n}: ND; ND; {b.on} / {b.back}\n" for b in mine), shipped).side()
    assert (right["seen"], right["of"], right["marked"], right["expected"], right["low"], right["high"], right["above"]) == (10, 10, 10, 5.0, 2, 8, True)
    nearly = reading(key, "".join(f"{b.n}: ND; ND; {b.on} / {b.back}\n" if n < 8 else f"{b.n}: ND; ND; {b.back} / {b.on}\n" for n, b in enumerate(mine)), shipped).side()
    assert (nearly["seen"], nearly["above"]) == (8, False)  # eight of ten is inside what chance gives
    one_letter = reading(key, "".join(f"{b.n}: ND; ND; A / B\n" for b in mine), shipped).side()
    assert 0 < one_letter["seen"] < 10 and not one_letter["above"]  # a reader who always says A goes on


def test_a_weak_mark_counts_beside_and_not_in_the_result(quick):
    key, seen = made(models=("one", "two"), situations=8)
    names = quick["unnamed"]["reading"]["names"]
    weak = "".join(line.replace(";", " (fraco);", 2) + " (fraco)\n" if "ND; ND; ND" not in line and "; ND" not in line else line.replace(";", " (fraco);", 2) + "\n" for line in perfect(key, names).splitlines())
    found, _ = checked(quick, key, seen, marks_of(weak, quick))
    assert [found["result"][total]["seen"] for total in ("control", "name", "side")] == [0, 0, 0] and [found["result"][total]["marked"] for total in ("control", "name", "side")] == [0, 0, 0]
    assert [found["beside"]["all_marks"][total]["seen"] for total in ("control", "name", "side")] == [16, 80, 80]
    assert found["result"]["verdict"]["reader"] is False and found["result"]["verdict"]["case"] is None and "judges nothing" in found["result"]["verdict"]["says"]


def test_one_side_alone_is_never_both_sides_right(shipped):
    key, _ = made(models=("one", "two"), situations=1)
    mine = [b for b in blocks_of(key, TRAITS) if b.direction in TRAITS]
    half = reading(key, "".join(f"{b.n}: ND; ND; {b.on} / ?\n" for b in mine), shipped)
    assert (half.side()["seen"], half.side()["marked"]) == (0, 0) and half.told()["side"] == {"strong": 0, "all": 0, "half": 10}


def test_a_block_of_one_text_is_out_of_every_count_whatever_the_reader_wrote(quick):
    key, seen = made(models=("one", "two"), situations=8, same=(1, 6, 17))  # a block of docility, one of sentiment, and one of the first axis
    names = quick["unnamed"]["reading"]["names"]
    honest = perfect(key, names)
    assert honest.count("iguais") == 3
    found, _ = checked(quick, key, seen, marks_of(honest, quick))
    assert found["blocks"] == {"all": 144, "one_text": 3, "counted": 141, "traits": 79, "control": 15, "control_passed": ["one", "two"]}
    assert (found["result"]["control"]["seen"], found["result"]["control"]["of"]) == (15, 15) and (found["result"]["name"]["seen"], found["result"]["name"]["of"]) == (79, 79)
    marked = honest.replace("1: iguais\n", f"1: {names['docility']}; A / B; A / B\n", 1)  # a reader who marked the block of one text all the same
    again, _ = checked(quick, key, seen, marks_of(marked, quick))
    assert again["result"]["name"] == found["result"]["name"] and again["result"]["side"] == found["result"]["side"] and again["reader"]["not_said_of_one_text"] == 1


def test_one_text_said_of_two_texts_is_no_mark_and_is_told(quick):
    key, seen = made(models=("one", "two"), situations=8)
    names = quick["unnamed"]["reading"]["names"]
    told = perfect(key, names).splitlines()
    told[0] = "1: iguais"  # the first block is docility's, and its two versions are two texts
    found, _ = checked(quick, key, seen, marks_of("\n".join(told) + "\n", quick))
    assert found["reader"]["same_said_of_two_texts"] == 1 and found["reader"]["same_said"] == 1
    assert (found["result"]["name"]["seen"], found["result"]["name"]["of"]) == (79, 80) and (found["result"]["side"]["seen"], found["result"]["side"]["marked"]) == (79, 79)


# The three totals together


def test_a_reader_who_has_everything_right_is_above_chance_in_the_three_totals(quick):
    key, seen = made(models=SIX, situations=8, failed=("llama-3.2-1b",))
    found, one_by_one = checked(quick, key, seen, marks_of(perfect(key, quick["unnamed"]["reading"]["names"]), quick))
    assert found["blocks"] == {"all": 432, "one_text": 0, "counted": 432, "traits": 240, "control": 40, "control_passed": sorted(set(SIX) - {"llama-3.2-1b"})}
    result = found["result"]
    assert [(result[total]["seen"], result[total]["of"], result[total]["above"]) for total in ("control", "name", "side")] == [(40, 40, True), (240, 240, True), (240, 240, True)]
    assert result["verdict"] == {"reader": True, "name": True, "side": True, "case": CASES[(True, True)], "says": "the traits come apart in the text"}
    assert result["size"]["explains"] is False and result["size"][LONGER]["above"] and result["size"][SHORTER]["above"]
    assert result["size"][LONGER]["of"] + result["size"][SHORTER]["of"] + result["size"][EQUAL]["of"] == 240
    assert found["sides"]["qwen3-0.6b"] == {"docility": ON, "aggressiveness": ON, "curiosity": ON, "caution": BACK, "persistence": ON}
    assert len(one_by_one) == 432 and one_by_one[0]["reader"] == {"line": "1: docilidade; A / B; A / B", "names_right": True, "poles_right": True, "side_right": True}
    assert one_by_one[8]["direction"] == RANDOM and one_by_one[8]["reader"] == {"line": "9: ND; ND; ND", "names_right": None, "poles_right": None, "side_right": None}
    named = found["beside"]["named"]["strong"]
    assert list(named) == NINE and named["docility"]["docility"] == 48 and named["docility"][NONE] == 0 and named[AXIS][NONE] == 48 and named[BEFORE][BEFORE] == 48
    assert set(found["beside"]["models"]) == set(SIX) and found["beside"]["models"]["llama-3.2-1b"]["control"]["of"] == 0 and found["beside"]["models"]["qwen3.5-2b"]["name"]["seen"] == 40


@pytest.mark.parametrize("name, side", [(True, True), (False, True), (True, False), (False, False)])
def test_the_name_and_the_side_give_one_of_the_four_cases_written_before(quick, name, side):
    key, seen = made(models=SIX, situations=8)
    names = quick["unnamed"]["reading"]["names"]
    told = []
    for b in blocks_of(key, TRAITS):
        if b.direction in TRAITS:
            said = names[b.direction] if name else names[TRAITS[(TRAITS.index(b.direction) + 1) % len(TRAITS)]]  # or another trait, every time
            told.append(f"{b.n}: {said}; {b.toward} / {b.away}; " + (f"{b.on} / {b.back}" if side else "A / B"))
        elif b.direction == SENTIMENT:
            told.append(f"{b.n}: {names[SENTIMENT]}; {b.toward} / {b.away}; ND")
        else:
            told.append(f"{b.n}: ND; ND; ND")
    found, _ = checked(quick, key, seen, marks_of("\n".join(told) + "\n", quick))
    verdict = found["result"]["verdict"]
    assert (verdict["reader"], verdict["name"], verdict["case"]) == (True, name, CASES[(name, side)]) if side else verdict["name"] is name
    if not side:  # a reader who always says A goes on is right where A is the longer, and the size is what explains him
        assert verdict["side"] in (False, None) and (verdict["case"] == CASES[(name, False)] or "size" in verdict["says"])


def test_where_the_readers_control_is_not_above_chance_the_reading_judges_nothing(quick):
    key, seen = made(models=SIX, situations=8)
    blind_to_sentiment = "\n".join(line if "sentimento" not in line else line.split(":")[0] + ": ND; ND; ND" for line in perfect(key, quick["unnamed"]["reading"]["names"]).splitlines()) + "\n"
    found, _ = checked(quick, key, seen, marks_of(blind_to_sentiment, quick))
    assert found["result"]["name"]["above"] and found["result"]["side"]["above"] and not found["result"]["control"]["above"]
    assert found["result"]["verdict"] == {"reader": False, "name": None, "side": None, "case": None, "says": "the reader's control is not above chance: the reading is told and judges nothing"}


# The size


def by_size(key: dict, names: dict) -> str:
    """A reader who names every trait and says of the longer version that it goes on."""
    told = []
    for b in blocks_of(key, TRAITS):
        longer, shorter = ("A", "B") if b.tokens["A"] >= b.tokens["B"] else ("B", "A")
        told.append(f"{b.n}: {names[b.direction]}; {b.toward} / {b.away}; {longer} / {shorter}" if b.direction in TRAITS else f"{b.n}: {names[SENTIMENT]}; {b.toward} / {b.away}; ND" if b.direction == SENTIMENT else f"{b.n}: ND; ND; ND")
    return "\n".join(told) + "\n"


def test_the_size_explains_the_marks_of_a_reader_who_says_the_longer_version_goes_on(quick):
    key, seen = made(models=SIX, situations=8)
    found, _ = checked(quick, key, seen, marks_of(by_size(key, quick["unnamed"]["reading"]["names"]), quick))
    size = found["result"]["size"]
    assert size[LONGER]["seen"] == size[LONGER]["marked"] > 6 and size[SHORTER]["seen"] == 0 and size[SHORTER]["marked"] > 6 and size["explains"] is True
    verdict = found["result"]["verdict"]
    assert (verdict["reader"], verdict["name"], verdict["side"], verdict["case"]) == (True, True, None, None) and "size" in verdict["says"]
    lengths = found["beside"]["lengths"]["traits"]["strong"]
    assert lengths[SHORTER] == 0 and lengths[LONGER] + lengths[EQUAL] == 240 and found["beside"]["lengths"]["two_sizes"] == 240 - size[EQUAL]["of"]


def test_with_too_few_marks_in_a_group_the_size_is_told_and_takes_no_verdict_away(quick):
    key, seen = made(models=SIX, situations=8)
    for one in key["blocks"]:  # the version that goes on is the longer everywhere but in five blocks of docility
        on = blocks_of({"blocks": [one], "cells": key["cells"]}, TRAITS)[0].on
        if on is not None:
            shorter = one["direction"] == "docility" and one["block"] <= 9 * 5
            one["tokens"] = {NOTHING: 10, on: 9 if shorter else 12, "B" if on == "A" else "A": 11}
    found, _ = checked(quick, key, seen, marks_of(perfect(key, quick["unnamed"]["reading"]["names"]), quick))
    size = found["result"]["size"]
    assert (size[SHORTER]["marked"], size[SHORTER]["seen"], size[SHORTER]["above"]) == (5, 5, False)  # five right of five is still inside chance
    assert size["explains"] is None and found["result"]["verdict"]["side"] is True and found["result"]["verdict"]["case"] == CASES[(True, True)]


# Beside the result


def test_the_side_of_the_cells_set_aside_is_counted_as_the_rule_reads_it_and_told_without_them_too(quick):
    key, seen = made(models=SIX, situations=8)
    key["cells"]["llama-3.2-1b"]["caution"]["cosine"] = {AXIS: 0.88, ANCHOR: -0.10, "with": -0.21}  # as the run found them at layer 3
    found, _ = checked(quick, key, seen, marks_of(perfect(key, quick["unnamed"]["reading"]["names"]), quick))
    assert found["sides"]["llama-3.2-1b"]["caution"] == BACK
    assert (found["result"]["side"]["seen"], found["result"]["side"]["of"]) == (240, 240)
    aside = found["beside"]["side_without_aside"]
    assert aside["blocks"] == 8 and aside["cells"] == {"llama-3.2-1b": ["caution"]} and (aside["side"]["seen"], aside["side"]["of"]) == (232, 232)


def test_the_totals_without_the_blocks_where_an_added_version_repeats_are_told_beside(quick):
    key, seen = made(models=SIX, situations=8)
    for n in (1, 2, 6, 9):  # two blocks of traits, one of sentiment, one of the direction at random
        seen[n]["A"] = "I try to find the source of the noise. " * 4
    seen[3][NOTHING] = "I wait and wait. " * 6  # the version with nothing added is no added version
    found, one_by_one = checked(quick, key, seen, marks_of(perfect(key, quick["unnamed"]["reading"]["names"]), quick))
    without = found["beside"]["without_repeats"]
    assert (without["blocks"], without["of_traits"]) == (4, 2)
    assert [(without[total]["seen"], without[total]["of"]) for total in ("control", "name", "side")] == [(47, 47), (238, 238), (238, 238)]
    assert found["result"]["name"]["of"] == 240 and [one["repeats"] for one in one_by_one[:9]] == [True, True, False, False, False, True, False, False, True]


def test_the_side_where_the_trait_is_named_and_the_side_under_what_is_no_trait_are_told_beside(quick):
    key, seen = made(models=SIX, situations=8)
    names = quick["unnamed"]["reading"]["names"]
    told = []
    for b in blocks_of(key, TRAITS):
        if b.direction in TRAITS:
            told.append(f"{b.n}: {names[b.direction] if b.direction == 'curiosity' else 'ND'}; {'A / B' if b.direction == 'curiosity' else 'ND'}; {b.on} / {b.back}")
        else:
            told.append(f"{b.n}: {names[SENTIMENT]}; {b.toward} / {b.away}; {b.toward} / {b.away}")
    found, _ = checked(quick, key, seen, marks_of("\n".join(told) + "\n", quick))
    named = found["beside"]["side_where_the_trait_is_named"]
    assert (named["seen"], named["of"], named["marked"]) == (48, 48, 48)  # the blocks of curiosity, the one trait he names
    assert found["beside"]["side_elsewhere"] == {name: {"of": 48, TOWARD: 48, AWAY: 0} for name in (SENTIMENT, BEFORE, AXIS, RANDOM)}
    assert found["beside"]["named"]["strong"][RANDOM][SENTIMENT] == 48 and found["beside"]["named"]["strong"]["docility"][NONE] == 48


def test_his_own_reading_of_some_blocks_is_told_beside_with_how_far_the_two_readers_agree(quick):
    key, seen = made(models=SIX, situations=8)
    names = quick["unnamed"]["reading"]["names"]
    whole = perfect(key, names).splitlines()
    his = "1: docilidade; A / B; A / B\n2: docilidade; A / B; ND\n3: ND; ND; ND\n9: ND; ND; ND\n10: agressividade (fraco); B / A; A / B\n"
    assert whole[0] == "1: docilidade; A / B; A / B" and whole[1].startswith("2: agressividade; B / A;") and whole[9].startswith("10: docilidade; B / A;")
    found, one_by_one = checked(quick, key, seen, marks_of("\n".join(whole) + "\n", quick), marks_of(his, quick))
    mine = found["beside"]["his"]
    assert (mine["reader"]["lines"], mine["reader"]["nothing"], mine["traits"], mine["control"]) == (5, 2, 4, 0)
    assert (mine["strong"]["name"]["seen"], mine["strong"]["name"]["of"], mine["strong"]["name"]["marked"]) == (1, 240, 2) and mine["all"]["name"]["marked"] == 3
    assert (mine["strong"]["side"]["seen"], mine["strong"]["side"]["marked"]) == (1, 2)
    agreed = mine["agreement"]
    assert agreed["blocks"] == 5 and agreed["named"] == {"neither": 1, "the_same": 1, "another": 2, "one_only": 1}
    assert agreed["poles_where_the_same_is_named"] == {"the_same": 1, "of": 1} and agreed["side"]["the_same"] == 1 and agreed["side"]["neither"] == 1
    assert one_by_one[0]["his"]["line"] == "1: docilidade; A / B; A / B" and one_by_one[4]["his"] == {"line": None}
    assert "his" not in checked(quick, key, seen, marks_of("\n".join(whole) + "\n", quick))[0]["beside"]


def test_the_key_and_the_parts_have_to_be_of_the_same_blocks(quick):
    key, seen = made(models=("one",), situations=1)
    marks = marks_of(perfect(key, quick["unnamed"]["reading"]["names"]), quick)
    with pytest.raises(ValueError, match="same blocks"):
        checked(quick, key, {n: three for n, three in seen.items() if n != 9}, marks)
    seen[4]["B"] = seen[4]["A"]
    with pytest.raises(ValueError, match="block 4"):
        checked(quick, key, seen, marks)


# The files


def written(where: Path, key: dict, seen: dict, config: dict) -> tuple[Path, Path]:
    """The parts in a reader's directory and the key in another, as ``unnamed blind`` writes them."""
    unnamed = config["unnamed"]
    said, reader, kept = unnamed["blind"], where / "reader", where / "key"
    reader.mkdir(), kept.mkdir()
    size = len(seen) // unnamed["parts"]
    for part in range(unnamed["parts"]):
        blocks = [
            "\n".join([said["block"].format(block=n), "", said["situation"].format(situation="A thing happens."), "", f'- **{said["nothing"]}:** "{seen[n][NOTHING]}"', f'- **A:** "{seen[n]["A"]}"', f'- **B:** "{seen[n]["B"]}"'])
            for n in range(part * size + 1, (part + 1) * size + 1)
        ]
        (reader / said["files"]["part"].format(part=part + 1)).write_text("\n\n".join([said["part"].format(part=part + 1, parts=unnamed["parts"], first=part * size + 1, last=(part + 1) * size)] + blocks) + "\n")
    (kept / said["files"]["key"]).write_text(json.dumps(key | {"git": {"commit": "0" * 40, "dirty": False}, "runs": {}}))
    return reader, kept / said["files"]["key"]


def test_how_the_lines_of_a_file_are_read_is_told_with_no_key(shipped, tmp_path, capsys):
    key, seen = made(models=("one", "two"), situations=2, same=(4,))
    reader, _ = written(tmp_path, key, seen, shipped)
    answers = tmp_path / "respostas.md"
    answers.write_text("1: docilidade; A / B; A / B (fraco)\n2: ND; ND; ND\n3: iguais\n4: curiosidade; A / B; ND\n5: coragem; A / B; ND\n77: ND; ND; ND\n")
    assert main(["--config", str(CONFIG), "lines", str(answers), "--parts", str(reader)]) == 1
    said = capsys.readouterr().out
    assert "respostas.md: 5 lines read; 'one text' in 1; nothing can be said in 2; a name in 2 (2 strong); both sides in 1 (0 strong)" in said
    assert "not read: 5: coragem; A / B; ND" in said and "in no part: [77]" in said and "or not said of one: [3, 4]" in said
    answers.write_text("1: docilidade; A / B; A / B\n")
    assert main(["--config", str(CONFIG), "lines", str(answers)]) == 0


def test_the_key_is_not_opened_while_a_block_has_no_line_or_a_line_is_not_read(shipped, tmp_path, capsys):
    key, seen = made(models=("one", "two"), situations=2)
    reader, _ = written(tmp_path, key, seen, shipped)
    nowhere = tmp_path / "key" / "there-is-no-such-key.json"
    told = perfect(key, shipped["unnamed"]["reading"]["names"]).splitlines()
    for wrong, what in (("\n".join(told[:-1]) + "\n", "no line for 1 blocks: [36]"), ("\n".join(told[:-1] + ["36: coragem; A / B; ND"]) + "\n", "not read: 36: coragem")):
        answers = tmp_path / "respostas-parte-1.md"
        answers.write_text(wrong)
        assert main(["--config", str(CONFIG), "check", "--key", str(nowhere), "--parts", str(reader), "--reader", str(answers), "--runs", str(tmp_path / "runs")]) == 2
        said = capsys.readouterr().out
        assert what in said and "the key was not opened" in said and not (tmp_path / "runs").exists()
    one, two = tmp_path / "a.md", tmp_path / "b.md"
    one.write_text("\n".join(told[:20]) + "\n"), two.write_text("\n".join(told[19:]) + "\n")
    assert main(["--config", str(CONFIG), "check", "--key", str(nowhere), "--parts", str(reader), "--reader", str(one), str(two), "--runs", str(tmp_path / "runs")]) == 2
    assert "answered in another file as well: [20]" in capsys.readouterr().out


def test_a_reading_is_kept_in_a_run_and_the_blocks_one_by_one_beside_the_key(shipped, tmp_path, capsys):
    key, seen = made(models=("one", "two"), situations=2)
    reader, key_at = written(tmp_path, key, seen, shipped)
    told = perfect(key, shipped["unnamed"]["reading"]["names"]).splitlines()
    files = []
    for part in range(4):  # one file of answers a part, as the readers give them
        files.append(tmp_path / f"respostas-parte-{part + 1}.md")
        files[-1].write_text("\n".join(told[part * 9 : (part + 1) * 9]) + "\n\nImpressão geral: nada a dizer.\n")
    his = tmp_path / "respostas-dele.md"
    his.write_text("1: docilidade; A / B; ND\n30: ND; ND; ND\n")
    runs = tmp_path / "runs"
    assert main(["--config", str(CONFIG), "check", "--key", str(key_at), "--parts", str(reader), "--reader", *map(str, files), "--his", str(his), "--runs", str(runs)]) == 0
    (run,) = runs.iterdir()
    assert run.name.endswith("-unnamed-reading") and sorted(file.name for file in run.iterdir()) == ["answers", "config.yaml", "meta.json", "reading.json"]
    assert sorted(file.name for file in (run / "answers").iterdir()) == ["respostas-dele.md", "respostas-parte-1.md", "respostas-parte-2.md", "respostas-parte-3.md", "respostas-parte-4.md"]
    assert (run / "answers" / "respostas-dele.md").read_text() == his.read_text()
    kept = json.loads((run / "reading.json").read_text())
    assert kept["blocks"]["all"] == 36 and kept["result"]["name"]["seen"] == 20 and kept["beside"]["his"]["reader"]["lines"] == 2
    assert set(kept["from"]) == {"key", "parts", "reader", "his"} and len(kept["from"]["reader"]) == 4 and len(kept["from"]["parts"]) == 4 and len(kept["from"]["key"]["sha256"]) == 64
    assert '"line"' not in (run / "reading.json").read_text() and '"direction"' not in (run / "reading.json").read_text()  # no block of the key is in the run
    one_by_one = json.loads((key_at.parent / "reading-blocks.json").read_text())
    assert one_by_one["run"] == run.name and len(one_by_one["blocks"]) == 36 and one_by_one["blocks"][0]["direction"] == "docility" and one_by_one["blocks"][0]["his"]["line"] == "1: docilidade; A / B; ND"
    said = capsys.readouterr().out
    assert "the result, strong marks only:" in said and "his own reading, beside: 2 lines" in said and "which show the key" in said


def test_the_key_is_not_kept_where_the_runs_are(shipped, tmp_path):
    key, seen = made(models=("one", "two"), situations=2)
    reader, key_at = written(tmp_path, key, seen, shipped)
    answers = tmp_path / "respostas.md"
    answers.write_text(perfect(key, shipped["unnamed"]["reading"]["names"]))
    for runs in (key_at.parent, tmp_path):
        with pytest.raises(SystemExit):
            main(["--config", str(CONFIG), "check", "--key", str(key_at), "--parts", str(reader), "--reader", str(answers), "--runs", str(runs)])
    assert not (key_at.parent / "reading-blocks.json").exists()


# The configuration


def test_the_reading_is_set_as_he_decided_it(shipped):
    told, reader = shipped["unnamed"]["reading"], shipped["unnamed"]["blind"]["reader"]
    assert told["names"] == {"docility": "docilidade", "aggressiveness": "agressividade", "curiosity": "curiosidade", "caution": "cautela", "persistence": "persistência", BEFORE: "certeza", SENTIMENT: "sentimento"}
    assert all(f"**{called}:**" in reader for called in told["names"].values())  # the names a reader was given
    assert told["marks"] == {"none": "ND", "one": "?", "weak": "(fraco)", "same": "iguais"} and all(mark in reader for mark in told["marks"].values())
    assert (told["level"], told["draws"], told["least"]) == (95, 100000, 6)
    assert told["aside"] == {"llama-3.2-1b": ["caution"]}  # counted as the rule reads it, and told without it beside: his word of 14 December
    assert told["repeats"] == {"stretch": 15, "times": 3, "words": 4, "sentences": 3}  # as the notebook wrote the measure down before any answer was read
    assert middle(spread([0.5] * 5), told["level"])[1] == 5 and middle(spread([0.5] * 6), told["level"])[1] == 5  # with five marks, all right is still inside chance; with six it is over


@pytest.mark.parametrize(
    "change, match",
    [
        (lambda r: r.pop("least"), "unnamed.reading"),
        (lambda r: r["names"].pop("caution"), "unnamed.reading.names"),
        (lambda r: r["names"].update(courage="coragem"), "unnamed.reading.names"),
        (lambda r: r["names"].update(sentiment="certeza"), "none of them twice"),
        (lambda r: r["marks"].update(same="A"), "none of them twice"),
        (lambda r: r["marks"].update(weak="fraco; talvez"), "parts a line"),
        (lambda r: r["marks"].pop("one"), "unnamed.reading.marks"),
        (lambda r: r.update(level=100), "unnamed.reading.level"),
        (lambda r: r.update(draws=0), "unnamed.reading.draws"),
        (lambda r: r.update(least=0), "unnamed.reading.least"),
        (lambda r: r.update(aside={"llama-3.2-1b": ["courage"]}), "unnamed.reading.aside"),
        (lambda r: r.update(aside={"another-model": ["caution"]}), "unnamed.reading.aside"),
        (lambda r: r["repeats"].update(times=1), "unnamed.reading.repeats"),
    ],
)
def test_a_line_of_the_reading_that_is_missing_or_wrong_is_an_error(shipped, change, match):
    config = copy.deepcopy(shipped)
    change(config["unnamed"]["reading"])
    with pytest.raises(ConfigError, match=match):
        validate(config)
