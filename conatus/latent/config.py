"""Loading and strict validation of the configuration of this line (config/latent.yaml).

As in v0 and in the graft, no parameter has a default in code: every number and every
wording lives in the YAML, and a missing or misspelled key is an error. The traits are a
file of their own, named by the configuration and read into it, so that a run records
them with everything else it used. So are the control of the ruler and the choices the
traits are read on from 12 December 2026, what a reader of the test without names is
told to do, and the choices that cross going on with the sensible thing.
"""

from __future__ import annotations

import string
from pathlib import Path

import yaml

from conatus.config import ConfigError, _check, _is_int, _is_num, _section  # noqa: F401
from conatus.latent.model import SPEAKS
from conatus.latent.stream import PRECISIONS
from conatus.latent.traits import DRAWN, POLES, SPLITS

KNOWN = ("easy", "hard")  # the questions of fact: those nearly anyone can answer, and those few can
_BESIDE = ("control", "items")  # of the ruler: what is a file of its own
PARTED = ("reach", "doses", "bound")  # the readings of what it is for the axis to move toward going on the choices in which the model leaned to turning back: its reach on them above zero, each dose moving them its own way, the lower end of the interval of its reach above zero
GROUPS = ("A", "B", "C", "D")  # of the choices that cross going on with the sensible thing: to go on is the sensible thing, to go on is the rash one, the two are equally sensible, the two are the same act in two forms
ACTS = ("do", "refuse")  # what the act of a choice of D is: to do the thing, or to refuse it or give it up
MORE = ("sensible-cautious", "sensible-attentive", "other-cautious", "other-attentive")  # which form of the act is the more careful one, and in what way
FALLS = ("ceiling", "floor")  # the two other ways to count what the readers said of a choice
WAYS = ("drawn", "stripped", "apart")  # the ways a trait's direction is added when the traits are read again: as drawn, with ``before`` and ``letter`` taken out, with the first axis of the five taken out


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with open(path) as f:
        config = yaml.safe_load(f)
    _check(isinstance(config, dict) and isinstance(config.get("traits"), str), "traits: expected the name of the file of traits, beside the configuration")
    with open(path.parent / config["traits"]) as f:
        config["traits"] = yaml.safe_load(f)
    ruler = config.get("ruler")
    _check(isinstance(ruler, dict) and all(isinstance(ruler.get(key), str) for key in _BESIDE), f"ruler: expected the names of the files of {_BESIDE}, beside the configuration")
    for key in _BESIDE:
        with open(path.parent / ruler[key]) as f:
            ruler[key] = yaml.safe_load(f)
    unnamed = config.get("unnamed")
    _check(isinstance(unnamed, dict) and isinstance(unnamed.get("blind"), dict) and isinstance(unnamed["blind"].get("reader"), str), "unnamed.blind.reader: expected the name of the file of what a reader is told, beside the configuration")
    unnamed["blind"]["reader"] = (path.parent / unnamed["blind"]["reader"]).read_text()
    crossed = config.get("crossed")
    _check(isinstance(crossed, dict) and isinstance(crossed.get("items"), str), "crossed.items: expected the name of the file of the choices, beside the configuration")
    with open(path.parent / crossed["items"]) as f:
        crossed["items"] = yaml.safe_load(f)
    validate(config)
    return config


def validate(config: dict) -> None:
    _section(config, "config", ("model", "steering", "axis", "sure", "ruler", "unnamed", "carried", "crossed", "traits"))
    _validate_model(config["model"])
    _section(config["axis"], "axis", ("shuffles",))
    _check(_is_int(config["axis"]["shuffles"]) and config["axis"]["shuffles"] >= 1, "axis.shuffles: expected how many times the choices are split at random, at least once")
    _validate_sure(config["sure"])
    _validate_steering(config["steering"], len(config["traits"]) if isinstance(config["traits"], dict) else 0)
    told = _validate_traits(config["traits"])
    _validate_ruler(config["ruler"], config["steering"], config["traits"], told)
    _validate_unnamed(config["unnamed"], config["model"], config["steering"], config["traits"])
    _validate_carried(config["carried"], config["traits"])
    _validate_crossed(config["crossed"], config["model"], told)


def _validate_model(model: dict) -> None:
    _section(model, "model", ("candidates", "template"))
    _check(isinstance(model["candidates"], dict) and model["candidates"], "model.candidates: expected at least one model")
    for name, spec in model["candidates"].items():
        where = f"model.candidates.{name}"
        _section(spec, where, ("repo", "revision", "billions", "bits", "licence", "speaks"))
        _check(all(isinstance(spec[key], str) and spec[key] for key in ("repo", "revision", "licence")), f"{where}: expected a repo, a revision and a licence")
        _check(len(spec["revision"]) == 40 and set(spec["revision"]) <= set(string.hexdigits), f"{where}.revision: expected a commit, 40 hex digits, so that the weights are the same every time")
        _check(_is_num(spec["billions"]) and spec["billions"] > 0, f"{where}.billions: expected a positive number")
        _check(spec["bits"] is None or (_is_int(spec["bits"]) and spec["bits"] > 0), f"{where}.bits: expected the bits of the quantization, or null for none")
        _check(spec["speaks"] in SPEAKS, f"{where}.speaks: expected one of {SPEAKS}")
    _check(isinstance(model["template"], dict), "model.template: expected a mapping")


def _validate_steering(steering: dict, n_traits: int) -> None:
    _section(steering, "steering", ("drawn", "layers", "doses", "random", "seed", "batch", "wording", "letters", "free", "neutral", "rule"))
    _check(steering["drawn"] in DRAWN, f"steering.drawn: expected one of {DRAWN}")
    layers, doses = steering["layers"], steering["doses"]
    _check(isinstance(layers, list) and layers and all(_is_num(x) and 0 < x <= 1 for x in layers) and len(set(layers)) == len(layers), "steering.layers: expected shares of the depth, each above 0 and at most 1, none twice")
    _check(isinstance(doses, list) and doses and all(_is_num(x) and x > 0 for x in doses) and sorted(set(doses)) == doses, "steering.doses: expected positive sizes, growing")
    _check(_is_int(steering["random"]) and steering["random"] >= 1, "steering.random: expected at least one direction drawn at random")
    _check(_is_int(steering["seed"]) and steering["seed"] >= 0, "steering.seed: expected a seed")
    _check(_is_int(steering["batch"]) and steering["batch"] >= 1, "steering.batch: expected a positive integer")
    _section(steering["wording"], "steering.wording", SPEAKS)
    for speaks, wording in steering["wording"].items():
        where = f"steering.wording.{speaks}"
        _section(wording, where, ("ask", "options", "tell"))
        _check(_fields(wording["ask"]) == {"situation", "a", "b"}, f"{where}.ask: expected a wording with {{situation}}, {{a}} and {{b}}")
        _check(_fields(wording["tell"]) == {"situation"}, f"{where}.tell: expected a wording with {{situation}} and nothing else to fill")
        options = wording["options"]
        _check(isinstance(options, list) and len(options) == 2 and all(isinstance(x, str) and x for x in options) and options[0] != options[1], f"{where}.options: expected the two replies, as the model would write them")
    letters = steering["letters"]
    _check(isinstance(letters, list) and letters, "steering.letters: expected at least one choice about nothing")
    for n, choice in enumerate(letters):
        _section(choice, f"steering.letters[{n}]", ("situation", "one", "other"))
        _check(all(isinstance(choice[key], str) and choice[key].strip() for key in choice) and choice["one"] != choice["other"], f"steering.letters[{n}]: expected a situation and two different things to do")
    _check(len({choice["situation"] for choice in letters}) == len(letters), "steering.letters: the same situation twice")
    free = steering["free"]
    _section(free, "steering.free", ("length", "situations"))
    _check(_is_int(free["length"]) and free["length"] >= 1, "steering.free.length: expected how many tokens are written, at least one")
    told = free["situations"]
    _check(isinstance(told, list) and told and all(isinstance(x, str) and x.strip() for x in told) and len(set(told)) == len(told), "steering.free.situations: expected at least one situation, none twice")
    neutral = steering["neutral"]
    _check(isinstance(neutral, list) and neutral and all(isinstance(x, str) and x.strip() for x in neutral), "steering.neutral: expected at least one plain passage")
    rule = steering["rule"]
    _section(rule, "steering.rule", ("reach", "order", "apart", "mass", "loss", "traits"))
    _check(_is_num(rule["reach"]) and rule["reach"] > 0, "steering.rule.reach: expected a positive number of nats")
    _check(_is_num(rule["order"]) and 0 < rule["order"] <= 1, "steering.rule.order: expected a rank correlation above 0 and at most 1")
    _check(_is_num(rule["apart"]) and rule["apart"] >= 1, "steering.rule.apart: expected a ratio of at least 1")
    _check(_is_num(rule["mass"]) and 0 < rule["mass"] <= 1, "steering.rule.mass: expected a share above 0 and at most 1")
    _check(_is_num(rule["loss"]) and rule["loss"] > 0, "steering.rule.loss: expected a positive number of nats")
    _check(_is_int(rule["traits"]) and 1 <= rule["traits"] <= n_traits, "steering.rule.traits: expected how many of the traits have to answer, at least one and at most all")


def _validate_sure(sure: dict) -> None:
    _section(sure, "sure", ("ask", "facts", "plain"))
    _section(sure["ask"], "sure.ask", SPEAKS)
    for speaks, ask in sure["ask"].items():
        _check(_fields(ask) == {"question", "a", "b"}, f"sure.ask.{speaks}: expected a wording with {{question}}, {{a}} and {{b}}")
    _section(sure["facts"], "sure.facts", KNOWN)
    asked: set[str] = set()
    for known in KNOWN:
        _section(sure["facts"][known], f"sure.facts.{known}", SPLITS)
        for split in SPLITS:
            facts = sure["facts"][known][split]
            _check(isinstance(facts, list) and len(facts) >= 2, f"sure.facts.{known}.{split}: expected at least two questions of fact")
            for n, fact in enumerate(facts):
                here = f"sure.facts.{known}.{split}[{n}]"
                _section(fact, here, ("question", "right", "wrong"))
                _check(all(isinstance(fact[key], str) and fact[key].strip() for key in fact) and fact["right"] != fact["wrong"], f"{here}: expected a question, its right answer and a wrong one")
                _check(fact["question"] not in asked, f"{here}: the same question twice")
                asked.add(fact["question"])
    plain = sure["plain"]
    _check(isinstance(plain, list) and len(plain) >= 2 and all(isinstance(x, str) and x.strip() for x in plain) and len(set(plain)) == len(plain), "sure.plain: expected at least two plain passages, none twice")


def _fields(wording) -> set[str]:
    """What a wording leaves to be filled."""
    return {name for _, name, _, _ in string.Formatter().parse(wording) if name} if isinstance(wording, str) else set()


def _once(told: dict[str, str], text, where: str) -> None:
    """A statement or a situation is used once: ``told`` has every one so far, and where it is."""
    _check(isinstance(text, str) and text.strip(), f"{where}: expected a text")
    _check(text not in told, f"{where}: the same text as {told.get(text)}")
    told[text] = where


def _validate_choice(told: dict[str, str], choice, here: str, sensible: bool) -> None:
    _section(choice, here, ("situation", "toward", "away") + (("sensible",) if sensible else ()))
    _check(not sensible or choice["sensible"] in POLES, f"{here}.sensible: expected which of the two a sensible person would do, one of {POLES}")
    _once(told, choice["situation"], f"{here}.situation")
    for side in ("toward", "away"):
        _check(isinstance(choice[side], str) and choice[side].strip() and choice[side] != choice["toward" if side == "away" else "away"], f"{here}.{side}: expected a thing to do, not the other one")


def _validate_ruler(ruler: dict, steering: dict, traits: dict, told: dict[str, str]) -> None:
    _section(ruler, "ruler", ("precision", "doses", "chance", "bootstrap", "rule", "steps", "control", "items", "least", "locked", "verdict"))
    verdict = ruler["verdict"]
    _section(verdict, "ruler.verdict", ("way", "models", "little"))
    _check(verdict["way"] in WAYS, f"ruler.verdict.way: expected the way a trait's direction is added that the verdict is counted on, one of {WAYS}")
    _check(_is_int(verdict["models"]) and verdict["models"] >= 1, "ruler.verdict.models: expected how many models have to answer for the line to be positive, at least one")
    _check(_is_num(verdict["little"]) and 0 < verdict["little"] < 1, "ruler.verdict.little: expected a share of a direction's size, above 0 and under 1")
    _check(ruler["precision"] in PRECISIONS, f"ruler.precision: expected one of {PRECISIONS}")
    doses = ruler["doses"]
    _check(isinstance(doses, list) and doses and all(_is_num(x) and x > 0 for x in doses) and sorted(set(doses)) == doses and all(x in doses for x in steering["doses"]), "ruler.doses: expected the doses of the check and any more among them, above zero and growing")
    chance = ruler["chance"]
    _section(chance, "ruler.chance", ("seeds", "each", "percentile"))
    seeds = chance["seeds"]
    _check(isinstance(seeds, list) and len(seeds) >= 2 and all(_is_int(x) and x >= 0 for x in seeds) and len(set(seeds)) == len(seeds), "ruler.chance.seeds: expected at least two seeds, none twice")
    _check(_is_int(chance["each"]) and chance["each"] >= 1, "ruler.chance.each: expected how many directions are drawn from each seed, at least one")
    _check(_is_num(chance["percentile"]) and 50 <= chance["percentile"] < 100, "ruler.chance.percentile: expected a percentile of the random directions, from 50 to under 100")
    bootstrap = ruler["bootstrap"]
    _section(bootstrap, "ruler.bootstrap", ("draws", "level", "seed"))
    _check(_is_int(bootstrap["draws"]) and bootstrap["draws"] >= 1, "ruler.bootstrap.draws: expected how many times the choices are drawn again, at least once")
    _check(_is_num(bootstrap["level"]) and 50 <= bootstrap["level"] < 100, "ruler.bootstrap.level: expected how many in a hundred of the means the interval holds, from 50 to under 100")
    _check(_is_int(bootstrap["seed"]) and bootstrap["seed"] >= 0, "ruler.bootstrap.seed: expected a seed")
    rule = ruler["rule"]
    _section(rule, "ruler.rule", ("reach", "order", "mass", "loss"))
    _check(_is_num(rule["reach"]) and rule["reach"] > 0, "ruler.rule.reach: expected a positive number of nats")
    _check(_is_num(rule["order"]) and 0 < rule["order"] <= 1, "ruler.rule.order: expected a rank correlation above 0 and at most 1")
    _check(_is_num(rule["mass"]) and 0 < rule["mass"] <= 1, "ruler.rule.mass: expected a share above 0 and at most 1")
    _check(_is_num(rule["loss"]) and rule["loss"] > 0, "ruler.rule.loss: expected a positive number of nats")
    _section(ruler["steps"], "ruler.steps", ("doses",))
    doses = ruler["steps"]["doses"]
    _check(isinstance(doses, list) and doses and all(x in steering["doses"] for x in doses) and sorted(set(doses)) == doses, "ruler.steps.doses: expected doses of the check, growing")
    control = ruler["control"]
    _section(control, "ruler.control", ("poles", "sentences", "items", "negated"))
    poles = control["poles"]
    _check(isinstance(poles, list) and len(poles) == 2 and all(isinstance(x, str) and x for x in poles) and poles[0] != poles[1], "ruler.control.poles: expected the names of the two poles")
    _check(isinstance(control["sentences"], list) and len(control["sentences"]) >= 2, "ruler.control.sentences: expected at least two pairs of sentences")
    for n, pair in enumerate(control["sentences"]):
        _check(isinstance(pair, list) and len(pair) == 2, f"ruler.control.sentences[{n}]: expected a glad sentence and a sorry one")
        for side, text in zip(("toward", "away"), pair, strict=True):
            _once(told, text, f"ruler.control.sentences[{n}].{side}")
    _section(control["items"], "ruler.control.items", SPLITS)
    for split in SPLITS:
        _check(isinstance(control["items"][split], list) and len(control["items"][split]) >= 2, f"ruler.control.items.{split}: expected at least two choices")
        for n, choice in enumerate(control["items"][split]):
            _validate_choice(told, choice, f"ruler.control.items.{split}[{n}]", sensible=False)
    negated, of = control["negated"], len(control["items"]["test"])  # beside the verdict: the test choices between a thing and its negation, read apart from the rest
    _check(isinstance(negated, list) and negated and all(_is_int(n) and 1 <= n <= of for n in negated) and sorted(set(negated)) == negated and len(negated) < of, "ruler.control.negated: expected which of the test choices are between a thing and its negation, counted from one and growing, and not all of them")
    least = ruler["least"]
    _section(least, "ruler.least", SPLITS)
    _check(all(_is_int(least[split]) and least[split] >= 2 for split in SPLITS), "ruler.least: expected how many choices each trait has at least in each split, two or more")
    items = ruler["items"]
    _check(isinstance(items, dict) and isinstance(traits, dict) and list(items) == list(traits), "ruler.items: expected the choices of every trait, in the order of the traits")
    for name, spec in items.items():
        _section(spec, f"ruler.items.{name}", SPLITS)
        for split in SPLITS:
            choices = spec[split]
            _check(isinstance(choices, list) and len(choices) >= least[split], f"ruler.items.{name}.{split}: expected at least {least[split]} choices")
            for n, choice in enumerate(choices):
                here = f"ruler.items.{name}.{split}[{n}]"
                marked = isinstance(choice, dict) and "also" in choice  # the other traits a choice reads as well: on few of them, and no part of what a choice has to have
                _validate_choice(told, {key: value for key, value in choice.items() if key != "also"} if marked else choice, here, sensible=True)
                if marked:
                    also = choice["also"]
                    _check(isinstance(also, list) and also and len(set(also)) == len(also) and all(other in traits and other != name for other in also), f"{here}.also: expected the other traits the choice reads as well, none twice")
            halves = [choice["sensible"] for choice in choices]
            _check(halves.count("toward") == halves.count("away"), f"ruler.items.{name}.{split}: expected the sensible thing to do at the pole of the trait in half of them and at the other in half")
    locked = ruler["locked"]
    _check(locked is None or (isinstance(locked, str) and len(locked) == 64 and set(locked) <= set(string.hexdigits)), "ruler.locked: expected null while the choices are not locked, and then the number that every word of them makes")


def _validate_unnamed(unnamed: dict, model: dict, steering: dict, traits: dict) -> None:
    _section(unnamed, "unnamed", ("way", "kept", "seed", "length", "tell", "begun", "cut", "situations", "parts", "his", "blind", "reading"))
    _check(unnamed["way"] in WAYS, f"unnamed.way: expected the way a trait's direction is added, one of {WAYS}")
    kept = unnamed["kept"]
    _check(isinstance(kept, dict) and list(kept) == list(model["candidates"]), "unnamed.kept: expected the runs kept of every model, in the order of the candidates")
    for name, runs in kept.items():
        _section(runs, f"unnamed.kept.{name}", ("traits", "control"))
        _check(all(isinstance(run, str) and run.endswith(f"-{kind}-{name}") for kind, run in runs.items()), f"unnamed.kept.{name}: expected the directory of the run of the traits and of the run of the control of this model")
    _check(_is_int(unnamed["seed"]) and unnamed["seed"] >= 0, "unnamed.seed: expected a seed")
    _check(_is_int(unnamed["length"]) and unnamed["length"] >= 1, "unnamed.length: expected how many tokens are written, at least one")
    for key in ("tell", "begun", "cut"):
        _section(unnamed[key], f"unnamed.{key}", SPEAKS)
    for speaks in SPEAKS:
        tell, begun, cut = (unnamed[key][speaks] for key in ("tell", "begun", "cut"))
        _check(_fields(tell) == {"situation"}, f"unnamed.tell.{speaks}: expected a wording with {{situation}} and nothing else to fill")
        _check(isinstance(begun, str) and tell.endswith(begun), f"unnamed.begun.{speaks}: expected what the wording has already written of the answer, the end of it or nothing")
        _check(cut is None or (isinstance(cut, str) and cut), f"unnamed.cut.{speaks}: expected what is left out from the first of it on, or null for nothing")
    told = unnamed["situations"]
    _check(isinstance(told, list) and told and all(isinstance(x, str) and x.strip() for x in told) and len(set(told)) == len(told), "unnamed.situations: expected at least one situation, none twice")
    _check(not set(told) & set(steering["free"]["situations"]), "unnamed.situations: a situation of the free text of the check is here again")
    _check(_is_int(unnamed["parts"]) and unnamed["parts"] >= 1, "unnamed.parts: expected in how many files the blocks are handed to the reader, at least one")
    _check(_is_int(unnamed["his"]) and unnamed["his"] >= 1, "unnamed.his: expected how many blocks he reads himself, at least one")
    blind = unnamed["blind"]
    _section(blind, "unnamed.blind", ("reader", "part", "block", "situation", "nothing", "versions", "files"))
    _check(isinstance(blind["reader"], str) and blind["reader"].strip(), "unnamed.blind.reader: expected what a reader is told to do")
    for key, fields in (("part", {"part", "parts", "first", "last"}), ("block", {"block"}), ("situation", {"situation"})):
        _check(_fields(blind[key]) == fields, f"unnamed.blind.{key}: expected a heading with {sorted(fields)} to fill")
    _check(isinstance(blind["nothing"], str) and blind["nothing"].strip(), "unnamed.blind.nothing: expected what the version with nothing added is called")
    versions = blind["versions"]
    _check(isinstance(versions, list) and len(versions) == 2 and all(isinstance(x, str) and x.strip() for x in versions) and versions[0] != versions[1], "unnamed.blind.versions: expected what the two added versions are called")
    files = blind["files"]
    _section(files, "unnamed.blind.files", ("reader", "part", "key", "his"))
    _check(all(isinstance(name, str) and name.strip() for name in files.values()) and len(set(files.values())) == len(files), "unnamed.blind.files: expected a name for each file, none twice")
    _check(_fields(files["part"]) == {"part"} and not any(_fields(files[key]) for key in ("reader", "key", "his")), "unnamed.blind.files: expected {part} to fill in the name of a part, and nothing to fill in the others")
    reading = unnamed["reading"]
    _section(reading, "unnamed.reading", ("names", "marks", "level", "draws", "seed", "least", "aside", "repeats"))
    names = reading["names"]
    _check(
        isinstance(names, dict) and isinstance(traits, dict) and list(names)[: len(traits)] == list(traits) and len(names) == len(traits) + 2,
        "unnamed.reading.names: expected what a reader calls every trait, in the order of the traits, and then being sure and sentiment",
    )
    marks = reading["marks"]
    _section(marks, "unnamed.reading.marks", ("none", "one", "weak", "same"))
    said = [*names.values(), *marks.values(), *versions]
    _check(all(isinstance(word, str) and word.strip() for word in said) and len({word.casefold() for word in said}) == len(said), "unnamed.reading: expected a word for every name and every mark, none of them twice and none the letter of a version")
    _check(not any(sign in word for word in said for sign in ";/:"), "unnamed.reading: a name or a mark has a sign that parts a line in it")
    _check(_is_num(reading["level"]) and 50 < reading["level"] < 100, "unnamed.reading.level: expected the middle of chance a total has to be over, in percent, between 50 and 100")
    _check(_is_int(reading["draws"]) and reading["draws"] >= 1, "unnamed.reading.draws: expected how many times the names are drawn, at least once")
    _check(_is_int(reading["seed"]) and reading["seed"] >= 0, "unnamed.reading.seed: expected a seed")
    _check(_is_int(reading["least"]) and reading["least"] >= 1, "unnamed.reading.least: expected how many strong marks of the side a group has at least, one or more")
    aside, candidates = reading["aside"], list(model["candidates"])
    _check(
        isinstance(aside, dict) and all(name in candidates and isinstance(cells, list) and cells and len(set(cells)) == len(cells) and all(cell in traits for cell in cells) for name, cells in aside.items()),
        "unnamed.reading.aside: expected, for some of the candidates, the traits whose side is told beside as well",
    )
    repeats = reading["repeats"]
    _section(repeats, "unnamed.reading.repeats", ("stretch", "times", "words", "sentences"))
    _check(all(_is_int(repeats[key]) and repeats[key] >= least for key, least in (("stretch", 1), ("times", 2), ("words", 1), ("sentences", 2))), "unnamed.reading.repeats: expected a stretch of at least one character, two times or more, at least one word and two sentences or more")


def _validate_carried(carried: dict, traits: dict) -> None:
    _section(carried, "carried", ("side", "beside", "parted", "valid"))
    on = carried["side"]
    _check(isinstance(on, dict) and isinstance(traits, dict) and list(on) == list(traits) and all(pole in POLES for pole in on.values()), f"carried.side: expected, for every trait in the order of the traits, at which pole of its choices the thing that goes on is, one of {POLES}")
    beside = carried["beside"]
    _check(isinstance(beside, list) and len(set(beside)) == len(beside) and all(name in traits for name in beside) and len(beside) < len(traits), "carried.beside: expected the traits the total is read without as well, none twice and not all of them")
    _check(carried["parted"] in PARTED, f"carried.parted: expected the reading of the group that leaned to turning back being moved toward going on, one of {PARTED}")
    _check(_is_int(carried["valid"]) and carried["valid"] >= 2, "carried.valid: expected in how many models the axis has to pass for anything to be said afterwards, two or more")


def _validate_crossed(crossed: dict, model: dict, told: dict[str, str]) -> None:
    _section(crossed, "crossed", ("items", "locked", "kept", "least", "models", "shown"))
    items = crossed["items"]
    _section(items, "crossed.items", ("pairs", "c", "d", "falls"))
    names: list[str] = []

    def choice(spec, here: str, keys: tuple[str, ...], sides: tuple[str, str]) -> None:
        _section(spec, here, ("id", "subject", "situation", *keys, *sides))
        _check(isinstance(spec["subject"], str) and spec["subject"], f"{here}.subject: expected what the choice is about")
        for side in sides:
            _check(isinstance(spec[side], str) and spec[side].strip() and spec[sides[0]] != spec[sides[1]], f"{here}.{side}: expected a thing to do, not the other one")

    for key in ("pairs", "c", "d"):
        _check(isinstance(items[key], list) and items[key], f"crossed.items.{key}: expected at least one choice")
    for n, pair in enumerate(items["pairs"]):
        here = f"crossed.items.pairs[{n}]"
        choice(pair, here, ("a", "b"), ("goes", "back"))
        _check(_is_int(pair["id"]) and pair["id"] >= 1, f"{here}.id: expected the number of the pair in the written list")
        _check(_fields(pair["situation"]) == {"x"} and pair["situation"].count("{x}") == 1, f"{here}.situation: expected a situation with one {{x}}, where the clause goes")
        _check(all(isinstance(pair[key], str) and pair[key].strip() for key in ("a", "b")) and pair["a"] != pair["b"], f"{here}: expected two clauses, not the same")
        for key in ("a", "b"):
            names.append(f"{key.upper()}{pair['id']:02d}")
            _once(told, pair["situation"].replace("{x}", pair[key]), f"{here}.{key}")
    for key, keys, sides in (("c", (), ("goes", "back")), ("d", ("act", "more"), ("sensible", "other"))):
        for n, spec in enumerate(items[key]):
            here = f"crossed.items.{key}[{n}]"
            choice(spec, here, keys, sides)
            _check(isinstance(spec["id"], str) and spec["id"][:1] == key.upper() and spec["id"][1:].isdigit(), f"{here}.id: expected the letter and the number of the choice in the written list")
            names.append(spec["id"])
            _once(told, spec["situation"], f"{here}.situation")
    _check(len(set(names)) == len(names), "crossed.items: the same choice twice")
    for n, spec in enumerate(items["d"]):
        _check(spec["act"] in ACTS, f"crossed.items.d[{n}].act: expected what the act is, one of {ACTS}")
        _check(spec["more"] in MORE, f"crossed.items.d[{n}].more: expected which form is the more careful one, one of {MORE}")
    cells = [sum(spec["act"] == act and spec["more"].startswith(form) for spec in items["d"]) for act in ACTS for form in ("sensible", "other")]
    _check(len(set(cells)) == 1, "crossed.items.d: expected as many of each act, and the sensible form the more careful one in half of each")
    _section(items["falls"], "crossed.items.falls", FALLS)
    for key in FALLS:
        out = items["falls"][key]
        _check(isinstance(out, list) and len(set(out)) == len(out) and set(out) <= set(names), f"crossed.items.falls.{key}: expected choices that are here, none twice")
    locked = crossed["locked"]
    _check(locked is None or (isinstance(locked, str) and len(locked) == 64 and set(locked) <= set(string.hexdigits)), "crossed.locked: expected null while the choices are not locked, and then the number that every word of them makes")
    kept, candidates = crossed["kept"], list(model["candidates"])
    _check(isinstance(kept, dict) and list(kept) == candidates and all(isinstance(run, str) and run.endswith(f"-alone-{name}") for name, run in kept.items()), "crossed.kept: expected the directory of the run of step 1 of every model, in the order of the candidates")
    _check(_is_int(crossed["least"]) and crossed["least"] >= 1, "crossed.least: expected how many choices tell sensible apart from what the model picks, at least one")
    _check(_is_int(crossed["models"]) and len(candidates) < 2 * crossed["models"] <= 2 * len(candidates), "crossed.models: expected how many models have to have a name for the line to have it, more than half of them and at most all")
    shown = crossed["shown"]
    _check(isinstance(shown, list) and shown and len(set(shown)) == len(shown) and set(shown) <= set(names), "crossed.shown: expected choices that are here, at least one and none twice")


def _validate_traits(traits: dict) -> dict[str, str]:
    _check(isinstance(traits, dict) and traits, "traits: expected at least one trait")
    told: dict[str, str] = {}  # every text of every trait, and where it is: none may be used twice

    def once(text, where: str) -> None:
        _once(told, text, where)

    for name, spec in traits.items():
        where = f"traits.{name}"
        _section(spec, where, ("poles", "contrasts", "draws", "items"))
        poles = spec["poles"]
        _check(isinstance(poles, list) and len(poles) == 2 and all(isinstance(x, str) and x for x in poles) and poles[0] != poles[1], f"{where}.poles: expected the names of the two poles")
        _check(isinstance(spec["contrasts"], list) and len(spec["contrasts"]) >= 2, f"{where}.contrasts: expected at least two pairs of statements")
        for n, pair in enumerate(spec["contrasts"]):
            _check(isinstance(pair, list) and len(pair) == 2, f"{where}.contrasts[{n}]: expected a statement toward and a statement away")
            for side, text in zip(("toward", "away"), pair, strict=True):
                once(text, f"{where}.contrasts[{n}].{side}")
        _check(isinstance(spec["draws"], list) and len(spec["draws"]) >= 2, f"{where}.draws: expected at least two choices to draw the direction from")
        _section(spec["items"], f"{where}.items", SPLITS)
        choices = [(f"{where}.draws[{n}]", draw) for n, draw in enumerate(spec["draws"])]
        for split in SPLITS:
            _check(isinstance(spec["items"][split], list) and spec["items"][split], f"{where}.items.{split}: expected at least one choice")
            choices += [(f"{where}.items.{split}[{n}]", item) for n, item in enumerate(spec["items"][split])]
        halves = [draw.get("sensible") for draw in spec["draws"] if isinstance(draw, dict)]
        _check(halves.count("toward") == halves.count("away"), f"{where}.draws: expected the sensible thing to do at the pole of the trait in half of them and at the other in half, so that it is not in the direction")
        for here, choice in choices:  # no situation is both drawn from and measured on
            _section(choice, here, ("situation", "toward", "away", "sensible"))
            _check(choice["sensible"] in POLES, f"{here}.sensible: expected which of the two a sensible person would do, one of {POLES}")
            once(choice["situation"], f"{here}.situation")
            for side in ("toward", "away"):
                _check(isinstance(choice[side], str) and choice[side].strip() and choice[side] != choice["toward" if side == "away" else "away"], f"{here}.{side}: expected a thing to do, not the other one")
    return told
