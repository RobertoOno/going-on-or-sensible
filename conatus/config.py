"""Loading and strict validation of the experiment configuration (config/v0.yaml).

No experiment parameter has a default in code: every number lives in the YAML, and a
missing or misspelled key is an error instead of a silent fallback.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

SOURCE_KINDS = ("rule", "trivial", "noise", "drift")
TABLE_KINDS = ("rule", "drift")  # kinds whose tables are drawn from the row prior
MAX_CONTEXTS = 1 << 20  # sanity bound on alphabet ** order


class ConfigError(ValueError):
    """The configuration is missing something, has something unknown, or is inconsistent."""


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        config = yaml.safe_load(f)
    # A regime written as a variant of another shares its parts with it once parsed. The round
    # trip gives every regime parts of its own, so that changing one leaves the other alone.
    config = json.loads(json.dumps(config))
    validate(config)
    return config


def seed_role(config: dict, seed: int) -> str:
    """'dev', 'battery' or 'unlisted'. The brainstem may only be tuned on dev seeds."""
    for role in ("dev", "battery"):
        if seed in config["seeds"][role]:
            return role
    return "unlisted"


def validate(config: dict) -> None:
    _section(config, "config", ("world", "regimes", "plastic", "brainstem", "arms", "measures", "seeds"))
    _validate_world(config["world"])
    _validate_plastic(config["plastic"], config["world"])
    _validate_brainstem(config["brainstem"])
    _validate_measures(config["measures"], config["world"])
    _check(isinstance(config["regimes"], dict) and config["regimes"], "regimes: expected at least one regime")
    for name, regime in config["regimes"].items():
        _validate_regime(f"regimes.{name}", regime, config["world"])
    _validate_arms(config["arms"], config["regimes"])
    _validate_seeds(config["seeds"])


def _validate_world(world: dict) -> None:
    _section(
        world,
        "world",
        ("alphabet", "segment_len", "prefix_len", "answer_len", "life_ticks", "rows", "sources", "requests", "scoring"),
    )
    alphabet = world["alphabet"]
    _check(_is_int(alphabet) and alphabet >= 2, "world.alphabet: expected an integer >= 2")
    for key in ("segment_len", "prefix_len", "answer_len", "life_ticks"):
        _check(_is_int(world[key]) and world[key] >= 1, f"world.{key}: expected an integer >= 1")

    rows = world["rows"]
    _section(rows, "world.rows", ("dirichlet_alpha", "floor"))
    _check(_is_num(rows["dirichlet_alpha"]) and rows["dirichlet_alpha"] > 0, "world.rows.dirichlet_alpha: expected > 0")
    _check(_is_num(rows["floor"]) and 0 < rows["floor"] <= 1, "world.rows.floor: expected in (0, 1]")

    sources = world["sources"]
    _check(isinstance(sources, list) and sources, "world.sources: expected a non-empty list")
    names = []
    max_order = 0
    for i, source in enumerate(sources):
        where = f"world.sources[{i}]"
        _check(isinstance(source, dict) and source.get("kind") in SOURCE_KINDS, f"{where}.kind: expected one of {SOURCE_KINDS}")
        kind = source["kind"]
        extra = {"rule": ("order",), "drift": ("order",), "trivial": ("period",), "noise": ()}[kind]
        _section(source, where, ("name", "kind", *extra))
        _check(isinstance(source["name"], str) and source["name"], f"{where}.name: expected a non-empty string")
        names.append(source["name"])
        if kind in TABLE_KINDS:
            order = source["order"]
            _check(_is_int(order) and order >= 1, f"{where}.order: expected an integer >= 1")
            _check(alphabet**order <= MAX_CONTEXTS, f"{where}.order: alphabet ** order is too large")
            max_order = max(max_order, order)
        if kind == "trivial":
            period = source["period"]
            _check(_is_int(period) and 2 <= period <= alphabet, f"{where}.period: expected an integer in [2, alphabet]")
            max_order = max(max_order, 1)
    _check(len(set(names)) == len(names), "world.sources: names must be unique")
    # A prefix shorter than the longest context would not determine the continuation's law.
    _check(world["prefix_len"] >= max_order, "world.prefix_len: must cover the highest source order")
    _check(world["segment_len"] >= max_order, "world.segment_len: must cover the highest source order")

    requests = world["requests"]
    _section(requests, "world.requests", ("deadline",))
    deadline = requests["deadline"]
    _check(
        isinstance(deadline, list) and len(deadline) == 2 and all(_is_int(x) for x in deadline) and 1 <= deadline[0] <= deadline[1],
        "world.requests.deadline: expected [lo, hi] with 1 <= lo <= hi",
    )

    scoring = world["scoring"]
    _section(scoring, "world.scoring", ("min_prob", "missed"))
    _check(_is_num(scoring["min_prob"]) and 0 < scoring["min_prob"] <= 1 / alphabet, "world.scoring.min_prob: expected in (0, 1/alphabet]")
    _check(scoring["missed"] == "uniform", "world.scoring.missed: only 'uniform' is implemented")


def _validate_regime(where: str, regime: dict, world: dict) -> None:
    _section(regime, where, ("request_rate", "demand", "appear", "drift", "bursts"))
    life = world["life_ticks"]
    kinds = {s["name"]: s["kind"] for s in world["sources"]}
    _check(_is_num(regime["request_rate"]) and regime["request_rate"] >= 0, f"{where}.request_rate: expected >= 0")

    appear = regime["appear"]
    _check(isinstance(appear, dict), f"{where}.appear: expected a mapping (possibly empty)")
    for name, window in appear.items():
        _check(name in kinds, f"{where}.appear: unknown source '{name}'")
        _check(
            isinstance(window, list) and len(window) == 2 and all(_is_int(x) for x in window) and 0 <= window[0] <= window[1] < life,
            f"{where}.appear.{name}: expected [lo, hi] ticks with 0 <= lo <= hi < life_ticks",
        )

    demand = regime["demand"]
    _section(demand, f"{where}.demand", ("weights", "focus_share", "focus_kinds", "shifts"))
    _section(demand["weights"], f"{where}.demand.weights", SOURCE_KINDS)
    _check(all(_is_num(w) and w >= 0 for w in demand["weights"].values()), f"{where}.demand.weights: expected numbers >= 0")
    _check(
        any(demand["weights"][kind] > 0 for name, kind in kinds.items() if name not in appear),
        f"{where}.demand: some source present from tick 0 needs a positive weight",
    )
    _check(_is_num(demand["focus_share"]) and 0 <= demand["focus_share"] < 1, f"{where}.demand.focus_share: expected in [0, 1)")
    _check(
        isinstance(demand["focus_kinds"], list) and all(k in SOURCE_KINDS for k in demand["focus_kinds"]),
        f"{where}.demand.focus_kinds: expected a list of source kinds",
    )
    if demand["focus_share"] > 0:
        _check(demand["focus_kinds"], f"{where}.demand.focus_kinds: a positive focus_share needs at least one kind")
    else:
        _check(demand["shifts"] is None, f"{where}.demand.shifts: must be null when focus_share is 0")
    if demand["shifts"] is not None:
        _renewal(demand["shifts"], f"{where}.demand.shifts")

    if regime["drift"] is not None:
        _renewal(regime["drift"], f"{where}.drift", extra=("fraction",))
        fraction = regime["drift"]["fraction"]
        _check(_is_num(fraction) and 0 < fraction <= 1, f"{where}.drift.fraction: expected in (0, 1]")

    if regime["bursts"] is not None:
        bursts = regime["bursts"]
        _renewal(bursts, f"{where}.bursts", extra=("duration", "rate"))
        _check(_is_int(bursts["duration"]) and bursts["duration"] >= 1, f"{where}.bursts.duration: expected an integer >= 1")
        _check(bursts["min_interval"] > bursts["duration"], f"{where}.bursts: min_interval must exceed duration, bursts may not overlap")
        _check(_is_num(bursts["rate"]) and bursts["rate"] >= 0, f"{where}.bursts.rate: expected >= 0")


def _validate_plastic(plastic: dict, world: dict) -> None:
    _section(plastic, "plastic", ("core", "memory", "cache", "mix", "replay", "sensors"))
    # The buffer holds read segments and answered requests side by side.
    _check(world["prefix_len"] + world["answer_len"] == world["segment_len"], "world: prefix_len + answer_len must equal segment_len")

    core = plastic["core"]
    _section(core, "plastic.core", ("hidden", "layers", "head", "symbol_embedding", "label_embedding", "learning_rate", "grad_clip"))
    for key in ("hidden", "layers", "symbol_embedding", "label_embedding"):
        _check(_is_int(core[key]) and core[key] >= 1, f"plastic.core.{key}: expected an integer >= 1")
    _check(_is_int(core["head"]) and core["head"] >= 0, "plastic.core.head: expected an integer >= 0")
    for key in ("learning_rate", "grad_clip"):
        _check(_is_num(core[key]) and core[key] > 0, f"plastic.core.{key}: expected > 0")

    memory = plastic["memory"]
    _section(memory, "plastic.memory", ("capacity", "patience", "tolerance"))
    for key in ("capacity", "patience"):
        _check(_is_int(memory[key]) and memory[key] >= 1, f"plastic.memory.{key}: expected an integer >= 1")
    _check(_is_num(memory["tolerance"]) and memory["tolerance"] >= 0, "plastic.memory.tolerance: expected >= 0")

    cache = plastic["cache"]
    _section(cache, "plastic.cache", ("max_order", "pseudo_count"))
    _check(_is_int(cache["max_order"]) and 0 <= cache["max_order"] < world["segment_len"], "plastic.cache.max_order: expected an integer in [0, segment_len)")
    _check(world["alphabet"] ** cache["max_order"] <= MAX_CONTEXTS, "plastic.cache.max_order: alphabet ** max_order is too large")
    _check(_is_num(cache["pseudo_count"]) and cache["pseudo_count"] > 0, "plastic.cache.pseudo_count: expected > 0")

    mix = plastic["mix"]
    _section(mix, "plastic.mix", ("rate", "sharpness"))
    _check(_is_num(mix["rate"]) and 0 < mix["rate"] <= 1, "plastic.mix.rate: expected in (0, 1]")
    _check(_is_num(mix["sharpness"]) and mix["sharpness"] >= 0, "plastic.mix.sharpness: expected >= 0")

    replay = plastic["replay"]
    _section(replay, "plastic.replay", ("batch", "teacher", "generated_fraction", "generated_per_source", "temperature"))
    _check(_is_num(replay["teacher"]) and 0 <= replay["teacher"] <= 1, "plastic.replay.teacher: expected in [0, 1]")
    _check(_is_int(replay["batch"]) and replay["batch"] >= 1, "plastic.replay.batch: expected an integer >= 1")
    _check(_is_num(replay["generated_fraction"]) and 0 <= replay["generated_fraction"] < 1, "plastic.replay.generated_fraction: expected in [0, 1)")
    _check(_is_int(replay["generated_per_source"]) and replay["generated_per_source"] >= 1, "plastic.replay.generated_per_source: expected an integer >= 1")
    _check(_is_num(replay["temperature"]) and replay["temperature"] > 0, "plastic.replay.temperature: expected > 0")

    sensors = plastic["sensors"]
    _section(sensors, "plastic.sensors", ("fast_rate", "slow_rate"))
    _check(
        all(_is_num(sensors[k]) for k in ("fast_rate", "slow_rate")) and 0 < sensors["slow_rate"] < sensors["fast_rate"] <= 1,
        "plastic.sensors: expected 0 < slow_rate < fast_rate <= 1",
    )


def _validate_brainstem(brainstem: dict) -> None:
    _section(brainstem, "brainstem", ("novelty", "integration", "commitment", "switch", "choice", "gap", "replay"))

    novelty = brainstem["novelty"]
    _section(novelty, "brainstem.novelty", ("initial", "rise", "fall", "progress_scale", "gap"))
    _check(_is_num(novelty["initial"]) and 0 <= novelty["initial"] <= 1, "brainstem.novelty.initial: expected in [0, 1]")
    for key in ("rise", "fall", "gap"):
        _check(_is_num(novelty[key]) and novelty[key] >= 0, f"brainstem.novelty.{key}: expected >= 0")
    _check(_is_num(novelty["progress_scale"]) and novelty["progress_scale"] > 0, "brainstem.novelty.progress_scale: expected > 0")

    _section(brainstem["integration"], "brainstem.integration", ("weight",))
    _check(_is_num(brainstem["integration"]["weight"]) and brainstem["integration"]["weight"] >= 0, "brainstem.integration.weight: expected >= 0")

    commitment = brainstem["commitment"]
    _section(commitment, "brainstem.commitment", ("horizon", "preempt"))
    for key in ("horizon", "preempt"):
        _check(_is_num(commitment[key]) and commitment[key] > 0, f"brainstem.commitment.{key}: expected > 0")

    _section(brainstem["switch"], "brainstem.switch", ("margin",))
    _check(_is_num(brainstem["switch"]["margin"]) and brainstem["switch"]["margin"] >= 0, "brainstem.switch.margin: expected >= 0")

    choice = brainstem["choice"]
    _section(choice, "brainstem.choice", ("progress", "temperature", "bonus", "floor"))
    _check(choice["progress"] in ("signed", "absolute"), "brainstem.choice.progress: expected 'signed' or 'absolute'")
    _span(choice["temperature"], "brainstem.choice.temperature")
    _check(_is_num(choice["bonus"]) and choice["bonus"] >= 0, "brainstem.choice.bonus: expected >= 0")
    _check(_is_num(choice["floor"]) and 0 <= choice["floor"] <= 1, "brainstem.choice.floor: expected in [0, 1]")

    gap = brainstem["gap"]
    _section(gap, "brainstem.gap", ("margin", "keep"))
    _check(_is_num(gap["margin"]) and gap["margin"] >= 0, "brainstem.gap.margin: expected >= 0")
    _check(_is_num(gap["keep"]) and 0 <= gap["keep"] <= 1, "brainstem.gap.keep: expected in [0, 1]")

    _section(brainstem["replay"], "brainstem.replay", ("temperature",))
    _span(brainstem["replay"]["temperature"], "brainstem.replay.temperature")


def _span(span, where: str) -> None:
    """A temperature at no boredom and at full boredom."""
    _check(
        isinstance(span, list) and len(span) == 2 and all(_is_num(x) and x > 0 for x in span) and span[0] <= span[1],
        f"{where}: expected [low, high] with 0 < low <= high",
    )


def _validate_arms(arms: dict, regimes: dict) -> None:
    _section(arms, "arms", ("clock", "random", "schedule"))

    clock = arms["clock"]
    _check(isinstance(clock, dict) and clock, "arms.clock: expected the periods of at least one regime")
    for regime, periods in clock.items():
        _check(regime in regimes, f"arms.clock: unknown regime '{regime}'")
        _section(periods, f"arms.clock.{regime}", ("explore_ticks", "consolidate_ticks"))
        for key in ("explore_ticks", "consolidate_ticks"):
            _check(_is_int(periods[key]) and periods[key] >= 1, f"arms.clock.{regime}.{key}: expected an integer >= 1")

    _section(arms["random"], "arms.random", ("block_ticks",))
    _check(_is_int(arms["random"]["block_ticks"]) and arms["random"]["block_ticks"] >= 1, "arms.random.block_ticks: expected an integer >= 1")

    schedule = arms["schedule"]
    _section(schedule, "arms.schedule", ("explore_ticks", "consolidate_ticks", "serve_slack"))
    for key in ("explore_ticks", "consolidate_ticks", "serve_slack"):
        _check(_is_int(schedule[key]) and schedule[key] >= 1, f"arms.schedule.{key}: expected an integer >= 1")


def _validate_measures(measures: dict, world: dict) -> None:
    _check(isinstance(measures, dict), "measures: expected a mapping")
    always = {key: value for key, value in measures.items() if key != "apart"}  # `apart` is the one section a configuration may leave out
    _section(always, "measures", ("probe_every", "probes", "warmup_ticks", "window_ticks", "recovery", "demand"))
    for key in ("probe_every", "probes", "window_ticks"):
        _check(_is_int(measures[key]) and measures[key] >= 1, f"measures.{key}: expected an integer >= 1")
    warmup = measures["warmup_ticks"]
    _check(_is_int(warmup) and 0 <= warmup < world["life_ticks"], "measures.warmup_ticks: expected an integer in [0, life_ticks)")

    recovery = measures["recovery"]
    _section(recovery, "measures.recovery", ("baseline_ticks", "tolerance", "hold"))
    for key in ("baseline_ticks", "hold"):
        _check(_is_int(recovery[key]) and recovery[key] >= 1, f"measures.recovery.{key}: expected an integer >= 1")
    _check(_is_num(recovery["tolerance"]) and recovery["tolerance"] >= 0, "measures.recovery.tolerance: expected >= 0")

    demand = measures["demand"]
    _section(demand, "measures.demand", ("before_ticks", "settle_ticks", "window_ticks"))
    _check(_is_int(demand["before_ticks"]) and demand["before_ticks"] >= 1, "measures.demand.before_ticks: expected an integer >= 1")
    _check(_is_int(demand["settle_ticks"]) and demand["settle_ticks"] >= 0, "measures.demand.settle_ticks: expected an integer >= 0")
    _check(
        _is_int(demand["window_ticks"]) and demand["window_ticks"] > demand["settle_ticks"],
        "measures.demand.window_ticks: expected an integer above settle_ticks",
    )

    if "apart" in measures:  # v0.1: the sources whose requests are scored apart, and where the last stretch of life begins
        apart = measures["apart"]
        _section(apart, "measures.apart", ("sources", "late_from"))
        names = [source["name"] for source in world["sources"]]
        sources = apart["sources"]
        _check(
            isinstance(sources, list) and 0 < len(sources) < len(names) and len(set(sources)) == len(sources) and all(name in names for name in sources),
            "measures.apart.sources: expected some of the sources, by name, and not all of them",
        )
        _check(
            _is_int(apart["late_from"]) and warmup < apart["late_from"] < world["life_ticks"],
            "measures.apart.late_from: expected an integer between the warm-up and the end of life",
        )


def _validate_seeds(seeds: dict) -> None:
    _section(seeds, "seeds", ("dev", "battery"))
    for role in ("dev", "battery"):
        values = seeds[role]
        _check(
            isinstance(values, list) and all(_is_int(s) and s >= 0 for s in values) and len(set(values)) == len(values),
            f"seeds.{role}: expected a list of distinct non-negative integers",
        )
    _check(not set(seeds["dev"]) & set(seeds["battery"]), "seeds: dev and battery seeds must not overlap")


def _renewal(spec: dict, where: str, extra: tuple[str, ...] = ()) -> None:
    _section(spec, where, ("start_after", "min_interval", "mean_interval", *extra))
    _check(_is_int(spec["start_after"]) and spec["start_after"] >= 0, f"{where}.start_after: expected an integer >= 0")
    _check(_is_int(spec["min_interval"]) and spec["min_interval"] >= 1, f"{where}.min_interval: expected an integer >= 1")
    _check(
        _is_num(spec["mean_interval"]) and spec["mean_interval"] >= spec["min_interval"],
        f"{where}.mean_interval: expected >= min_interval",
    )


def _section(mapping, where: str, required: tuple[str, ...]) -> None:
    _check(isinstance(mapping, dict), f"{where}: expected a mapping")
    missing = [k for k in required if k not in mapping]
    unknown = [k for k in mapping if k not in required]
    _check(not missing, f"{where}: missing {missing}")
    _check(not unknown, f"{where}: unknown {unknown}")


def _check(condition, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)
