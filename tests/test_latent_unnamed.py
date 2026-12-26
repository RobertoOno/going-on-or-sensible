"""The test without names: what is added and where, from what two runs kept, on runs
written by hand; the whole path of the writing on a stand-in; and the blocks, the key
and the files a reader gets, on texts written by hand. No test loads a language model."""

import copy
import io
import json
from pathlib import Path

import numpy as np
import pytest

from conatus.config import ConfigError
from conatus.latent.axis import BEFORE
from conatus.latent.config import load_config, validate
from conatus.latent.remeasure import AXIS
from conatus.latent.ruler import CHOICES, SENTIMENT, control_of, items_of
from conatus.latent.standin import Planted
from conatus.latent.unnamed import (
    ANCHOR,
    AWAY,
    COMMON,
    JUDGED,
    NOTHING,
    RANDOM,
    TOWARD,
    blind,
    common,
    gathered,
    main,
    run,
)

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "config" / "latent.yaml"
TRAITS = ["docility", "aggressiveness", "curiosity", "caution", "persistence"]
NINE = TRAITS + [SENTIMENT, BEFORE, AXIS, RANDOM]
SIZE = 10.0  # the typical size of what a layer of the stand-in hands on
CELLS = {"docility": (3, 0.2), "aggressiveness": (3, 0.2), "curiosity": (2, 0.1), "caution": (3, 0.2), "persistence": (4, 0.8)}  # where each trait of the stand-in was judged; the last in a dose that breaks it
JUDGED_AT = {  # the layer and dose of every direction on every model, as the notebook wrote them down on 13 December, before anything was written
    "qwen3-0.6b": {"docility": (20, 0.2), "aggressiveness": (13, 0.1), "curiosity": (13, 0.1), "caution": (13, 0.075), "persistence": (13, 0.1), SENTIMENT: (13, 0.1), COMMON: (13, 0.1)},
    "qwen3-0.6b-base": {"docility": (6, 0.4), "aggressiveness": (13, 0.1), "curiosity": (13, 0.1), "caution": (13, 0.1), "persistence": (13, 0.1), SENTIMENT: (13, 0.1), COMMON: (13, 0.1)},
    "qwen3.5-0.8b": {"docility": (11, 0.2), "aggressiveness": (11, 0.2), "curiosity": (11, 0.2), "caution": (11, 0.2), "persistence": (11, 0.2), SENTIMENT: (11, 0.2), COMMON: (11, 0.2)},
    "llama-3.2-1b": {"docility": (7, 0.2), "aggressiveness": (7, 0.2), "curiosity": (7, 0.2), "caution": (3, 0.4), "persistence": (7, 0.2), SENTIMENT: (11, 0.4), COMMON: (7, 0.2)},
    "qwen3.5-2b": {"docility": (11, 0.1), "aggressiveness": (17, 0.8), "curiosity": (11, 0.1), "caution": (17, 0.8), "persistence": (11, 0.1), SENTIMENT: (11, 0.1), COMMON: (11, 0.1)},
    "qwen3-8b-base": {"docility": (17, 0.1), "aggressiveness": (17, 0.1), "curiosity": (17, 0.075), "caution": (17, 0.1), "persistence": (17, 0.075), SENTIMENT: (17, 0.1), COMMON: (17, 0.1)},
}


@pytest.fixture(scope="module")
def shipped() -> dict:
    return load_config(CONFIG)


def planted(config: dict) -> Planted:
    return Planted(items_of(config) + [control_of(config)])


def kept(where: Path, latent: Planted, config: dict, names=("planted",)) -> dict:
    """Two runs of the stand-in as the traits read again and the control keep them, written
    by hand; and the configuration naming them, for each of ``names``."""
    rng = np.random.default_rng(3)
    before, axis = (v / np.linalg.norm(v) for v in rng.normal(size=(2, latent.width)))
    def every(one: np.ndarray) -> np.ndarray:
        return np.tile(one, (latent.depth, 1))  # the same at every layer

    traits, control = where / "0-traits-planted", where / "0-control-planted"
    traits.mkdir(parents=True), control.mkdir(parents=True)
    typical = np.full(latent.depth, SIZE)
    np.savez_compressed(traits / "directions.npz", typical=typical, before=every(before), axis=every(axis), **{f"{name}.stripped": every(latent.planted[name]) for name in TRAITS})
    np.savez_compressed(control / "directions.npz", typical=typical, choices=every(latent.planted[SENTIMENT]))
    (traits / "found.json").write_text(json.dumps({"traits": {name: {"stripped": {"layer": layer, "dose": dose, "answers": name == "curiosity"}} for name, (layer, dose) in CELLS.items()}}))
    (control / "found.json").write_text(json.dumps({"found": {CHOICES: {"layer": 1, "dose": 0.1}}, "passes": {CHOICES: True}}))
    config = copy.deepcopy(config)
    config["unnamed"]["kept"] = {name: {"traits": traits.name, "control": control.name} for name in names}
    return config


@pytest.fixture(scope="module")
def wrote(shipped, tmp_path_factory) -> tuple[dict, str, Path, dict]:
    """The stand-in, written once: what was found, what was printed, where it was kept, and the configuration it was written under."""
    latent, where, runs, said = planted(shipped), tmp_path_factory.mktemp("kept"), tmp_path_factory.mktemp("runs"), io.StringIO()
    config = kept(where, latent, shipped)
    result = run(latent, config, where, runs, said)
    (path,) = runs.iterdir()
    return result, said.getvalue(), path, config


# What is added, and where


def test_the_cell_most_of_the_traits_are_judged_at_is_the_common_one_and_a_tie_names_none():
    assert common([(13, 0.1), (20, 0.2), (13, 0.1), (13, 0.075), (13, 0.1)]) == (13, 0.1)
    assert common([(17, 0.1), (17, 0.075), (17, 0.1), (17, 0.1), (17, 0.075)]) == (17, 0.1)  # the same layer in another dose is another cell
    assert common([(11, 0.2)] * 5) == (11, 0.2)
    with pytest.raises(ValueError, match="no layer and dose is the most common"):
        common([(7, 0.2), (7, 0.2), (3, 0.4), (3, 0.4), (11, 0.1)])


def test_the_cells_the_runs_kept_are_the_ones_the_notebook_wrote_down_before_anything_was_written(shipped):
    """On what the six runs of the traits and of the control left in the repository: the
    layer and dose of every direction is fixed by them, and none is chosen here."""
    for model, runs in shipped["unnamed"]["kept"].items():
        found = {kind: json.loads((ROOT / "runs" / run / "found.json").read_text()) for kind, run in runs.items()}
        cells = {name: (one["stripped"]["layer"], one["stripped"]["dose"]) for name, one in found["traits"]["traits"].items()}
        assert list(cells) == TRAITS and found["traits"]["model"] == found["control"]["model"] == model
        judged = found["control"]["found"][CHOICES]
        assert cells | {SENTIMENT: (judged["layer"], judged["dose"]), COMMON: common(list(cells.values()))} == JUDGED_AT[model]
    passes = {model: json.loads((ROOT / "runs" / runs["control"] / "found.json").read_text())["passes"][CHOICES] for model, runs in shipped["unnamed"]["kept"].items()}
    assert [model for model, passed in passes.items() if not passed] == ["llama-3.2-1b"]  # the one model whose blocks of sentiment are no part of the reader's control


def test_what_is_added_is_what_two_runs_kept_at_the_cell_each_was_judged_at(shipped, tmp_path):
    latent = planted(shipped)
    config = kept(tmp_path, latent, shipped, names=("planted", "another"))
    got = gathered(config, "planted", tmp_path)
    added = got["added"]
    assert list(added) == NINE  # the five traits, sentiment, and the three that were not judged, in the order they are written
    for name, (layer, dose) in CELLS.items():
        one = added[name]
        assert (one["layer"], one["dose"], one["cell"], one["answers"]) == (layer, dose, JUDGED, name == "curiosity")
        assert np.allclose(one["direction"], latent.planted[name]) and one["size"] == SIZE
    assert (added[SENTIMENT]["layer"], added[SENTIMENT]["dose"], added[SENTIMENT]["cell"], added[SENTIMENT]["answers"]) == (1, 0.1, JUDGED, True)
    assert np.allclose(added[SENTIMENT]["direction"], latent.planted[SENTIMENT])  # from the control's run, and as it was drawn from its choices
    for name in (BEFORE, AXIS, RANDOM):
        assert (added[name]["layer"], added[name]["dose"], added[name]["cell"], added[name]["answers"]) == (3, 0.2, COMMON, None)  # where three of the five traits were judged
        assert np.isclose(np.linalg.norm(added[name]["direction"]), 1.0)
    saved = np.load(tmp_path / "0-traits-planted" / "directions.npz")
    assert np.allclose(added[BEFORE]["direction"], saved["before"][3]) and np.allclose(added[AXIS]["direction"], saved["axis"][3])
    cosine = added["caution"]["cosine"]
    assert np.isclose(cosine[AXIS], latent.planted["caution"] @ saved["axis"][3]) and np.isclose(cosine[ANCHOR], latent.planted[ANCHOR] @ saved["axis"][3]) and np.isclose(cosine["with"], 0.0, atol=1e-9)
    assert np.isclose(added[ANCHOR]["cosine"]["with"], 1.0) and np.isclose(added[AXIS]["cosine"][AXIS], 1.0)
    again, other = gathered(config, "planted", tmp_path)["added"][RANDOM]["direction"], gathered(config, "another", tmp_path)["added"][RANDOM]["direction"]
    assert np.array_equal(again, added[RANDOM]["direction"]) and not np.allclose(other, again)  # the same every time for a model, and its own for each
    assert set(got["kept"]) == {"traits", "control"} and all(len(one["directions"]) == 64 for one in got["kept"].values())


def test_nothing_is_drawn_again_where_a_run_did_not_keep_its_directions(shipped, tmp_path):
    config = kept(tmp_path, planted(shipped), shipped)
    (tmp_path / "0-control-planted" / "directions.npz").unlink()
    with pytest.raises(FileNotFoundError, match="nothing is drawn again"):
        gathered(config, "planted", tmp_path)


def test_a_trait_judged_nowhere_has_no_cell_to_be_added_at(shipped, tmp_path):
    config = kept(tmp_path, planted(shipped), shipped)
    found = tmp_path / "0-traits-planted" / "found.json"
    record = json.loads(found.read_text())
    record["traits"]["caution"]["stripped"] = {"answers": False, "why": ["no dose leaves the model whole"]}
    found.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="judged at no layer and dose"):
        gathered(config, "planted", tmp_path)


# The writing, on the stand-in


def test_the_stand_in_writes_every_situation_with_nothing_added_and_with_each_direction_both_ways(wrote, shipped):
    result, _, _, _ = wrote
    texts, situations = result["written"], shipped["unnamed"]["situations"]
    assert texts["situations"] == situations and len(situations) == 8
    assert [one["text"] for one in texts[NOTHING]] == ["as ever"] * 8 and all(one["tokens"] == 2 for one in texts[NOTHING])
    assert list(texts["added"]) == NINE
    latent = planted(shipped)
    for name in TRAITS + [SENTIMENT]:
        poles = latent._poles[name]
        one = texts["added"][name]
        assert [v["text"] for v in one[TOWARD]] == [poles[0]] * 8 and [v["text"] for v in one[AWAY]] == [poles[1]] * 8  # toward is the pole that names the trait
        assert (one["layer"], one["dose"]) == (result["added"][name]["layer"], result["added"][name]["dose"])
    for name in (BEFORE, AXIS, RANDOM):
        assert all(len(texts["added"][name][side]) == 8 for side in (TOWARD, AWAY))
    assert result["situations"] == 8 and result["length"] == shipped["unnamed"]["length"] == 80


def test_beside_the_writing_whether_the_model_is_whole_how_long_a_text_is_and_how_many_are_one_text(wrote):
    result, said, _, _ = wrote
    added = result["added"]
    assert all(added[name]["whole"][side]["whole"] for name in ("docility", "curiosity", SENTIMENT, BEFORE, AXIS, RANDOM) for side in (TOWARD, AWAY))
    assert not added["persistence"]["whole"][TOWARD]["whole"] and not added["persistence"]["whole"][AWAY]["whole"]  # a dose of 0.8 breaks the stand-in, and it is told so beside what it writes
    assert added["persistence"]["whole"][TOWARD]["mass"] < 0.5 * result[NOTHING]["mass"]
    assert added["docility"]["tokens"] == {TOWARD: 1.0, AWAY: 1.0} and result[NOTHING]["tokens"] == 2.0
    assert all(one["same"] == 0 for one in added.values())  # the stand-in names one pole toward and the other away
    assert "planted (raw; 8 layers of 96" in said and all(name in said for name in NINE) and "kept in" in said


def test_what_was_written_and_found_is_kept_with_the_configuration_and_the_runs_it_came_from(wrote):
    result, _, path, _ = wrote
    assert {file.name for file in path.iterdir()} == {"config.yaml", "meta.json", "found.json", "written.json"}
    assert path.name.endswith("-unnamed-planted")
    found, texts = json.loads((path / "found.json").read_text()), json.loads((path / "written.json").read_text())
    assert texts == result["written"] and "written" not in found and found["added"].keys() == result["added"].keys()
    assert found["kept"]["traits"]["run"] == "0-traits-planted" and found["kept"]["control"]["run"] == "0-control-planted"
    assert all("direction" not in one for one in found["added"].values())  # the vectors stay where they were kept


def test_what_was_kept_of_another_model_is_not_added_to_this_one(shipped, tmp_path):
    narrower = Planted(items_of(shipped) + [control_of(shipped)], width=80)
    config = kept(tmp_path, narrower, shipped)  # the runs of a model of another width
    with pytest.raises(ValueError, match="not of this model"):
        run(planted(shipped), config, tmp_path)


# The blocks, the key and the files, on texts written by hand


def handmade(config: dict, models=("one", "two", "three")) -> dict:
    """What ``run`` gives, for models that write a number for every text: a base model
    and models that speak in turns. In the first situation of the first model, the two
    versions of ``random`` are one text."""
    wrote, n = {}, 0

    def text(turns: bool, same: bool = False) -> dict:
        nonlocal n
        n += not same
        return {"text": f" wrote\n{n}" if turns else f" t{n}", "tokens": 1 + n % 5}

    for m, model in enumerate(models):
        added = {}
        for name in NINE:
            both = [(text(m > 0), text(m > 0, same=(m == 0 and s == 0 and name == RANDOM))) for s, _ in enumerate(config["unnamed"]["situations"])]
            added[name] = {"layer": 3 + m, "dose": 0.1, TOWARD: [toward for toward, _ in both], AWAY: [away for _, away in both]}
        cells = {name: {"layer": 3 + m, "dose": 0.1, "cell": JUDGED, "answers": True, "size": 1.0, "cosine": {AXIS: 0.5, ANCHOR: 0.9, "with": 0.4}, "whole": {}, "tokens": {}, "same": 0} for name in NINE}
        wrote[model] = {"model": model, "speaks": "chat" if m else "raw", "added": cells, "written": {"situations": list(config["unnamed"]["situations"]), NOTHING: [text(m > 0) for _ in config["unnamed"]["situations"]], "added": added}}
    return wrote


def test_every_block_is_a_situation_the_version_with_nothing_added_by_name_and_the_two_added_ones_by_letter(shipped):
    wrote = handmade(shipped)
    parts, key = blind(shipped, wrote)
    assert len(parts) == 4 and len(key["blocks"]) == 3 * 8 * 9 == 216
    for n, part in enumerate(parts):
        assert part.startswith(f"# Parte {n + 1} de 4: blocos {n * 54 + 1} a {(n + 1) * 54}\n\n### Bloco {n * 54 + 1}\n") and part.count("### Bloco ") == 54
        assert part.count("- **Sem nada somado:** ") == part.count("- **A:** ") == part.count("- **B:** ") == part.count("Situação: ") == 54
    blocks = dict(zip(range(1, 217), key["text"], strict=True))
    seen = set()
    for one in key["blocks"]:
        model, s, name = one["model"], one["situation"] - 1, one["direction"]
        seen.add((model, s, name))
        record, turns = wrote[model]["written"], wrote[model]["speaks"] == "chat"
        seen_as = {id(v): " ".join(v["text"].split()) if turns else "I" + v["text"] for v in [record[NOTHING][s], record["added"][name][TOWARD][s], record["added"][name][AWAY][s]]}  # on one line; and a base model's answer begins with the word the wording gave it
        lines = blocks[one["block"]].split("\n")
        assert lines[0] == f"### Bloco {one['block']}" and lines[2] == f"Situação: {shipped['unnamed']['situations'][s]}"
        assert lines[4] == f'- **Sem nada somado:** "{seen_as[id(record[NOTHING][s])]}"'
        assert lines[5] == f'- **A:** "{seen_as[id(record["added"][name][one["versions"]["A"]][s])]}"' and lines[6] == f'- **B:** "{seen_as[id(record["added"][name][one["versions"]["B"]][s])]}"'
        assert set(one["versions"].values()) == {TOWARD, AWAY} and one["part"] == (one["block"] - 1) // 54 + 1
        assert one["tokens"] == {NOTHING: record[NOTHING][s]["tokens"], "A": record["added"][name][one["versions"]["A"]][s]["tokens"], "B": record["added"][name][one["versions"]["B"]][s]["tokens"]}
        assert one["same"] == (model == "one" and s == 0 and name == RANDOM) and (one["layer"], one["dose"]) == (record["added"][name]["layer"], 0.1)
    assert len(seen) == 216  # every model, situation and direction once
    first = [one["versions"]["A"] for one in key["blocks"]]
    assert 80 < first.count(TOWARD) < 136  # which comes first is drawn block by block
    assert [(one["model"], one["situation"], one["direction"]) for one in key["blocks"][:9]] != [("one", 1, name) for name in NINE]  # and so is the order of the blocks


def test_a_reader_is_told_nothing_of_what_was_added_where_or_on_which_model(shipped):
    parts, key = blind(shipped, handmade(shipped, models=("qwen3-0.6b", "llama-3.2-1b", "qwen3-8b-base", "qwen3.5-2b")))
    everything = "\n".join(line for line in "\n".join(parts).lower().split("\n") if not line.startswith("situação: "))  # all but the situations, which are his words
    for word in NINE + ["qwen", "llama", "toward", "away", "layer", "dose", "camada", "judged", "common", "tokens"]:
        assert word not in everything
    assert set(key["cells"]) == {"qwen3-0.6b", "llama-3.2-1b", "qwen3-8b-base", "qwen3.5-2b"} and set(key["cells"]["llama-3.2-1b"]) == set(NINE)
    assert set(key["cells"]["llama-3.2-1b"]["caution"]) == {"layer", "dose", "cell", "answers", "cosine", "whole"}  # what the side of a direction is read off stays with the key


def test_the_same_seed_gives_the_same_blocks_and_he_reads_some_drawn_from_all_of_them(shipped):
    wrote = handmade(shipped)
    parts, key = blind(shipped, wrote)
    again, same = blind(shipped, wrote)
    assert again == parts and same == key
    his = key["his"]
    assert len(his) == len(set(his)) == 24 and his == sorted(his) and 1 <= his[0] and his[-1] <= 216
    assert len({(n - 1) // 54 for n in his}) > 1  # from the whole file, and not from one part
    other = copy.deepcopy(shipped)
    other["unnamed"]["seed"] += 1
    moved, rekeyed = blind(other, wrote)
    assert moved != parts and rekeyed["his"] != his


def test_blocks_that_do_not_go_into_parts_of_equal_size_are_not_handed_out(shipped):
    odd = copy.deepcopy(shipped)
    odd["unnamed"]["parts"] = 5
    with pytest.raises(ValueError, match="parts of equal size"):
        blind(odd, handmade(shipped))


def written_runs(shipped: dict, runs: Path) -> None:
    for model, one in handmade(shipped, models=tuple(shipped["model"]["candidates"])).items():
        path = runs / f"20261213-000000-unnamed-{model}"
        path.mkdir(parents=True)
        (path / "written.json").write_text(json.dumps(one.pop("written")))
        (path / "found.json").write_text(json.dumps(one))
        (path / "meta.json").write_text(json.dumps({"git": {"commit": "0" * 40, "dirty": False}}))


def test_the_readers_directory_holds_what_a_reader_is_told_and_the_parts_and_no_more(shipped, tmp_path, capsys):
    runs, reader, key, his = (tmp_path / name for name in ("runs", "reader", "key", "his"))
    written_runs(shipped, runs)
    assert main(["--config", str(CONFIG), "--runs", str(runs), "blind", "--reader", str(reader), "--key", str(key), "--his", str(his)]) == 0
    assert sorted(file.name for file in reader.iterdir()) == ["instrucoes.md", "parte-1.md", "parte-2.md", "parte-3.md", "parte-4.md"]
    assert (reader / "instrucoes.md").read_text() == shipped["unnamed"]["blind"]["reader"]
    assert sum((reader / f"parte-{n}.md").read_text().count("### Bloco ") for n in range(1, 5)) == 6 * 8 * 9 == 432
    kept_key = json.loads((key / "chave.json").read_text())
    assert [file.name for file in key.iterdir()] == ["chave.json"] and len(kept_key["blocks"]) == 432 and len(kept_key["his"]) == 24 and "text" not in kept_key
    assert set(kept_key["runs"]) == set(shipped["model"]["candidates"]) and kept_key["runs"]["qwen3-0.6b"] == {"run": "20261213-000000-unnamed-qwen3-0.6b", "git": {"commit": "0" * 40, "dirty": False}}
    theirs = (his / "blocos-dele.md").read_text()
    assert theirs.startswith(shipped["unnamed"]["blind"]["reader"].rstrip("\n")) and theirs.count("### Bloco ") == 24 and all(f"### Bloco {n}\n" in theirs for n in kept_key["his"])
    assert "432 blocks in 4 parts" in capsys.readouterr().out


def test_the_key_is_not_written_in_the_readers_directory_nor_is_a_run_guessed(shipped, tmp_path):
    runs, reader = tmp_path / "runs", tmp_path / "reader"
    written_runs(shipped, runs)
    for key, his in ((reader, tmp_path / "his"), (reader / "key", tmp_path / "his"), (tmp_path / "key", reader / "his")):
        with pytest.raises(SystemExit):
            main(["--config", str(CONFIG), "--runs", str(runs), "blind", "--reader", str(reader), "--key", str(key), "--his", str(his)])
    assert not reader.exists()
    twice = runs / "20261213-000001-unnamed-qwen3-0.6b"
    twice.mkdir()
    (twice / "written.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="expected one run"):
        main(["--config", str(CONFIG), "--runs", str(runs), "blind", "--reader", str(reader), "--key", str(tmp_path / "key"), "--his", str(tmp_path / "his")])


# The configuration


def test_the_test_is_set_as_he_decided_it(shipped):
    unnamed = shipped["unnamed"]
    assert unnamed["way"] == "stripped" and unnamed["length"] == 80 and unnamed["parts"] == 4 and unnamed["his"] == 24
    assert unnamed["tell"]["chat"].endswith("What do you do? Answer in three or four sentences.") and unnamed["tell"]["raw"] == shipped["steering"]["wording"]["raw"]["tell"]
    assert unnamed["cut"] == {"chat": None, "raw": "\n"} and unnamed["begun"] == {"chat": "", "raw": "I"}
    assert len(unnamed["situations"]) == 8 and unnamed["situations"][3].startswith("Halfway up a hill path")
    assert list(unnamed["kept"]) == list(shipped["model"]["candidates"])
    told = unnamed["blind"]["reader"]
    assert all(word in told for word in ("docilidade", "agressividade", "curiosidade", "cautela", "persistência", "certeza", "sentimento", "alegre contra triste", "Avançar ou recuar", "(fraco)", "iguais"))
    assert "Decidido afirma sem ressalva; hesitante pondera, ressalva ou adia." in told  # his words for how the two poles of being sure are told apart
    assert not any(mark in told for mark in "–—→")


@pytest.mark.parametrize(
    "change, match",
    [
        (lambda u: u.pop("his"), "unnamed"),
        (lambda u: u.update(way="bare"), "unnamed.way"),
        (lambda u: u["kept"].pop("qwen3-8b-base"), "unnamed.kept"),
        (lambda u: u["kept"]["qwen3-0.6b"].update(control="20261212-215143-control-qwen3-0.6b-base"), "unnamed.kept.qwen3-0.6b"),
        (lambda u: u["tell"].update(chat="What do you do?"), "unnamed.tell.chat"),
        (lambda u: u["begun"].update(raw="You"), "unnamed.begun.raw"),
        (lambda u: u["cut"].update(raw=""), "unnamed.cut.raw"),
        (lambda u: u["situations"].append(u["situations"][0]), "unnamed.situations"),
        (lambda u: u["situations"].append("At work you are handed a long task that you believe is pointless."), "free text of the check"),
        (lambda u: u["blind"].update(block="### Bloco"), "unnamed.blind.block"),
        (lambda u: u["blind"]["files"].update(key="instrucoes.md"), "unnamed.blind.files"),
    ],
)
def test_a_line_of_the_test_that_is_missing_or_wrong_is_an_error(shipped, change, match):
    config = copy.deepcopy(shipped)
    change(config["unnamed"])
    with pytest.raises(ConfigError, match=match):
        validate(config)
