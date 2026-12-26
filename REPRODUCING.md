# Reproducing

## Without a model

Python 3.12 and [uv](https://docs.astral.sh/uv/). A few minutes in all.

```bash
uv run python scripts/recount.py
```

```bash
uv run python scripts/tables.py --check
```

```bash
uv run pytest -q
```

The first counts the verdict of the last stage again from `readings.npz` and `chance.npz`, with code of its own. The second fails if `docs/results.md` is not what the records say. The third runs the tests on a stand-in for a model, with directions planted in it. The tests have only been run on a Mac with Apple silicon, and those of `stream.py` and `model.py` need `mlx`.

## With the models

A Mac with Apple silicon. The runs were made on one, with `mlx-lm`, in single precision. The six models have to be in the Hugging Face cache at the revisions in `config/latent.yaml`; the code never downloads them. For example:

```bash
uv run python -c "from huggingface_hub import snapshot_download; snapshot_download('mlx-community/Qwen3-0.6B-8bit', revision='11de96878523501bcaa86104e3c186de07ff9068')"
```

The last stage, on one model, and then the count over all six:

```bash
uv run python -m conatus.latent.crossed read --model qwen3-0.6b
```

```bash
uv run python -m conatus.latent.crossed line
```

It took 10, 12, 19, 26, 31 and 116 minutes for the six models, from the smallest to the 8B. A run writes a new directory under `runs/`. `line` expects one run of this stage for each model, so move the run that is here out of `runs/` before counting your own.

The stages before it, each on one model:

```bash
uv run python -m conatus.latent.ruler control --model qwen3-0.6b
```

```bash
uv run python -m conatus.latent.remeasure --model qwen3-0.6b
```

```bash
uv run python -m conatus.latent.carried alone --model qwen3-0.6b
```

The last stage takes its directions, layers and doses from the runs named in the configuration (`unnamed.kept` and `crossed.kept`), checks that the directions are the file the stage before read, and refuses to run if the choices are not the ones that were locked.
