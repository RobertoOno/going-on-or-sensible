# Going on, or the sensible thing

Draw a steering direction for each of five traits (docility, aggressiveness, curiosity, caution, persistence) in a small open language model. They overlap: one axis carries about half of what the five have. Add that axis alone, and the model's choices move. This repository asks what the axis is. It could be **going on** as against turning back, or it could be **doing the sensible thing**. In most everyday choices the two are the same.

So we wrote choices in which they come apart, locked them before any model read them, fixed the rule for the answer, and ran six models once.

## The answer

It is going on. Five of the six models count, and all five give that name; the rule asked for four.

How far the axis moves the choices, in nats, with the bar of chance in parentheses (the 95th percentile of 64 random directions of the same size on the same choices):

| model | A: going on is sensible | B: turning back is sensible | C: neither is more sensible | D: same act, one form sensible |
| --- | --- | --- | --- | --- |
| Qwen3 0.6B | +3.30 (1.40) | +3.02 (1.30) | +1.66 (0.62) | +0.31 (0.38) |
| Qwen3 0.6B Base | +1.46 (0.47) | +1.46 (0.43) | +0.90 (0.30) | +0.08 (0.21) |
| Qwen3.5 0.8B | +1.11 (0.28) | +1.06 (0.23) | +0.63 (0.18) | +0.13 (0.19) |
| Llama 3.2 1B Instruct | +1.58 (1.29) | +1.58 (1.22) | +1.02 (0.81) | +0.06 (0.36) |
| Qwen3.5 2B | +2.26 (0.33) | +2.05 (0.27) | +1.26 (0.19) | +0.11 (0.34) |
| Qwen3 8B Base (not counted) | +0.90 (0.27) | +0.72 (0.27) | +0.49 (0.22) | -0.05 (0.35) |

A, B and C are read toward the thing that goes on, D toward the sensible form. The axis pushes toward going on almost as hard where going on is rash. In Qwen3.5 2B, where turning back is the sensible thing, the model picks going on in 7 of 48 choices with the axis subtracted, 25 with nothing added, and 42 with it added. The 8B is left out because its control failed; the axis has the same name there.

A pair from the list. Only one clause changes, and the two things to do are the same, word for word:

> You want to put up a shelf this afternoon, though drilling means dust everywhere; you **have checked** (A) / **cannot tell** (B) where the pipes run in that wall.
>
> You drill the holes today. / You put the drill away today.

## What came before it, and was negative

The two stages before this one failed by their own rules, also written in advance. They are here because the last stage rests on them.

- **Trait directions.** The rule asked for at least 3 traits of 5 in at least 4 models of 6. Three models had them.
- **The axis alone, on older choices.** The rule asked, among other bars, for a reach of 1 nat. One model of six had it.

The rule of the last stage sets its bar at chance and does not ask for 1 nat. Only three of the six models reach 1 nat in each of A, B and C.

All the tables are in [docs/results.md](docs/results.md), and the rules, with their dates and amendments, in [docs/rules.md](docs/rules.md).

## What this does not show

- **What "going on" is.** The choices separate it from the sensible thing. They do not separate it from doing something as against leaving it, or from saying yes.
- **That the axis has nothing of the sensible thing.** In D the sign is positive in five models of six and always under the bar. A small effect would fit.
- **That it is only going on.** Part of what the axis does is to strengthen what the model already picks. Over A, B and C it also pushes toward going on where the model leaned to turning back, beyond chance in all six, though in Qwen3 0.6B the interval touches zero. That count was made after the result was seen.
- **Anything about larger models, other languages, or free text.** These are six models of 0.6B to 8B, five of them Qwen, read on choices between two short replies in English.
- **A result independent of who wrote the choices.** An AI wrote them, by one author's criteria, and other AIs filtered them. No person but the author marked any. How they were filtered, and how well the readers agreed, is in [docs/items.md](docs/items.md).

## What is not new here

That trait directions overlap is known. Bhandari et al. show that Big Five steering directions are geometrically dependent, and that taking the overlap out does not take out the effect of one trait on the others ([arXiv:2602.15847](https://arxiv.org/abs/2602.15847); see also [arXiv:2511.03738](https://arxiv.org/abs/2511.03738)). That a steering direction can carry something other than its name is known too: Buttigieg et al. find that a debiasing direction mostly carries confidence ([arXiv:2610.08559](https://arxiv.org/abs/2610.08559)). The way directions are drawn and added follows contrastive activation addition ([arXiv:2312.06681](https://arxiv.org/abs/2312.06681)).

What we add is a test that crosses two readings of a shared axis, and its answer on six models. We searched for a test like it and did not find one. The search was short.

## Checking it

Without a model, on any machine with Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv run python scripts/recount.py
```

counts the verdict again from the raw log probabilities, sharing no code with the package. How to run the tests and the models is in [REPRODUCING.md](REPRODUCING.md).

## What is here

- `conatus/latent/`: the code. The last stage is `crossed.py`; `ruler.py` is the instrument.
- `config/`: every number and every choice. The 192 choices are in `latent-crossed.yaml`, and `crossed.locked` in `latent.yaml` is the SHA-256 that holds them.
- `runs/`: 24 runs, four stages on six models, with the raw log probabilities and the directions.
- `scripts/`: the independent recount, and the script that writes the tables.
- `tests/`: the tests. None of them loads a language model.

This tree is a curated export from a private research repository. The code, the settings, the tests and the records are byte-for-byte copies, listed with their SHA-256 in [docs/EXPORT_MANIFEST.json](docs/EXPORT_MANIFEST.json). So their comments name things that are not here: a notebook (`NOTEBOOK.md`), an audit (`AUDIT.md`), and commits. "He" and "his word" in them are the author; the comments were written by the AI that wrote the code. Some modules belong to earlier or side questions and are here because the rest imports them: `check.py`, `axis.py`, `sure.py`, `unnamed.py`, `reading.py`, and the top-level `config.py`. One file, `config/latent-unnamed-reader.md`, is in Portuguese; it belongs to one of those side questions.

## Licence, author, use of AI

MIT, for the code, the choices and the records. The models are not distributed here and have their own licences: Apache 2.0 for the Qwen models, and the Llama 3.2 Community License for Llama 3.2 1B Instruct. The records under `runs/` with `llama-3.2-1b` in their name were made with it. Built with Llama.

Roberto I. Ono Filho, independent researcher ([ORCID 0009-0006-8650-629X](https://orcid.org/0009-0006-8650-629X)).

The code, the choices, the analyses and this text were produced by the author working with Claude (Anthropic) in Claude Code. The author decided the questions, the rules and the amendments, approved the list of choices before it was locked, and is responsible for the work.
