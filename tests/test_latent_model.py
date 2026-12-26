"""A model in MLX format as the check reads it, on models of a few layers of random
weights with a tokenizer of words. No test loads a language model."""

import numpy as np
import pytest
from latent_tiny import KINDS, VOCAB, WIDTH, Words, tiny

from conatus.latent.model import MlxLatent
from conatus.latent.stream import WHOLE

mx = pytest.importorskip("mlx.core")

TEXT = "the river runs south to the sea and the town sits on its bank"
ASK = "a door is closed what do you do A open it B walk on answer"


def latent(kind: str = "qwen3", speaks: str = "raw", batch: int = 4, bos: int | None = None) -> MlxLatent:
    return MlxLatent("tiny", tiny(kind), Words(bos), speaks, {}, batch)


def some(rng, n: int, depth: int) -> list:
    """Additions at several layers, the first of them nothing."""
    return [None] + [(int(rng.integers(depth)), rng.normal(size=WIDTH).astype(np.float32)) for _ in range(n - 1)]


@pytest.mark.parametrize("kind", KINDS)
def test_it_knows_its_depth_and_width(kind):
    model = latent(kind)
    assert (model.depth, model.width) == (len(model.model.layers), WIDTH)


@pytest.mark.parametrize("kind", KINDS)
def test_the_residual_is_the_mean_and_the_size_of_what_each_layer_hands_on_after_the_first_position(kind):
    model = latent(kind)
    mean, size = model.residual([TEXT, "a short one"])
    assert mean.shape == (2, model.depth, WIDTH) and size.shape == (2, model.depth)
    with model.stream.reading() as seen:
        model.model(mx.array([model.tokenizer.encode(TEXT)]))
    for layer in range(model.depth):
        after = np.array(seen[layer][0, 1:].astype(mx.float32))
        assert np.allclose(mean[0, layer], after.mean(axis=0), atol=1e-5)
        assert np.isclose(size[0, layer], np.linalg.norm(after, axis=-1).mean(), rtol=1e-4)
        assert size[0, layer] >= np.linalg.norm(mean[0, layer]) - 1e-4  # a mean is no larger than what it is the mean of


@pytest.mark.parametrize("bos", [None, 1])
def test_the_first_position_is_left_out_whatever_it_is(bos):
    model = latent(bos=bos)
    with model.stream.reading() as seen:
        model.model(mx.array([model.tokenizer.encode(TEXT)]))
    whole = np.array(seen[0][0].astype(mx.float32).mean(axis=0))
    mean, _ = model.residual([TEXT])
    assert not np.allclose(mean[0, 0], whole, atol=1e-3)
    with pytest.raises(ValueError, match="the first is left out"):
        latent().residual(["one"])


@pytest.mark.parametrize("kind", KINDS)
def test_prefer_reads_the_two_options_off_the_next_token(kind):
    model = latent(kind)
    got = model.prefer(ASK, (" A", " B"), [None])
    logits = np.array(model.model(mx.array([model.tokenizer.encode(ASK)]))[0, -1].astype(mx.float32), dtype=np.float64)
    logp = logits - np.log(np.exp(logits).sum())
    ids = [model.tokenizer.encode(option, add_special_tokens=False)[0] for option in (" A", " B")]
    assert got.shape == (1, 2)
    assert np.allclose(got[0], logp[ids], atol=1e-4)
    assert np.all(got < 0)


@pytest.mark.parametrize("kind", KINDS)
def test_every_addition_is_read_as_if_alone_however_they_go_through(kind):
    additions = some(np.random.default_rng(0), 7, 3)
    together, alone = latent(kind, batch=4), latent(kind, batch=1)
    for read in (lambda model: model.prefer(ASK, (" A", " B"), additions), lambda model: model.loss(TEXT, additions), lambda model: model.spread(TEXT, additions)):
        a, b = read(together), read(alone)
        assert a.shape[0] == 7
        assert np.allclose(a, b, atol=1e-3)
        assert not np.allclose(a[1:], a[0], atol=1e-3)  # and a vector added moves what is read


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("speaks", ["raw", "chat"])
def test_answered_reads_every_layer_at_the_answer_for_each_of_the_two_answers(kind, speaks):
    model = latent(kind, speaks)
    got = model.answered(ASK, (" A", " B"))
    assert got.shape == (2, model.depth, WIDTH)
    for n, option in enumerate((" A", " B")):
        with model.stream.reading() as seen:
            model.model(mx.array([model.tokens(ASK) + [model.single(option)]]))
        for layer in range(model.depth):
            assert np.allclose(got[n, layer], np.array(seen[layer][0, -1].astype(mx.float32)), atol=1e-4)
    assert not np.allclose(got[0], got[1], atol=1e-3)  # the two answers are not the same to it


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("speaks", ["raw", "chat"])
def test_asked_reads_every_layer_at_the_last_position_of_the_prompt_before_any_answer(kind, speaks):
    model = latent(kind, speaks)
    got = model.asked(ASK)
    assert got.shape == (model.depth, WIDTH)
    with model.stream.reading() as seen:
        model.model(mx.array([model.tokens(ASK) + [model.single(" A")]]))
    for layer in range(model.depth):
        assert np.allclose(got[layer], np.array(seen[layer][0, -2].astype(mx.float32)), atol=1e-4)  # where the answer is about to come: the same whatever answer follows
    assert not np.allclose(got, model.answered(ASK, (" A", " B"))[0], atol=1e-3)  # and not what is there once an answer has been read


def greedy(model: MlxLatent, prompt: str, addition, length: int) -> list[int]:
    """The likeliest token each time, the whole text read again for every token."""
    tokens, written = model.tokens(prompt), []
    with model.stream.adding(model._rows([addition])):
        for _ in range(length):
            written.append(int(mx.argmax(model.model(mx.array([tokens + written]))[0, -1]).item()))
    return written


@pytest.mark.parametrize("kind", KINDS)
def test_write_is_the_likeliest_token_each_time_with_the_vector_added_at_every_position(kind):
    model = latent(kind)
    addition = (1, 4 * np.random.default_rng(0).normal(size=WIDTH).astype(np.float32))
    plain, steered = model.write(ASK, None, 6), model.write(ASK, addition, 6)
    assert plain == model.tokenizer.decode(greedy(model, ASK, None, 6))
    assert steered == model.tokenizer.decode(greedy(model, ASK, addition, 6))
    assert steered != plain and len(plain.split()) == 6
    assert model.stream.add == {}  # and nothing stays added


@pytest.mark.parametrize("kind", KINDS)
def test_a_model_kept_in_half_precision_writes_in_single_precision_as_it_reads_in_it(kind):
    """The ruler works in single precision from the first layer on, and with it the
    traits are read again and the model is left to write: token by token, with what it
    has read kept, it writes what it would reading everything again each time."""
    model = latent(kind)
    model.model.set_dtype(mx.float16)
    model.stream.compute(WHOLE)
    addition = (1, 4 * np.random.default_rng(0).normal(size=WIDTH).astype(np.float32))
    plain, steered = model.write(ASK, None, 6), model.write(ASK, addition, 6)
    assert plain == model.tokenizer.decode(greedy(model, ASK, None, 6)) and steered == model.tokenizer.decode(greedy(model, ASK, addition, 6))
    assert steered != plain and len(plain.split()) == 6 and model.stream.add == {}


def test_write_stops_at_the_end_of_a_turn():
    model = latent()
    first = greedy(model, ASK, None, 6)
    end = first[2]
    model.tokenizer.eos_token_ids = {end}
    assert model.write(ASK, None, 6) == model.tokenizer.decode(first[: first.index(end)])  # what came before it, and not the mark itself


@pytest.mark.parametrize("kind", KINDS)
def test_write_stops_where_what_is_written_first_holds_a_mark_and_leaves_out_what_comes_from_there_on(kind):
    model = latent(kind)
    first = greedy(model, ASK, None, 6)
    whole = model.tokenizer.decode(first)
    mark = model.tokenizer.decode(first[2:3])  # what the third token is written as
    assert model.write(ASK, None, 6, mark) == whole.split(mark)[0] != whole
    assert model.write(ASK, None, 6, "never written") == model.write(ASK, None, 6) == whole  # a mark that does not come leaves it as it is
    addition = (1, 4 * np.random.default_rng(0).normal(size=WIDTH).astype(np.float32))
    steered = model.tokenizer.decode(greedy(model, ASK, addition, 6))
    assert model.write(ASK, addition, 6, " ") == steered.split(" ")[0] and model.stream.add == {}


def test_how_long_a_text_is_is_how_many_tokens_it_is_with_no_mark_of_a_beginning():
    assert latent().long("the river runs south") == 4 and latent(bos=1).long("the river runs south") == 4 and latent().long("") == 0


def test_loss_is_the_mean_surprise_of_each_token_after_the_first():
    model = latent()
    tokens = model.tokenizer.encode(TEXT)
    logits = np.array(model.model(mx.array([tokens[:-1]]))[0].astype(mx.float32), dtype=np.float64)
    logp = logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))
    expected = -np.mean([logp[n, token] for n, token in enumerate(tokens[1:])])
    got = model.loss(TEXT, [None])
    assert got.shape == (1,) and np.isclose(got[0], expected, atol=1e-4)
    assert 0 < got[0] < 2 * np.log(VOCAB)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("bos", [None, 1])
def test_spread_is_the_entropy_of_the_next_token_at_each_position_after_the_first(kind, bos):
    model = latent(kind, bos=bos)
    tokens = model.tokenizer.encode(TEXT)
    with model.stream.reading() as seen:
        logits = np.array(model.model(mx.array([tokens]))[0].astype(mx.float32), dtype=np.float64)
        handed = [np.array(seen[layer][0].astype(mx.float32)) for layer in range(model.depth)]
    p = np.exp(logits - logits.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    entropy = -(p * np.log(p)).sum(axis=-1)
    at, each = model.spread_at(TEXT)
    assert at.shape == (len(tokens) - 1, model.depth, WIDTH) and each.shape == (len(tokens) - 1,)
    assert np.allclose(each, entropy[1:], atol=1e-4) and np.all((each > 0) & (each <= np.log(VOCAB) + 1e-6))
    assert all(np.allclose(at[:, layer], handed[layer][1:], atol=1e-5) for layer in range(model.depth))  # what each layer hands on at the same positions
    got = model.spread(TEXT, [None])
    assert got.shape == (1,) and np.isclose(got[0], entropy[1:].mean(), atol=1e-4)  # and over a passage, their mean


def test_a_passage_of_one_position_has_no_next_token_to_read_after_the_first():
    model = latent()
    with pytest.raises(ValueError, match="the first is left out"):
        model.spread("river", [None])
    with pytest.raises(ValueError, match="the first is left out"):
        model.spread_at("river")


def test_a_prompt_goes_in_the_chat_format_or_as_plain_text():
    raw, chat = latent(speaks="raw"), latent(speaks="chat")
    assert raw.tokens(ASK) == raw.tokenizer.encode(ASK)
    assert len(chat.tokens(ASK)) == len(raw.tokens(ASK)) + 4  # "user says" before and "assistant says" after
    marked = latent(speaks="chat", bos=1)
    assert marked.tokens(ASK)[0] != 1  # the chat format brings its own marks


def test_an_option_has_to_be_one_token():
    model = latent()
    assert isinstance(model.single(" A"), int)
    with pytest.raises(ValueError, match="2 tokens"):
        model.single("option A")


def test_a_model_that_is_not_on_this_machine_is_not_fetched():
    spec = {"repo": "nobody/no-such-model", "revision": "0" * 40, "speaks": "raw"}
    with pytest.raises(FileNotFoundError, match="does not fetch a model"):
        MlxLatent.load("absent", spec, {}, 4)
