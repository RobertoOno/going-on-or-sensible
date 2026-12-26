"""The stream, on models of the three architectures of the candidates, each a few layers
of random weights. No test loads a language model."""

import numpy as np
import pytest
from latent_tiny import KINDS, WIDTH, tiny

from conatus.latent.stream import HEAD, STORED, WHOLE, Stream

mx = pytest.importorskip("mlx.core")


def logits(model, tokens) -> np.ndarray:
    return np.array(model(mx.array(tokens)).astype(mx.float32))


TOKENS = [[1, 2, 3, 4, 5, 6]]


@pytest.mark.parametrize("kind", KINDS)
def test_an_open_stream_with_nothing_added_changes_nothing(kind):
    model = tiny(kind)
    before = logits(model, TOKENS)
    stream = Stream(model)
    assert np.array_equal(logits(model, TOKENS), before)
    stream.close()
    assert np.array_equal(logits(model, TOKENS), before)


@pytest.mark.parametrize("kind", KINDS)
def test_what_each_layer_hands_on_is_read(kind):
    model = tiny(kind)
    stream = Stream(model)
    with stream.reading() as seen:
        model(mx.array(TOKENS))
    assert sorted(seen) == list(range(len(model.layers)))
    assert all(seen[layer].shape == (1, len(TOKENS[0]), WIDTH) for layer in seen)
    assert stream.seen is None  # and nothing is kept once outside
    assert not np.allclose(np.array(seen[0]), np.array(seen[len(seen) - 1]))


@pytest.mark.parametrize("kind", KINDS)
def test_a_vector_added_moves_what_comes_out_and_only_while_it_is_added(kind):
    model = tiny(kind)
    before = logits(model, TOKENS)
    stream = Stream(model)
    vector = mx.ones((WIDTH,))
    with stream.adding({1: vector}):
        moved = logits(model, TOKENS)
    assert not np.allclose(moved, before, atol=1e-3)
    assert np.array_equal(logits(model, TOKENS), before)
    with stream.adding({1: mx.zeros((WIDTH,))}):
        assert np.allclose(logits(model, TOKENS), before, atol=1e-5)


@pytest.mark.parametrize("kind", KINDS)
def test_what_is_added_is_seen_from_that_layer_on(kind):
    model = tiny(kind)
    stream = Stream(model)
    with stream.reading() as plain:
        model(mx.array(TOKENS))
    vector = 3.0 * mx.ones((WIDTH,))
    with stream.adding({1: vector}), stream.reading() as pushed:
        model(mx.array(TOKENS))
    assert np.allclose(np.array(pushed[0]), np.array(plain[0]), atol=1e-5)
    assert np.allclose(np.array(pushed[1]), np.array(plain[1]) + 3.0, atol=1e-4)
    assert not np.allclose(np.array(pushed[2]), np.array(plain[2]), atol=1e-3)


@pytest.mark.parametrize("kind", KINDS)
def test_each_row_takes_its_own_vector(kind):
    model = tiny(kind)
    stream = Stream(model)
    alone = logits(model, TOKENS)
    vector = np.ones(WIDTH, dtype=np.float32)
    with stream.adding({1: mx.array(vector)}):
        pushed = logits(model, TOKENS)
    rows = mx.array(np.stack([np.zeros(WIDTH, dtype=np.float32), vector])[:, None, :])  # the first row gets nothing
    with stream.adding({1: rows}):
        both = logits(model, TOKENS * 2)
    assert np.allclose(both[0], alone[0], atol=1e-4)
    assert np.allclose(both[1], pushed[0], atol=1e-4)


@pytest.mark.parametrize("kind", KINDS)
def test_the_layers_stay_the_model_s_own(kind):
    model = tiny(kind)
    names = [type(layer).__name__ for layer in model.layers]
    layers = list(model.layers)
    stream = Stream(model)
    assert all(mine is theirs for mine, theirs in zip(stream.layers, model.layers, strict=True))
    assert [type(layer).__name__ for layer in model.layers] == names
    stream.close()
    assert all(type(layer).__call__ is cls.__call__ for layer, cls in zip(layers, stream._classes, strict=True))


def test_a_vector_added_holds_token_by_token_with_the_cache():
    """Read one token at a time, as when a model writes, the stream gives what it gives read whole."""
    from mlx_lm.models.cache import make_prompt_cache

    model = tiny("qwen3")
    plain = logits(model, TOKENS)
    stream = Stream(model)
    with stream.adding({1: mx.ones((WIDTH,))}):
        whole = logits(model, TOKENS)
        cache = make_prompt_cache(model)
        last = None
        for token in TOKENS[0]:
            last = np.array(model(mx.array([[token]]), cache=cache).astype(mx.float32))
    # The two ways of reading differ in the third decimal with nothing added as well; what
    # the vector does is a hundred times that.
    assert np.allclose(last[0, -1], whole[0, -1], atol=1e-2)
    assert np.abs(whole[0, -1] - plain[0, -1]).max() > 0.1


@pytest.mark.parametrize("kind", KINDS)
def test_a_model_kept_in_half_precision_works_in_single_precision_from_where_the_stream_says(kind):
    model = tiny(kind)
    model.set_dtype(mx.bfloat16)  # as the models of this line are kept
    stream, tokens = Stream(model), mx.array(TOKENS)
    assert stream.precision == STORED

    def read() -> tuple[set, object]:
        with stream.reading() as seen:
            scores = model(tokens)
            return {seen[layer].dtype for layer in seen}, scores

    kinds, stored = read()
    assert kinds == {mx.bfloat16} and stored.dtype == mx.bfloat16  # as it is kept: the scores come out already rounded
    stream.compute(HEAD)
    kinds, head = read()
    assert kinds == {mx.bfloat16, mx.float32} and head.dtype == mx.float32  # only what the last layer hands on is turned
    stream.compute(WHOLE)
    kinds, whole = read()
    assert kinds == {mx.float32} and whole.dtype == mx.float32  # every layer works in single precision
    stream.compute(STORED)
    assert read()[1].dtype == mx.bfloat16  # and it can be left as it is kept again
    with pytest.raises(ValueError, match="no precision 'double'"):
        stream.compute("double")
    stream.close()
    model.set_dtype(mx.float32)  # the same weights, each turned to single precision
    assert np.allclose(np.array(whole), np.array(model(tokens)), atol=1e-5)  # is what working in it throughout gives
    assert not np.allclose(np.array(stored.astype(mx.float32)), np.array(whole), atol=1e-5)  # and not what the model gives as it is kept


def test_a_vector_is_added_in_the_precision_the_model_works_in():
    model = tiny("qwen3")
    model.set_dtype(mx.bfloat16)
    stream, tokens = Stream(model), mx.array(TOKENS)
    stream.compute(WHOLE)
    vector = mx.array(np.linspace(-1, 1, WIDTH).astype(np.float32))
    with stream.reading() as seen:
        model(tokens)
        plain = np.array(seen[0])
    with stream.adding({0: vector}), stream.reading() as seen:
        model(tokens)
        assert seen[0].dtype == mx.float32 and np.allclose(np.array(seen[0]), plain + np.array(vector), atol=1e-5)
    stream.close()
