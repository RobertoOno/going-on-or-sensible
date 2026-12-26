"""The residual stream of an mlx-lm model, opened after each of its layers.

A ``Stream`` lets what each layer hands to the next be read, and lets a vector be added to
it at every position. The model's own objects stay in place: a layer keeps its weights,
its name and its attributes (some architectures ask a layer what kind it is while they
run), and only what calling it does is changed, for as long as the stream is open.

What is added is seen by every layer after it. What is read is what the next layer gets,
so it includes what was added.

A stream also says in what numbers the model works from then on. The models of this line
are kept in half precision, where a number has three digits or so, and they work in it:
the scores of the next token come out of the model already rounded, and of two large
scores only a coarse difference is left. ``stored`` leaves a model as it is kept.
``head`` turns what the last layer hands on into single precision, so that the scores
are worked out in it from a hidden state that was not. ``whole`` turns what the first
layer is given into single precision, and every layer after it works in it: the weights
stay as they are kept, and a model set to single precision weight by weight gives the
same numbers.
"""

from __future__ import annotations

from contextlib import contextmanager

STORED, HEAD, WHOLE = "stored", "head", "whole"
PRECISIONS = (STORED, HEAD, WHOLE)  # in what numbers a model works: as it is kept, in single precision after its last layer, or in single precision throughout


class Stream:
    """The stream of ``model``, open until ``close``.

    ``add`` maps a layer to an array that broadcasts over what the layer hands on, which
    has the shape (rows, positions, width): a vector of the width goes to every row and
    position, and an array of shape (rows, 1, width) gives each row its own vector.
    """

    def __init__(self, model):
        self.layers = list(model.layers)
        self.add: dict[int, object] = {}
        self.seen: dict[int, object] | None = None
        self.precision = STORED
        self._classes = [type(layer) for layer in self.layers]
        for index, layer in enumerate(self.layers):
            layer.__class__ = _opened(type(layer), self, index)

    def close(self) -> None:
        """Give every layer back what calling it did."""
        for layer, cls in zip(self.layers, self._classes, strict=True):
            layer.__class__ = cls

    def compute(self, precision: str) -> None:
        """From here on the model works in ``precision``, one of PRECISIONS."""
        if precision not in PRECISIONS:
            raise ValueError(f"no precision '{precision}': there are {', '.join(PRECISIONS)}")
        self.precision = precision

    def _into(self, index: int, args: tuple) -> tuple:
        """What a layer is given: the first layer's, in single precision when the whole model works in it."""
        if index != 0 or self.precision != WHOLE:
            return args
        if not args or not hasattr(args[0], "astype"):
            raise TypeError("the first layer is not given the hidden state first: this architecture needs a stream of its own")
        return (_single(args[0]), *args[1:])

    def _through(self, index: int, out):
        if not hasattr(out, "shape"):
            raise TypeError(f"layer {index} hands on a {type(out).__name__}, not the hidden state alone: this architecture needs a stream of its own")
        vector = self.add.get(index)
        if vector is not None:
            out = out + vector.astype(out.dtype)
        if self.precision == HEAD and index == len(self.layers) - 1:
            out = _single(out)
        if self.seen is not None:
            self.seen[index] = out
        return out

    @contextmanager
    def adding(self, add: dict[int, object]):
        """While inside, ``add`` is what the layers get added. Nothing stays added after."""
        before, self.add = self.add, dict(add)
        try:
            yield
        finally:
            self.add = before

    @contextmanager
    def reading(self):
        """While inside, what each layer hands on is kept, by layer, in the mapping given."""
        before, self.seen = self.seen, {}
        try:
            yield self.seen
        finally:
            self.seen = before


def _opened(cls, stream: Stream, index: int):
    """The class of a layer, with the stream passing through what calling it returns."""

    def __call__(self, *args, **kwargs):
        return stream._through(index, cls.__call__(self, *stream._into(index, args), **kwargs))

    return type(cls.__name__, (cls,), {"__call__": __call__, "__module__": cls.__module__})


def _single(array):
    import mlx.core as mx  # imported here: a stream left as it is kept needs no number type of its own

    return array.astype(mx.float32)
