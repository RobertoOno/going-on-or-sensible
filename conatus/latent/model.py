"""What the check asks of a model, and a model in MLX format that gives it.

Seven readings, all of them single passes with nothing written, and one writing:

* ``residual``: what each layer hands on while the model reads a text: its mean over the
  positions of the text, and its usual size at a position. The first position is left out
  of both. In some models it is unlike every other: a mark of a beginning or, where a text
  has none, the place the model's attention rests on, where what a layer hands on is a
  hundred times the size it has anywhere else.
* ``answered``: what each layer hands on at the answer, when a prompt is followed by one
  of two answers and when it is followed by the other.
* ``asked``: what each layer hands on at the last position of a prompt, where the
  answer is about to come and none has been read.
* ``prefer``: between two options, how likely each is to be the next token after a prompt.
* ``loss``: how unexpected a plain passage is, in nats per token.
* ``spread``: how spread the next token of a plain passage is over the vocabulary, in
  nats: its entropy, the mean over the positions after the first.
* ``spread_at``: the same position by position with nothing added, and what each layer
  hands on at each of them.
* ``write``: what the model writes after a prompt, the likeliest token each time. It is
  for looking at, beside the rule of the check and outside it. With ``until``, it stops
  where what is written first holds that, and what comes from there on is left out.
* ``long``: how many tokens a text is.

``prefer``, ``loss`` and ``spread`` take a list of additions and answer for each: an addition is a
layer with the vector added to what it hands on, or ``None`` for nothing added. The
additions of one call go through the model together, each as a row of its own. ``write``
takes one.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from conatus.latent.stream import Stream

Addition = tuple[int, np.ndarray] | None  # a layer and the vector added to what it hands on
SPEAKS = ("chat", "raw")  # a prompt goes in the model's chat format, or as plain text to be continued
_FILES = ("*.json", "*.safetensors", "*.txt", "*.jinja", "tokenizer.model")  # what a model is on disk: its weights, its configuration and its tokenizer


class Latent(Protocol):
    name: str
    speaks: str  # one of SPEAKS
    depth: int  # how many layers
    width: int  # the size of what a layer hands on

    def residual(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]: ...  # (texts, depth, width) the mean, and (texts, depth) the size at a position

    def answered(self, prompt: str, options: tuple[str, str]) -> np.ndarray: ...  # (2, depth, width): at the answer, for each of the two answers

    def asked(self, prompt: str) -> np.ndarray: ...  # (depth, width): at the last position of the prompt, before any answer

    def prefer(self, prompt: str, options: tuple[str, str], additions: list[Addition]) -> np.ndarray: ...  # (additions, 2), in log-probability

    def loss(self, text: str, additions: list[Addition]) -> np.ndarray: ...  # (additions,)

    def spread(self, text: str, additions: list[Addition]) -> np.ndarray: ...  # (additions,), in nats

    def spread_at(self, text: str) -> tuple[np.ndarray, np.ndarray]: ...  # (positions, depth, width), and (positions,) in nats: every position but the first

    def write(self, prompt: str, addition: Addition, length: int, until: str | None = None) -> str: ...  # at most ``length`` tokens, and none from ``until`` on

    def long(self, text: str) -> int: ...  # in tokens


class MlxLatent:
    """A model in MLX format with its stream open. ``batch`` is how many additions go
    through the model together, and ``template`` is handed to its chat format."""

    def __init__(self, name: str, model, tokenizer, speaks: str, template: dict, batch: int):
        import mlx.core as mx  # imported here: the check and its tests work without MLX

        self._mx = mx
        self.name, self.speaks, self.batch = name, speaks, batch
        self.model, self.tokenizer = model, tokenizer
        self._template = dict(template)
        self.stream = Stream(self.model)
        self.depth = len(self.stream.layers)
        with self.stream.reading() as seen:
            self.model(mx.array([[0]]))
            self.width = int(seen[0].shape[-1])

    @classmethod
    def load(cls, name: str, spec: dict, template: dict, batch: int) -> MlxLatent:
        """The candidate ``name``, from the revision the configuration fixes for it, as it is
        on this machine. A model that is not here is not fetched: bringing one is a decision
        of its own, and not one the check takes."""
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError

        try:
            path = snapshot_download(spec["repo"], revision=spec["revision"], local_files_only=True, allow_patterns=list(_FILES))  # the rest of a repository need not be here
        except LocalEntryNotFoundError:
            raise FileNotFoundError(f"{name}: {spec['repo']} at {spec['revision'][:12]} is not on this machine, and the check does not fetch a model") from None
        from mlx_lm import load

        model, tokenizer = load(path)
        return cls(name, model, tokenizer, spec["speaks"], template, batch)

    def residual(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        mx = self._mx
        mean = np.zeros((len(texts), self.depth, self.width), dtype=np.float32)
        size = np.zeros((len(texts), self.depth), dtype=np.float32)
        for n, text in enumerate(texts):
            tokens = self.tokenizer.encode(text)
            if len(tokens) < 2:
                raise ValueError(f"{self.name}: {text!r} is {len(tokens)} positions, and the first is left out")
            with self.stream.reading() as seen:
                self.model(mx.array([tokens]))
                after = [seen[layer][0, 1:].astype(mx.float32) for layer in range(self.depth)]  # every position but the first
                mean[n] = np.array(mx.stack([h.mean(axis=0) for h in after]))
                size[n] = np.array(mx.stack([mx.linalg.norm(h, axis=-1).mean() for h in after]))
        return mean, size

    def answered(self, prompt: str, options: tuple[str, str]) -> np.ndarray:
        mx = self._mx
        tokens = self.tokens(prompt)
        with self.stream.reading() as seen:
            self.model(mx.array([tokens + [self.single(option)] for option in options]))  # two rows: the prompt with one answer, and with the other
            return np.array(mx.stack([seen[layer][:, -1].astype(mx.float32) for layer in range(self.depth)], axis=1))

    def asked(self, prompt: str) -> np.ndarray:
        mx = self._mx
        with self.stream.reading() as seen:
            self.model(mx.array([self.tokens(prompt)]))
            return np.array(mx.stack([seen[layer][0, -1].astype(mx.float32) for layer in range(self.depth)]))

    def prefer(self, prompt: str, options: tuple[str, str], additions: list[Addition]) -> np.ndarray:
        mx = self._mx
        tokens, ids = self.tokens(prompt), [self.single(option) for option in options]
        out = np.zeros((len(additions), 2))
        for start in range(0, len(additions), self.batch):
            part = additions[start : start + self.batch]
            with self.stream.adding(self._rows(part)):
                last = self.model(mx.array([tokens] * len(part)))[:, -1, :].astype(mx.float32)
                out[start : start + len(part)] = np.array((last - mx.logsumexp(last, axis=-1, keepdims=True))[:, ids])
        return out

    def loss(self, text: str, additions: list[Addition]) -> np.ndarray:
        mx = self._mx
        tokens = self.tokenizer.encode(text)
        given, coming = tokens[:-1], mx.array(tokens[1:])
        out = np.zeros(len(additions))
        for start in range(0, len(additions), self.batch):
            part = additions[start : start + self.batch]
            with self.stream.adding(self._rows(part)):
                logits = self.model(mx.array([given] * len(part))).astype(mx.float32)
                logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                out[start : start + len(part)] = np.array(-mx.take_along_axis(logp, mx.broadcast_to(coming[None, :, None], (len(part), len(given), 1)), axis=-1).mean(axis=(1, 2)))
        return out

    def spread(self, text: str, additions: list[Addition]) -> np.ndarray:
        mx = self._mx
        tokens = self._plain(text)
        out = np.zeros(len(additions))
        for start in range(0, len(additions), self.batch):
            part = additions[start : start + self.batch]
            with self.stream.adding(self._rows(part)):
                logits = self.model(mx.array([tokens] * len(part)))[:, 1:].astype(mx.float32)  # every position but the first
                out[start : start + len(part)] = np.array(_entropy(mx, logits).mean(axis=1))
        return out

    def spread_at(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        mx = self._mx
        tokens = self._plain(text)
        with self.stream.reading() as seen:
            logits = self.model(mx.array([tokens]))[0, 1:].astype(mx.float32)
            at = np.array(mx.stack([seen[layer][0, 1:].astype(mx.float32) for layer in range(self.depth)], axis=1))
            return at, np.array(_entropy(mx, logits))

    def _plain(self, text: str) -> list[int]:
        tokens = self.tokenizer.encode(text)
        if len(tokens) < 2:
            raise ValueError(f"{self.name}: {text!r} is {len(tokens)} positions, and the first is left out")
        return tokens

    def write(self, prompt: str, addition: Addition, length: int, until: str | None = None) -> str:
        from mlx_lm.models.cache import make_prompt_cache

        mx = self._mx
        cache, written = make_prompt_cache(self.model), []
        ends = set(getattr(self.tokenizer, "eos_token_ids", None) or ())
        with self.stream.adding(self._rows([addition])):  # added at every position, of the prompt and of what is written
            logits = self.model(mx.array([self.tokens(prompt)]), cache=cache)
            for _ in range(length):
                token = int(mx.argmax(logits[0, -1]).item())
                if token in ends:
                    break
                written.append(token)
                if until is not None and until in self.tokenizer.decode(written):
                    break
                logits = self.model(mx.array([[token]]), cache=cache)
        text = self.tokenizer.decode(written)
        return text if until is None else text.split(until)[0]

    def long(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def tokens(self, prompt: str) -> list[int]:
        """The prompt as the model gets it, ready for its next token."""
        if self.speaks == "raw":
            return self.tokenizer.encode(prompt)
        text = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False, **self._template)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def single(self, option: str) -> int:
        """The one token an option is. An option of several tokens could not be read off the next token."""
        ids = self.tokenizer.encode(option, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{self.name}: the option {option!r} is {len(ids)} tokens, and has to be one")
        return ids[0]

    def _rows(self, additions: list[Addition]) -> dict:
        """For each layer some addition names, a vector for each row: its own, or nothing."""
        mx = self._mx
        rows: dict[int, np.ndarray] = {}
        for row, addition in enumerate(additions):
            if addition is not None:
                layer, vector = addition
                rows.setdefault(layer, np.zeros((len(additions), 1, self.width), dtype=np.float32))[row, 0] = vector
        return {layer: mx.array(array) for layer, array in rows.items()}


def _entropy(mx, logits):
    """How spread each next token is over the vocabulary, in nats, from its logits."""
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return -(mx.exp(logp) * logp).sum(axis=-1)
