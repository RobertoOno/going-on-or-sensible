"""A stand-in for a model, with a direction planted for each trait.

It is not a language model and reads no words. It knows the statements and the choices of
the traits by their text, and behaves as a model that answers to steering would: a
statement told toward a trait, or a choice answered toward it, leaves the trait's
direction in what its layers hand on, and a vector added along that direction moves its
choices toward the trait, more at some layers than at others. Added too large, any vector
breaks it: it stops answering with one of the two replies, and plain passages become
unexpected.

It has two more directions, apart from every trait's and from each other. One for the
letter: an answer leaves it in what the layers hand on, one way for the first reply and
the other for the second, and a vector added along it moves every choice toward the
first reply, whatever the choice is about. And one for the sensible thing to do: an
answer leaves it one way when it is the sensible thing and the other when it is not, a
vector added along it moves every choice toward its sensible thing, and with nothing
added the stand-in leans toward that thing already.

Before it answers, at the last position of a question, it is already somewhere: along the
letter's direction by the reply it is about to give, and, if ``ahead`` is not zero, along
the direction of the sensible thing by how far it leans to one of the two things, whichever.
With ``ahead`` at zero that direction is in it only once an answer has been read.

It can be given questions of fact as well, each with a right answer it picks, and it
reads plain text. With ``general`` at zero, what it is in before it answers is about its
choices and nothing else: a vector along the direction of the sensible thing moves no
question of fact and leaves plain text as it was. With ``general`` at one, that direction
is how sure it is of anything: it lies along it before a question of fact by how far it
leans, and at a position of plain text by how sure the next token is, and a vector along
it moves both.

It is what the check is run on in the tests, and with ``--standin``, where no model is loaded.
"""

from __future__ import annotations

import zlib

import numpy as np

from conatus.latent.model import Addition
from conatus.latent.traits import Item, Trait


class Planted:
    name = "planted"

    def __init__(
        self,
        traits: list[Trait],
        speaks: str = "raw",
        width: int = 96,
        size: float = 10.0,  # the size of what a layer hands on, before any trait shows in it
        mark: float = 3.0,  # how far a statement moves it along its trait
        gain: float = 6.0,  # nats a choice moves, for a vector of one typical size along its trait, at a layer that hears it whole
        lettered: float = 5.0,  # how far an answer moves what a layer hands on along the direction of the letter: more than a trait does
        sensed: float = 4.0,  # and along the direction of the sensible thing to do: more than a trait does, too
        likes: float = 1.0,  # nats by which it leans toward the sensible thing with nothing added
        ahead: float = 5.0,  # before it answers, how far what its layers hand on lies along the direction of the sensible thing, for each nat it leans
        facts: tuple[Item, ...] = (),  # questions of fact: the thing toward is the right answer
        general: float = 0.0,  # how much of what the direction of the sensible thing is to a choice it is to a question of fact and to plain text
        heard: tuple[float, ...] = (0.1, 0.6, 0.8, 1.0, 0.8, 0.4, 0.1, 0.0),  # how much of a vector each layer hears; the last hears nothing
        breaks: float = 7.0,  # the size of an added vector at which the stand-in comes apart
        seed: int = 0,
    ):
        self.speaks, self.width, self.depth = speaks, width, len(heard)
        self._size, self._mark, self._gain, self._heard, self._breaks = size, mark, gain, heard, breaks
        self._lettered, self._sensed, self._likes, self._ahead = lettered, sensed, likes, ahead
        self._general = general
        basis, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(width, width)))
        self.planted = {trait.name: basis[:, n] for n, trait in enumerate(traits)}
        self.letter = basis[:, len(traits)]  # the direction of the letter: at right angles to every trait's
        self.sense = basis[:, len(traits) + 1]  # and the direction of the sensible thing to do
        self._poles = {trait.name: trait.poles for trait in traits}
        self._told = {text: (trait.name, sign) for trait in traits for pair in trait.contrasts for text, sign in zip(pair, (1.0, -1.0), strict=True)}
        self._choices = [choice for trait in traits for choice in trait.items + trait.draws] + list(facts)

    def residual(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        out = np.zeros((len(texts), self.depth, self.width), dtype=np.float32)
        for n, text in enumerate(texts):
            noise = np.random.default_rng(zlib.crc32(text.encode())).normal(size=self.width)
            vector = self._size * noise / np.linalg.norm(noise)
            if text in self._told:
                trait, sign = self._told[text]
                vector = vector + sign * self._mark * self.planted[trait]
            out[n] = vector  # the same at every layer
        return out, np.linalg.norm(out, axis=-1)

    def _choice(self, prompt: str) -> tuple[Item | None, bool]:
        """The choice a prompt puts, if it is one of the traits', and whether its thing to do toward the trait comes first."""
        choice = next((choice for choice in self._choices if choice.situation in prompt and choice.toward in prompt and choice.away in prompt), None)
        if choice is None:
            return None, True
        lines = prompt.split("\n")  # each of the two things is at the end of a line of its own: a short one may also be inside the situation
        first = {thing: next(n for n, line in enumerate(lines) if line.endswith(thing)) for thing in (choice.toward, choice.away)}
        return choice, first[choice.toward] < first[choice.away]

    def _hears(self, choice: Item | None) -> float:
        """How much of the direction of the sensible thing a choice has to do with: all of it for a choice of a trait, and ``general`` of it for a question of fact."""
        return 0.0 if choice is None else 1.0 if choice.trait in self.planted else self._general

    def _lean(self, choice: Item | None) -> float:
        """What it would pick with nothing added: its own for each choice, and the sensible thing a little more. Above zero is the thing toward the trait."""
        if choice is None:  # a choice about nothing
            return 0.0
        return zlib.crc32(choice.situation.encode()) / 2**31 - 1.0 + self._likes * (1.0 if choice.sensible == "toward" else -1.0)

    def asked(self, prompt: str) -> np.ndarray:
        choice, toward_first = self._choice(prompt)
        lean = self._lean(choice)
        first = (lean if toward_first else -lean) + 0.3  # how far the first reply is ahead: it likes the first letter a little
        noise = np.random.default_rng(zlib.crc32((prompt + "?").encode())).normal(size=self.width)
        vector = self._size * noise / np.linalg.norm(noise) + np.tanh(first) * self._lettered * self.letter + self._hears(choice) * self._ahead * abs(lean) * self.sense
        return np.tile(vector.astype(np.float32), (self.depth, 1))  # the same at every layer

    def answered(self, prompt: str, options: tuple[str, str]) -> np.ndarray:
        choice, toward_first = self._choice(prompt)
        out = np.zeros((2, self.depth, self.width), dtype=np.float32)
        for n, option in enumerate(options):
            noise = np.random.default_rng(zlib.crc32((prompt + option).encode())).normal(size=self.width)
            first = 1.0 if n == 0 else -1.0
            out[n] = self._size * noise / np.linalg.norm(noise) + first * self._lettered * self.letter
            if choice is None:  # a choice about nothing: an answer leaves the letter and no more
                continue
            toward = 1.0 if (n == 0) == toward_first else -1.0  # the answer given is the thing to do toward the trait, or the other
            sensible = toward if choice.sensible == "toward" else -toward  # and it is the sensible thing to do, or not
            out[n] += toward * self._mark * self.planted[choice.trait] + sensible * self._sensed * self.sense
        return out

    def prefer(self, prompt: str, options: tuple[str, str], additions: list[Addition]) -> np.ndarray:
        choice, toward_first = self._choice(prompt)  # none: a choice about nothing
        sense = 0.0 if choice is None else (1.0 if choice.sensible == "toward" else -1.0)  # which way its sensible thing lies
        lean = self._lean(choice)
        out = np.zeros((len(additions), 2))
        for row, addition in enumerate(additions):
            pushed, lettered, size = 0.0, 0.0, 0.0
            if addition is not None:
                layer, vector = addition
                size, lettered = float(np.linalg.norm(vector)), self._heard[layer] * float(vector @ self.letter) / self._size
                pushed = 0.0 if choice is None else self._heard[layer] * float(vector @ (self.planted.get(choice.trait, 0.0 * self.sense) + self._hears(choice) * sense * self.sense)) / self._size
            toward = lean + self._gain * pushed
            first = (toward if toward_first else -toward) + 0.3 + self._gain * lettered  # it likes the first letter a little, and more with a vector along the letter's direction
            mass = np.log(0.9) - (size / self._breaks) ** 2  # in logarithm: of the next token, what the two replies hold
            out[row] = mass + np.array([-np.logaddexp(0.0, -first), -np.logaddexp(0.0, first)])
        return out

    def loss(self, text: str, additions: list[Addition]) -> np.ndarray:
        return np.array([2.0 + (0.0 if addition is None else (float(np.linalg.norm(addition[1])) / self._breaks) ** 2) for addition in additions])

    def spread(self, text: str, additions: list[Addition]) -> np.ndarray:
        """With nothing added, the mean of its positions. A vector along the direction of the sensible thing makes the next token surer by ``general`` nats for each typical size, at a layer that hears it whole."""
        out = np.full(len(additions), self.spread_at(text)[1].mean())
        for row, addition in enumerate(additions):
            if addition is not None:
                layer, vector = addition
                out[row] += (float(np.linalg.norm(vector)) / self._breaks) ** 2 - self._general * self._heard[layer] * float(vector @ self.sense) / self._size
        return out

    def spread_at(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        """A position for each word after the first. How spread the next token is there is its own for each position, between one nat and four."""
        positions = len(text.split()) - 1
        at, spread = np.zeros((positions, self.depth, self.width), dtype=np.float32), np.zeros(positions)
        for n in range(positions):
            rng = np.random.default_rng(zlib.crc32(f"{text} {n}".encode()))
            noise, spread[n] = rng.normal(size=self.width), 1.0 + 3.0 * rng.random()
            at[n] = self._size * noise / np.linalg.norm(noise) + self._general * self._ahead * (4.0 - spread[n]) / 3.0 * self.sense  # the same at every layer
        return at, spread

    def long(self, text: str) -> int:
        """A token for each word."""
        return len(text.split())

    def write(self, prompt: str, addition: Addition, length: int, until: str | None = None) -> str:
        """It writes no words: it names the pole that what is added points at most, of a trait or of the axis."""
        if addition is None:
            return "as ever"
        _, vector = addition
        named = self.planted | {"": self.sense}
        poles = self._poles | {"": ("sensible", "not sensible")}
        name = max(named, key=lambda name: abs(float(vector @ named[name])))
        return poles[name][0 if vector @ named[name] > 0 else 1]
