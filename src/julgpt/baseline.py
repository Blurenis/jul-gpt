"""Interpolated character n-grams with a proper distribution over Unicode text."""

import gzip
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

# These surrogate code points cannot occur in valid UTF-8 input.
BOS, EOS = "\ud800", "\ud801"
SCALARS = 0x110000 - 0x800


class CharacterNGram:
    """Interpolate each observed context with its suffix using strength pseudo-counts."""

    def __init__(self, order: int = 5, strength: float = 5.0):
        if order < 1 or strength <= 0 or not math.isfinite(strength):
            raise ValueError("order and smoothing strength must be positive")
        self.order = order
        self.strength = strength
        self.counts = defaultdict(Counter)
        self.totals = Counter()
        self.metadata = {}

    def fit(self, texts: Iterable[str]) -> "CharacterNGram":
        started = time.perf_counter()
        for text in texts:
            text.encode("utf-8", errors="strict")
            history = BOS * (self.order - 1)
            for char in text + EOS:
                context = history
                while True:
                    self.counts[context][char] += 1
                    if not context:
                        break
                    context = context[1:]
                history = (history + char)[1:]
        self.totals = Counter({h: sum(count.values()) for h, count in self.counts.items()})
        if not self.totals[""]:
            raise ValueError("empty training set")
        self.metadata.update(training_seconds=time.perf_counter() - started,
                             training_tokens=self.totals[""], observed_contexts=len(self.counts))
        return self

    def probability(self, char: str, history: str = "") -> float:
        """Probability of the next scalar or EOS, including globally unseen scalars."""
        prob = 1 / (SCALARS + 1)
        for length in range(min(len(history), self.order - 1) + 1):
            context = history[-length:] if length else ""
            counts = self.counts.get(context)
            if counts is None:
                break
            prob = (counts.get(char, 0) + self.strength * prob) / (self.totals[context] + self.strength)
        return prob

    def score_song(self, song: dict) -> dict:
        text = song["text"]
        history = BOS * (self.order - 1)
        nll = 0.0
        for char in text + EOS:
            nll -= math.log(self.probability(char, history))
            history = (history + char)[1:]
        return dict(id=song["id"], nll=nll, tokens=len(text) + 1,
                    bytes=len(text.encode("utf-8")), unk_tokens=0)

    def generate(self, prompt: str, *, seed: int = 0, max_new_tokens: int = 120,
                 temperature: float = 1, top_k: int = 0, top_p: float = 1,
                 repetition_penalty: float = 1, greedy: bool = False) -> str:
        """Sample within observed symbols plus one equal-weight tail of unseen scalars."""
        if temperature <= 0 or not 0 < top_p <= 1 or top_k < 0 or repetition_penalty < 1 or max_new_tokens < 0:
            raise ValueError("invalid decoding settings")
        rng = random.Random(seed)
        seen = set(prompt)
        alphabet = sorted(set(self.counts[""]) | seen)
        excluded = set(alphabet)
        unseen = SCALARS + 1 - len(excluded)  # includes EOS in the explicit alphabet
        history = BOS * (self.order - 1) + prompt
        result = []
        for _ in range(max_new_tokens):
            # The dummy surrogate receives the same mass as each unseen Unicode scalar.
            logits = [(math.log(self.probability(c, history)) * (repetition_penalty if c in seen else 1), c, 1)
                      for c in alphabet]
            if unseen:
                logits.append((math.log(self.probability(BOS, history)), BOS, unseen))
            logits.sort(key=lambda item: -item[0])
            ceiling = 1 if greedy else top_k or (SCALARS + 1)
            weighted = []
            peak = logits[0][0]
            for logit, symbol, multiplicity in logits:
                size = min(multiplicity, ceiling)
                weight = math.exp((logit - peak) / temperature)
                if weight and size:
                    weighted.append((symbol, weight, size))
                ceiling -= size
                if ceiling == 0:
                    break
            cutoff = top_p * sum(weight * n for _, weight, n in weighted)
            candidates, weights = [], []
            for symbol, weight, n in weighted:
                kept = n if cutoff >= n * weight else max(1, math.ceil(cutoff / weight))
                candidates.append(symbol)
                weights.append(kept * weight)
                cutoff -= kept * weight
                if cutoff <= 0:
                    break
            char = candidates[0] if greedy else rng.choices(candidates, weights=weights)[0]
            if char == EOS:
                break
            if char == BOS:
                while True:
                    scalar = rng.randrange(SCALARS)
                    char = chr(scalar if scalar < 0xD800 else scalar + 0x800)
                    if char not in excluded:
                        break
                excluded.add(char)
                alphabet.append(char)
                unseen -= 1
            seen.add(char)
            result.append(char)
            history = (history + char)[-(self.order - 1):] if self.order > 1 else ""
        return "".join(result)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        with gzip.open(temporary, "wt", encoding="ascii") as stream:
            json.dump(dict(format=1, order=self.order, strength=self.strength, counts=self.counts,
                           metadata=self.metadata), stream, separators=(",", ":"), ensure_ascii=True)
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path) -> "CharacterNGram":
        with gzip.open(path, "rt", encoding="ascii") as stream:
            record = json.load(stream)
        if record["format"] != 1:
            raise ValueError("unknown baseline format")
        model = cls(record["order"], record["strength"])
        model.counts.update({context: Counter(counts) for context, counts in record["counts"].items()})
        model.totals.update({context: sum(counts.values()) for context, counts in model.counts.items()})
        model.metadata = record["metadata"]
        return model
