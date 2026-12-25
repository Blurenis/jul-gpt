"""Song-local training and evaluation windows for next-token language modeling."""

import hashlib
import heapq
import json
import random
import re
from array import array
from collections import OrderedDict
from pathlib import Path
from typing import Iterable, Iterator

import torch
from torch.nn import functional as F

from .model import GPT
from .tokenization import file_hash


def rows(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def fixed_probe(path: Path, limit: int, expected_sha: str) -> list:
    if file_hash(path) != expected_sha:
        raise ValueError(f"Split file differs from its manifest: {path.name}")
    selected = heapq.nsmallest(
        limit, rows(path), key=lambda row: hashlib.sha256(str(row["id"]).encode()).digest()
    )
    if not selected:
        raise ValueError(f"Empty validation split: {path.name}")
    return selected


class SongIndex:
    """Keep offsets in RAM; decode only sampled rows with a bounded token cache."""

    def __init__(self, path: Path, tokenizer, fraction: float, subset_seed: int, expected_sha: str,
                 *, prefix_probability: float = 0.0, prefix_seed: int = 55321):
        self.prefix_probability = prefix_probability
        self.prefix_rng = random.Random(prefix_seed) if prefix_probability else None
        self.file = path.open("rb")
        self.offsets = array("Q")
        self.cache = OrderedDict()
        self.tokenizer = tokenizer
        threshold = int(fraction * (1 << 64))
        digest = hashlib.sha256()
        try:
            offset = 0
            for line in self.file:
                digest.update(line)
                keep = True
                if fraction < 1:
                    row = json.loads(line)
                    key = f"{subset_seed}/{row['group']}".encode()
                    rank = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
                    keep = rank < threshold
                if keep:
                    self.offsets.append(offset)
                offset += len(line)
            if digest.hexdigest() != expected_sha:
                raise ValueError(f"Split file differs from its manifest: {path.name}")
            if not self.offsets:
                raise ValueError("No training songs were selected. Increase the training fraction.")
        except BaseException:
            self.file.close()
            raise

    def close(self):
        self.file.close()

    def song(self, index: int) -> list[int]:
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        self.file.seek(self.offsets[index])
        content = self.tokenizer.encode(json.loads(self.file.readline())["text"])
        ids = [self.tokenizer.bos_id, *content, self.tokenizer.eos_id]
        self.cache[index] = ids
        if len(self.cache) > 1024:
            self.cache.popitem(last=False)
        return ids

    def window(self, rng: random.Random, context: int) -> list[int]:
        song = self.song(rng.randrange(len(self.offsets)))
        # Sample a contiguous window. Short songs retain both boundaries.
        start = rng.randint(0, max(0, len(song) - context - 1))
        # Separate RNG preserves the original song/start draws for the paired comparison.
        if self.prefix_rng is not None and self.prefix_rng.random() < self.prefix_probability:
            start = 0
        return song[start:start + context + 1]


def line_cuts(text):
    """Eligible word-boundary cuts in a line, keeping at least two words as a tail."""
    for line in re.finditer(r"[^\r\n]+", text):
        words = list(re.finditer(r"\S+", line.group()))
        start = line.start() + words[0].start() if words else 0
        for n in range(3, min(8, len(words) - 2) + 1):
            # Leave the space after the last prompt word on the continuation side.
            yield start, line.start() + words[n - 1].end()


def line_example(text, cut, tokenizer, context, max_targets, *, stop_at_line=False):
    start, boundary = cut
    head = tokenizer.encode(text[start:boundary])
    if not head or len(head) >= context:
        return None
    if stop_at_line:
        end = re.search(r"[\r\n]", text[boundary:])
        tail_text = (text[boundary:boundary + end.start()] if end else text[boundary:]).rstrip()
        # Insert a real termination label only after the actual line end. Trimming
        # the training budget must never manufacture an early stop.
        tail = [*tokenizer.encode(tail_text), tokenizer.eos_id]
    else:
        tail = tokenizer.encode(text[boundary:boundary + 700])
    tail = tail[:min(context - len(head), max_targets)]
    if not tail:
        return None
    sequence = [tokenizer.bos_id, *head, *tail]
    return sequence[:-1], [-100] * len(head) + tail


class LineContinuationIndex(SongIndex):
    """Choose line prompts per song; never supervise prompt positions."""
    def __init__(self, path, tokenizer, fraction, subset_seed, expected_sha, *, stop_at_line=False):
        super().__init__(path, tokenizer, fraction, subset_seed, expected_sha)
        self.stop_at_line = stop_at_line
        self.line_songs = []
        try:
            for offset in self.offsets:
                self.file.seek(offset)
                text = json.loads(self.file.readline())["text"]
                if cuts := list(line_cuts(text)):
                    self.line_songs.append((text, cuts))
            if not self.line_songs:
                raise ValueError("No line continuations found in the selected songs.")
        except BaseException:
            self.close()
            raise

    def example(self, rng, context, max_targets):
        for _ in range(256):
            text, cuts = self.line_songs[rng.randrange(len(self.line_songs))]
            example = line_example(text, cuts[rng.randrange(len(cuts))], self.tokenizer, context, max_targets,
                                   stop_at_line=self.stop_at_line)
            if example is not None:
                return example
        raise ValueError("No line prompt fits this context.")


def padded_batch(examples: list, pad_id: int, device):
    """Right padding is masked in the labels and lies outside every valid causal prefix."""
    length = max(len(inputs) for inputs, _ in examples)
    inputs = [x + [pad_id] * (length - len(x)) for x, _ in examples]
    labels = [y + [-100] * (length - len(y)) for _, y in examples]
    return (torch.tensor(inputs, dtype=torch.long, device=device),
            torch.tensor(labels, dtype=torch.long, device=device))


def training_batches(index: SongIndex, rng: random.Random, context: int, batch_size: int,
                     accumulation: int):
    """Yield one update's worth of disjoint song examples with an exact token budget."""
    remaining = context * batch_size * accumulation
    examples = []
    while remaining:
        if isinstance(index, LineContinuationIndex):
            example = index.example(rng, context, remaining)
            targets = sum(x != -100 for x in example[1])
        else:
            song_window = index.window(rng, context)[:remaining + 1]
            example = (song_window[:-1], song_window[1:])
            targets = len(song_window) - 1
        examples.append(example)
        remaining -= targets
        if len(examples) == batch_size or not remaining:
            yield examples
            examples = []


def scoring_windows(ids: list[int], context: int):
    """Count each content token and EOS once, with half-window overlap after the first block."""
    first_unscored = 1
    while first_unscored < len(ids):
        stop = min(len(ids), first_unscored + (context if first_unscored == 1 else max(1, context // 2)))
        start = max(0, stop - context - 1)
        inputs = ids[start:stop - 1]
        labels = [-100] * (first_unscored - start - 1) + ids[first_unscored:stop]
        yield inputs, labels
        first_unscored = stop


@torch.inference_mode()
def score_songs(model: GPT, tokenizer, songs: Iterable[dict], batch_size: int = 8) -> list[dict]:
    """Sum held-out NLL in nats per song. Document boundaries and EOS are explicit."""
    if batch_size < 1:
        raise ValueError("Evaluation batch size must be positive.")
    model.eval()
    device = next(model.parameters()).device
    result, batch, owners = [], [], []

    def flush():
        inputs, labels = padded_batch(batch, tokenizer.pad_id, device)
        logits = model(inputs).float()
        losses = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none", ignore_index=-100)
        for owner, nll in zip(owners, losses.sum(dim=1).tolist()):
            result[owner]["nll"] += nll
        batch.clear()
        owners.clear()

    for row in songs:
        text = row["text"]
        content = tokenizer.encode(text)
        entry = {"id": row["id"], "tokens": len(content) + 1, "nll": 0.0,
                 "bytes": len(text.encode("utf-8")), "unk_tokens": content.count(tokenizer.unk_id)}
        owner = len(result)
        result.append(entry)
        ids = [tokenizer.bos_id, *content, tokenizer.eos_id]
        for example in scoring_windows(ids, model.config.context_length):
            batch.append(example)
            owners.append(owner)
            if len(batch) == batch_size:
                flush()
    if batch:
        flush()
    return result
