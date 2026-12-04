"""Song-weighted inference, corpus style descriptors and paired bootstrap intervals."""

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np


PROMPTS = (
    "Ce matin, la ville",
    "À la fenêtre, je vois",
    "Quand la nuit tombe",
    "Sur le chemin du retour",
)
WORD = re.compile(r"[^\W_]+(?:[’'-][^\W_]+)*", re.UNICODE)
SLANG = frozenset("wesh ouais meuf mec galère taf pote potes go gars kiffer fréro daron daronne".split())
PRONOUNS = frozenset("je tu il elle on nous vous ils elles moi toi lui eux".split())


def read_rows(path: Path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def verify_split(directory: Path, manifest: dict, split: str) -> None:
    digest = hashlib.sha256()
    with (directory / (split + ".jsonl")).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != manifest["splits"][split]["sha256"]:
        raise ValueError(f"{split} content differs from its manifest")


def words(text: str) -> list[str]:
    return WORD.findall(text.casefold().replace("’", "'"))


def grams(sequence, n: int):
    return zip(*(sequence[i:] for i in range(n)))


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def cosine(left: dict, right: dict) -> float:
    norm = math.sqrt(sum(x * x for x in left.values()) * sum(x * x for x in right.values()))
    return ratio(sum(value * right.get(key, 0) for key, value in left.items()), norm)


def js_divergence(left: Counter, right: Counter):
    """Jensen-Shannon divergence in bits. Undefined for an empty distribution."""
    lsum, rsum = sum(left.values()), sum(right.values())
    if not lsum or not rsum:
        return None
    result = 0.0
    for key in left.keys() | right.keys():
        p, q = left[key] / lsum, right[key] / rsum
        mix = (p + q) / 2
        result += (p * math.log2(p / mix) if p else 0) + (q * math.log2(q / mix) if q else 0)
    return max(0.0, result / 2)


def describe(texts: list[str]):
    vocab, bigrams, char3 = Counter(), Counter(), Counter()
    line_chars = nlines = repeats = rhymes = pairs = slang = pronouns = punct = char_count = 0
    linebreaks = 0
    for text in texts:
        tokens = words(text)
        vocab.update(tokens)
        bigrams.update(grams(tokens, 2))
        char3.update(text[i:i + 3] for i in range(len(text) - 2))
        slang += sum(t in SLANG for t in tokens)
        pronouns += sum(t in PRONOUNS for t in tokens)
        punct += sum(c in "!?.,…:;" for c in text)
        char_count += len(text)
        linebreaks += text.count("\n")
        previous_end = None
        seen_lines = set()
        for line in text.splitlines():
            canonical = " ".join(words(line))
            if not canonical:
                previous_end = None
                continue
            nlines += 1
            line_chars += len(line)
            repeats += canonical in seen_lines
            seen_lines.add(canonical)
            final_word = canonical.rsplit(" ", 1)[-1]
            ending = final_word[-2:] if len(final_word) >= 2 else None
            if previous_end and ending:
                pairs += 1
                rhymes += previous_end == ending
            previous_end = ending
    size = sum(vocab.values())
    props = dict(words=size, types=len(vocab), distinct_1=ratio(len(vocab), size),
                 distinct_2=ratio(len(bigrams), sum(bigrams.values())),
                 hapax_type_fraction=ratio(sum(c == 1 for c in vocab.values()), len(vocab)),
                 mean_line_characters=ratio(line_chars, nlines), nonempty_lines=nlines,
                 repeated_line_fraction=ratio(repeats, nlines), slang_per_100_words=100 * ratio(slang, size),
                 pronouns_per_100_words=100 * ratio(pronouns, size),
                 punctuation_per_100_chars=100 * ratio(punct, char_count),
                 newlines_per_100_chars=100 * ratio(linebreaks, char_count),
                 rhyme_suffix_pairs=pairs, rhyme_suffix_rate=ratio(rhymes, pairs) if pairs else None)
    return props, vocab, char3


def fit_idf(train_texts: Iterable[str]) -> dict:
    doc_freq = Counter()
    documents = 0
    for text in train_texts:
        doc_freq.update(set(words(text)))
        documents += 1
    return {term: math.log((1 + documents) / (1 + df)) + 1 for term, df in doc_freq.items()}


def tfidf_centroid(texts: list[str], idf: dict) -> Counter:
    centroid = Counter()
    for text in texts:
        vec = {t: (1 + math.log(tf)) * idf[t] for t, tf in Counter(words(text)).items() if t in idf}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm:
            centroid.update({t: v / norm for t, v in vec.items()})
    return centroid


def style_scores(generated: list[str], heldout: list[str], idf: dict) -> dict:
    gen, gw, gc = describe(generated)
    ref, rw, rc = describe(heldout)
    return dict(generated=gen, reference=ref, word_js_bits=js_divergence(gw, rw),
                char3_js_bits=js_divergence(gc, rc),
                tfidf_centroid_cosine=cosine(tfidf_centroid(generated, idf), tfidf_centroid(heldout, idf)))


def summarize_lm(rows: list[dict], lossless: bool) -> dict:
    if not rows or len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("evaluation requires a nonempty split of unique song IDs")
    nll, tokens, nbytes = (sum(r[key] for r in rows) for key in ("nll", "tokens", "bytes"))
    if tokens <= 0 or nbytes <= 0:
        raise ValueError("cannot score an empty corpus")
    return dict(songs=len(rows), nll_nats=nll, tokens=tokens, utf8_bytes=nbytes,
                token_cross_entropy=nll / tokens, token_perplexity=math.exp(min(nll / tokens, 709)),
                bits_per_byte=nll / nbytes / math.log(2) if lossless else None,
                lossless=lossless, unk_tokens=sum(r["unk_tokens"] for r in rows))


def paired_uncertainty(left: list[list[dict]], right: list[list[dict]], draws: int, seed: int) -> dict:
    """Resample identical song indices across both models and all paired training seeds."""
    if draws < 2 or not left or len(left) != len(right):
        raise ValueError("paired runs and at least two draws required")
    reference = {r["id"]: r["bytes"] for r in left[0]}
    ids = sorted(reference)
    if not ids:
        raise ValueError("empty test set")
    diff = np.zeros(len(ids))
    for a, b in zip(left, right):
        for run in (a, b):
            if len(run) != len(ids) or {r["id"]: r["bytes"] for r in run} != reference:
                raise ValueError("held-out song IDs or byte counts differ")
        d = {r["id"]: r["nll"] for r in b}
        c = {r["id"]: r["nll"] for r in a}
        diff += np.array([d[k] - c[k] for k in ids])
    diff /= len(left) * math.log(2)
    sizes = np.array([reference[k] for k in ids])
    rng = np.random.default_rng(seed)
    estimates = []
    for start in range(0, draws, 128):
        indices = rng.integers(len(ids), size=(min(128, draws - start), len(ids)))
        estimates.extend(diff[indices].sum(axis=1) / sizes[indices].sum(axis=1))
    low, high = map(float, np.quantile(estimates, [0.025, 0.975]))
    return dict(delta_bpb=float(diff.sum() / sizes.sum()), ci95_low=low, ci95_high=high,
                draws=draws, bootstrap_seed=seed, paired_seeds=len(left), songs=len(ids))
