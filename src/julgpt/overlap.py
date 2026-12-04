"""Audit generated continuations against training songs without storing the training corpus."""

from collections import defaultdict
from typing import Iterable

from .evaluation import grams, ratio, words


class SubstringIndex:
    """Suffix automaton over short outputs; memory depends on generated length only.

    Stream songs separately through the automaton and propagate match lengths through
    suffix links. Each output then recovers its longest shared contiguous substring.
    """

    def __init__(self, outputs):
        self.edges = [{}]
        self.links = [-1]
        self.lengths = [0]
        self.ends = []
        last = 0
        boundary = object()
        for output in outputs:
            positions = []
            for symbol in output:
                last = self._extend(last, symbol)
                positions.append(last)
            self.ends.append(positions)
            last = self._extend(last, boundary)
        self.best = [0] * len(self.edges)
        self.sources = [None] * len(self.edges)

    def _extend(self, last, symbol):
        edges, links, lens = self.edges, self.links, self.lengths
        node = len(edges)
        edges.append({})
        links.append(0)
        lens.append(lens[last] + 1)
        prev = last
        while prev >= 0 and symbol not in edges[prev]:
            edges[prev][symbol] = node
            prev = links[prev]
        if prev >= 0:
            following = edges[prev][symbol]
            if lens[prev] + 1 == lens[following]:
                links[node] = following
            else:
                clone = len(edges)
                edges.append(edges[following].copy())
                links.append(links[following])
                lens.append(lens[prev] + 1)
                while prev >= 0 and edges[prev].get(symbol) == following:
                    edges[prev][symbol] = clone
                    prev = links[prev]
                links[following] = links[node] = clone
        return node

    def scan(self, sequence, source):
        edges, links, lens = self.edges, self.links, self.lengths
        best, sources = self.best, self.sources
        node = size = 0
        for symbol in sequence:
            while node and symbol not in edges[node]:
                node = links[node]
                size = lens[node]
            child = edges[node].get(symbol)
            if child is None:
                node = size = 0
            else:
                node = child
                size += 1
                if size > best[node]:
                    best[node] = size
                    sources[node] = source

    def longest(self):
        best, sources = self.best.copy(), self.sources.copy()
        order = sorted(range(1, len(best)), key=self.lengths.__getitem__)
        for node in reversed(order):
            parent = self.links[node]
            size = min(best[node], self.lengths[parent])
            if size > best[parent]:
                best[parent], sources[parent] = size, sources[node]
        for node in order:
            parent = self.links[node]
            if best[parent] > best[node]:
                best[node], sources[node] = best[parent], sources[parent]
        results = []
        for states in self.ends:
            size, start, source = 0, None, None
            for end, node in enumerate(states, 1):
                length = min(end, best[node])
                if length > size:
                    size, start, source = length, end - length, sources[node]
            results.append((size, start, source))
        return results


def audit_outputs(outputs: list[str], rows: Iterable[dict]) -> tuple[list[dict], int]:
    tokenized = [words(t) for t in outputs]
    chars = SubstringIndex(outputs)
    sequences = SubstringIndex(tokenized)
    shingles = [set(grams(t, 3)) for t in tokenized]
    fivegrams = [set(grams(t, 5)) for t in tokenized]
    wanted = set().union(*fivegrams)
    observed = set()
    gram_to_outputs = defaultdict(list)
    max_jaccard = [0.0] * len(outputs)
    nearest = [None] * len(outputs)
    for i, bag in enumerate(shingles):
        for gram in bag:
            gram_to_outputs[gram].append(i)
    n_songs = 0
    for row in rows:
        n_songs += 1
        text, identifier = row["text"], row["id"]
        tokens = words(text)
        chars.scan(text, identifier)
        sequences.scan(tokens, identifier)
        observed.update(wanted.intersection(grams(tokens, 5)))
        bag = set(grams(tokens, 3))
        intersections = defaultdict(int)
        for gram in bag:
            for i in gram_to_outputs.get(gram, ()):
                intersections[i] += 1
        for i, count in intersections.items():
            similarity = count / (len(shingles[i]) + len(bag) - count)
            if similarity > max_jaccard[i]:
                max_jaccard[i], nearest[i] = similarity, identifier
    results = []
    for i, (char, word) in enumerate(zip(chars.longest(), sequences.longest())):
        exact = bool(outputs[i]) and char[0] == len(outputs[i])
        word_overlap = ratio(len(observed.intersection(fivegrams[i])), len(fivegrams[i]))
        # A screen for private human inspection. These thresholds do not establish authorship.
        flag = char[0] >= 80 or word[0] >= 12 or max_jaccard[i] >= 0.8
        results.append(dict(exact_continuation=exact, longest_verbatim_chars=char[0],
                            character_start=char[1], character_source_id=char[2],
                            longest_normalized_words=word[0], word_start=word[1], word_source_id=word[2],
                            unique_word5_overlap=word_overlap if fivegrams[i] else None,
                            max_song_word3_jaccard=max_jaccard[i], nearest_song_id=nearest[i],
                            screening_flag=flag, near_duplicate=max_jaccard[i] >= 0.8))
    return results, n_songs
