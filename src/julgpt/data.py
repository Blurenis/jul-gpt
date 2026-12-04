"""Stream the Genius CSV; group songs before assigning any learning roles."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import sqlite3
import tempfile
import unicodedata
import zipfile
import zlib
from collections import Counter, defaultdict
from contextlib import contextmanager, ExitStack
from functools import lru_cache
from pathlib import Path

import numpy as np


SPLITS = ("target_train", "target_val", "target_test", "broad_train", "broad_val")
REQUIRED = {"id", "artist", "title", "tag", "language", "lyrics"}
WORDS = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
SECTION = re.compile(
    r"(?im)^[ \t]*\[(?:[^\]\n]*\b(?:couplet|refrain|intro|outro|pont|bridge|chorus|verse|"
    r"pré-refrain|interlude|break|hook|instrumental|sample|paroles)\b)[^\]\n]*\][ \t]*$"
)
VERSION = re.compile(
    r"\s*(?:[\[(][^\])]*(?:remix|version|live|acousti\w*|radio edit|freestyle version|"
    r"remaster\w*|feat\.?|featuring|ft\.?|bonus track|extrait|snippet|démo|demo)\b[^\])]*[\])]"
    r"|[-–—]\s*(?:live|remix|remaster\w*|radio edit|acoustic|version longue|version courte)\b.*)$",
    re.I,
)
TARGET_ALIAS = {"jul", "jul (fra)", "jul (fr)"}
TARGET_MENTION = re.compile(r"(?<!\w)jul(?!\w)", re.I)
TRANSLATION = re.compile(r"traduction fran[çc]aise|french translation|genius (?:france|traductions)|"
                         r"english translation|romanized", re.I)
POLICY = {"version": 1, "target": "jul", "language": "fr", "tag": "rap", "min_words": 6,
          "shingle_words": 5, "near_jaccard": 0.8, "target_containment": 0.85,
          "containment_min_unique_shingles": 30, "target_split": [0.8, 0.1, 0.1],
          "broad_split": [0.9, 0.1]}


def key(text: str) -> str:
    """Canonical spelling for metadata comparison only."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().replace("’", "'").split())


def canonical_title(title: str) -> str:
    value = key(title)
    while True:
        simplified = VERSION.sub("", value).strip()
        if simplified == value:
            return " ".join(WORDS.findall(simplified))
        value = simplified


def clean_lyrics(text: str) -> str:
    """Keep lexical spelling, punctuation, repeated lines and stanza boundaries."""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = SECTION.sub("", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n(?:[ \t]*\n){2,}", "\n\n", text).strip()


def is_missing(value: str | None) -> bool:
    return not value or (len(value) <= 5 and value.strip().casefold() in {"", "nan", "null", "none", "n/a"})


def role(artist: str, features: str, title: str, text: str) -> str:
    if key(artist) in TARGET_ALIAS:
        return "target"
    credits = " ".join(re.findall(r"(?m)^\s*\[([^\]\n]+)\]\s*$", text))
    if TARGET_MENTION.search(" ".join((artist, features, title, credits))):
        return "quarantine"
    return "broad"


@lru_cache(maxsize=131072)
def _word_hash(word: str) -> int:
    return zlib.crc32(word.encode("utf-8"))


def shingle_ids(words: list[str]) -> np.ndarray:
    """Stable 64-bit hashes of consecutive five-word shingles for candidate retrieval."""
    n = min(len(words), POLICY["shingle_words"])
    ids = np.fromiter((_word_hash(w) for w in words), dtype=np.uint64, count=len(words))
    width = len(words) - n + 1
    hashes = np.zeros(width, dtype=np.uint64)
    for i in range(n):
        hashes = hashes * np.uint64(0x9E3779B185EBCA87) + ids[i:i+width]
    return np.unique(hashes).astype("<u8", copy=False)


@contextmanager
def open_csv(path: Path):
    with ExitStack() as stack:
        if path.suffix.casefold() == ".zip":
            archive = stack.enter_context(zipfile.ZipFile(path))
            names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if len(names) != 1:
                raise ValueError(f"Expected one CSV in archive, found {len(names)}")
            source = stack.enter_context(archive.open(names[0]))
        else:
            source = stack.enter_context(path.open("rb"))
        yield stack.enter_context(io.TextIOWrapper(source, encoding="utf-8-sig", newline=""))


def _stage(path: Path, db: sqlite3.Connection) -> tuple[list, Counter, Counter]:
    csv.field_size_limit(128 * 1024**2)
    db.execute("""CREATE TABLE song(id TEXT, artist TEXT, title TEXT, text TEXT, role TEXT,
                titlekey TEXT, normalized TEXT, exact TEXT, shingles BLOB)""")
    counts, missing = Counter(), Counter()
    with open_csv(path) as source:
        rows = csv.reader(source)
        header = next(rows, [])
        if len(set(header)) != len(header) or not REQUIRED <= set(header):
            raise ValueError(f"Missing or ambiguous source columns: {header}")
        pos = {k: i for i, k in enumerate(header)}
        counts["rows"] = 0
        missing_array = [0] * len(header)
        for row in rows:
            counts["rows"] += 1
            if len(row) != len(header):
                counts["malformed_row"] += 1
                continue
            for i, v in enumerate(row):
                if not v or (len(v) <= 5 and is_missing(v)):
                    missing_array[i] += 1
            if row[pos["tag"]].strip().lower() != "rap":
                continue
            counts["rap"] += 1
            if row[pos["language"]].strip().lower() != "fr":
                continue
            counts["french_rap"] += 1
            if any(k in pos and not is_missing(row[pos[k]]) and key(row[pos[k]]) != "fr"
                   for k in ("language_cld3", "language_ft")):
                counts["contradictory_language"] += 1
                continue
            if any(is_missing(row[pos[k]]) for k in ("id", "artist", "title", "lyrics")):
                counts["missing_required"] += 1
                continue
            song_id, artist, title, raw = (row[pos[k]] for k in ("id", "artist", "title", "lyrics"))
            if key(artist) in TARGET_ALIAS:
                counts["target_lead_before_quality_filters"] += 1
            if TRANSLATION.search(artist + " " + title):
                counts["translation_or_annotation"] += 1
                continue
            if "\ufffd" in raw or any(c in raw for c in ("\x00", "\x01", "\x02", "\x03")):
                counts["invalid_text"] += 1
                continue
            text = clean_lyrics(raw)
            words = WORDS.findall(text.casefold().replace("’", "'"))
            if len(words) < POLICY["min_words"]:
                counts["too_short"] += 1
                continue
            if "<html" in text.casefold() or re.search(r"(?i)\b(?:https?://|www\.)\S+", text):
                counts["markup_or_url"] += 1
                continue
            features = row[pos["features"]] if "features" in pos else ""
            kind = role(artist, features, title, raw)
            counts["eligible_" + kind] += 1
            normalized = hashlib.sha256(" ".join(words).encode()).hexdigest()
            exact = hashlib.sha256(text.encode()).hexdigest()
            db.execute("INSERT INTO song VALUES (?,?,?,?,?,?,?,?,?)", (
                song_id.strip(), artist.strip(), title.strip(), text, kind, canonical_title(title),
                normalized, exact, shingle_ids(words).tobytes()))
        missing = Counter(dict(zip(header, missing_array)))
    db.commit()
    return header, counts, missing


class Components:
    """Union-find with path compression, using compact integer row indices."""
    def __init__(self, count: int):
        self.parents = list(range(count))

    def root(self, i: int) -> int:
        while self.parents[i] != i:
            self.parents[i] = self.parents[self.parents[i]]
            i = self.parents[i]
        return i

    def join(self, a: int, b: int) -> bool:
        a, b = self.root(a), self.root(b)
        if a == b:
            return False
        self.parents[max(a, b)] = min(a, b)
        return True


def _groups(db: sqlite3.Connection, counts: Counter):
    """Link full-corpus variants, then check containment against every target."""
    meta = list(db.execute("SELECT id,artist,title,role,titlekey,normalized,exact,length(text) FROM song ORDER BY rowid"))
    comps = Components(len(meta))
    identity, normalized, exact, titles = {}, {}, {}, {}
    for i, (song_id, artist, title, kind, base, norm, digest, _) in enumerate(meta):
        for seen, value, reason in ((identity, song_id, "id"), (exact, digest, "exact"),
                                    (normalized, norm, "normalized")):
            prior = seen.setdefault(value, i)
            if prior != i:
                counts[reason + "_duplicate_records"] += 1
                comps.join(i, prior)
        if base:
            prior = titles.setdefault(("jul" if kind == "target" else key(artist), base), i)
            if comps.join(i, prior):
                counts["title_links"] += 1
    # Rank by approximate global document frequency, then by hash. A lossy bucket
    # count changes only the common order, never the prefix-intersection guarantee.
    buckets = np.zeros(2**20, dtype=np.int64)
    mask = np.uint64(len(buckets) - 1)
    signatures = []
    for (blob,) in db.execute("SELECT shingles FROM song ORDER BY rowid"):
        sig = np.frombuffer(blob, dtype="<u8")
        signatures.append(sig)
        np.add.at(buckets, (sig & mask).astype(np.intp), 1)
    index = defaultdict(list)
    target_index = defaultdict(list)
    min_containment = POLICY["containment_min_unique_shingles"]
    for i, sig in enumerate(signatures):
        if meta[i][3] == "target" and len(sig) >= min_containment:
            for value in sig.tolist():
                target_index[value].append(i)
    for i, sig in enumerate(signatures):
        freq = buckets[(sig & mask).astype(np.intp)]
        # sig is already sorted by hash. Stable sorting makes the total order global.
        n = len(sig)
        prefix_n = n - (4*n + 4)//5 + 1
        chosen = np.argsort(freq, kind="stable")[:prefix_n]
        prefix = sig[chosen[freq[chosen] > 1]].tolist()
        candidates = set()
        for term in prefix:
            before = index[term]
            candidates.update(before)
            before.append(i)
        for j in candidates:
            m = len(signatures[j])
            if 5 * min(n, m) < 4 * max(n, m) or comps.root(i) == comps.root(j):
                continue
            overlap = len(np.intersect1d(sig, signatures[j], assume_unique=True))
            if 5 * overlap >= 4 * (n + m - overlap):
                comps.join(i, j)
                counts["shingle_jaccard_links"] += 1
        if n >= min_containment:
            hit = Counter(j for v in sig.tolist() for j in target_index.get(v, ()))
            for j, overlap in hit.items():
                if 100 * overlap >= 85 * min(n, len(signatures[j])) and comps.join(i, j):
                    counts["target_containment_links"] += 1
    groups = defaultdict(list)
    for i in range(len(meta)):
        groups[comps.root(i)].append(i)
    return meta, list(groups.values())


def _allocate(pairs: list, seed: int, target: bool) -> dict:
    """Seeded ranking gives exact group counts with at least one per held-out role."""
    def rank(pair):
        return hashlib.sha256(f"{seed}/{pair[0]}".encode()).digest()
    ranked = sorted(pairs, key=rank)
    n = len(ranked)
    heldout = max(1, math.floor(0.1 * n + 0.5)) if n >= (3 if target else 2) else 0
    alloc = {}
    for i, (group, _) in enumerate(ranked):
        if target:
            split = "target_test" if i < heldout else "target_val" if i < heldout*2 else "target_train"
        else:
            split = "broad_val" if i < heldout else "broad_train"
        alloc[group] = split
    return alloc


def _write(db, groups, meta, dest: Path, seed: int, counts: Counter) -> dict:
    keep = {"target": [], "broad": []}
    memberships = []
    for members in groups:
        kinds = {meta[i][3] for i in members}
        kind = "target" if "target" in kinds else "quarantine" if "quarantine" in kinds else "broad"
        group_parts = sorted({meta[i][0] + ":" + meta[i][6] for i in members})
        group = hashlib.sha256("\n".join(group_parts).encode()).hexdigest()
        representative = None
        if kind != "quarantine":
            candidates = [i for i in members if meta[i][3] == kind]
            # Prefer the base title to explicit versions, followed by length and stable IDs.
            representative = min(candidates, key=lambda i: (
                VERSION.search(meta[i][2]) is not None, -meta[i][7], meta[i][0], meta[i][6], meta[i][2]))
            keep[kind].append((group, representative))
        counts["groups_" + kind] += 1
        for i in members:
            memberships.append((group, i, i == representative))
    allocation = _allocate(keep["target"], seed, True) | _allocate(keep["broad"], seed, False)
    info = {}
    with ExitStack() as stack:
        outputs = {s: stack.enter_context((dest / (s + ".jsonl")).open("wb")) for s in SPLITS}
        hashes = {s: hashlib.sha256() for s in SPLITS}
        sizes = Counter()
        for group, i in sorted(keep["target"] + keep["broad"]):
            song_id, artist, title, *_ = meta[i]
            text, = db.execute("SELECT text FROM song WHERE rowid=?", (i + 1,)).fetchone()
            role_name = allocation[group]
            row = {"id": song_id, "artist": artist, "title": title, "text": text, "group": group}
            line = (json.dumps(row, ensure_ascii=False) + "\n").encode()
            outputs[role_name].write(line)
            hashes[role_name].update(line)
            sizes[role_name] += 1
        for name in SPLITS:
            info[name] = {"songs": sizes[name], "sha256": hashes[name].hexdigest()}
    with (dest / "membership.jsonl").open("w", encoding="utf-8", newline="\n") as out:
        for group, i, selected in sorted(memberships, key=lambda p: (p[0], meta[p[1]][0], meta[p[1]][6])):
            row = {"group": group, "id": meta[i][0], "role": meta[i][3],
                   "split": allocation.get(group, "quarantine"), "representative": selected}
            out.write(json.dumps(row) + "\n")
    return info


def prepare(path: Path, out: Path, seed: int = 42) -> dict:
    """Create five disjoint song files; publish the manifest after all files succeed."""
    path, out = Path(path), Path(out)
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="prepare-", dir=out) as tmp:
        work = Path(tmp)
        db = sqlite3.connect(work / "stage.sqlite")
        try:
            header, counts, missing = _stage(path, db)
            print(f"Inspected {counts['rows']:,} source rows; {counts['french_rap']:,} labeled French rap.", flush=True)
            meta, groups = _groups(db, counts)
            splits = _write(db, groups, meta, work, seed, counts)
        finally:
            db.close()
        hash_input = json.dumps([POLICY, seed, splits], sort_keys=True, separators=(",", ":"))
        hasher = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024**2), b""):
                hasher.update(block)
        source_hash = hasher.hexdigest()
        manifest = {"fingerprint": hashlib.sha256(hash_input.encode()).hexdigest(), "seed": seed,
                    "source_name": path.name, "source_sha256": source_hash, "columns": header,
                    "policy": POLICY, "counts": dict(counts), "missing_by_column": dict(missing),
                    "splits": splits}
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for name in [s + ".jsonl" for s in SPLITS] + ["membership.jsonl", "manifest.json"]:
            (work / name).replace(out / name)
    return manifest
