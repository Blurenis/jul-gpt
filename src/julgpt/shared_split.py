"""Materialize Study inputs from the published JuL assignments, without resplitting."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import tempfile
import unicodedata
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from jul_gpt.data.text import clean_lyrics

from .data import REQUIRED, SPLITS, _allocate, open_csv

TARGET = {"train": "target_train", "validation": "target_val", "test": "target_test"}
POLICY = "shared-jul-v1; fixed target IDs; exact-text broad groups; no target songs in broad"
FILES = ("jul_split.csv", "pretrain_exclusions.csv", "similarity_matches.csv", "summary.json")
WORD = re.compile(r"[^\W_]+", re.UNICODE)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _csv(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _read_manifests(folder: Path):
    target = {}
    groups = {}
    for row in _csv(folder / FILES[0]):
        i, split, group = row["genius_id"], row["split"], row["group_id"]
        if not i or not group or split not in TARGET or i in target:
            raise ValueError("Invalid or duplicate ID in the shared JuL assignments")
        if groups.setdefault(group, split) != split:
            raise ValueError("Shared JuL group crosses partitions")
        target[i] = (split, "jul:" + group)
    summary = json.loads((folder / FILES[3]).read_text(encoding="utf-8"))
    counts = Counter(p for p, _ in target.values())
    if not all(counts[p] for p in TARGET) or counts != summary["split_counts"]:
        raise ValueError("Shared JuL assignments do not match the recorded split counts")
    excluded_rows = _csv(folder / FILES[1])
    excluded = {r["genius_id"] for r in excluded_rows}
    reserved = {i for i, (p, _) in target.items() if p != "train"}
    if ("" in excluded or len(excluded) != len(excluded_rows)
            or len(excluded) != summary["excluded_total"] or not reserved <= excluded
            or any(i in excluded for i, (p, _) in target.items() if p == "train")):
        raise ValueError("Pretraining exclusions are incomplete or inconsistent")
    matched = set()
    for row in _csv(folder / FILES[2]):
        i, j = row["source_id"], row["jul_id"]
        if not i or j not in target:
            raise ValueError("Invalid ID in shared similarity matches")
        if i not in target:
            matched.add(i)
            if j in reserved and i not in excluded:
                raise ValueError("A known match to held-out JuL is not excluded")
        elif target[i] != target[j]:
            raise ValueError("Known JuL matches do not share their group and split")
    return target, excluded, matched, summary


def prepare_shared(path: Path, out: Path, manifests: Path) -> dict:
    """Write all five Study partitions and a new fingerprint from canonical source IDs."""
    path, out, manifests = Path(path), Path(out), Path(manifests)
    target, excluded, matched, summary = _read_manifests(manifests)
    manifest_hashes = {name: _sha((manifests / name).read_bytes()) for name in FILES}
    forbidden_broad = excluded | matched
    seed = summary["seed"]
    out.mkdir(parents=True, exist_ok=True)
    stats, missing = Counter(), Counter()
    seen, seen_target, target_hashes = set(), set(), set()
    broad_representatives = {}
    source_hash = hashlib.sha256()
    csv.field_size_limit(128 * 1024**2)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            source_hash.update(chunk)
    with tempfile.TemporaryDirectory(prefix="shared-", dir=out) as directory:
        work = Path(directory)
        staged = work / "staging.jsonl"
        with open_csv(path) as stream, staged.open("wb") as spool:
            reader = csv.reader(stream)
            columns = next(reader, [])
            if len(set(columns)) != len(columns) or not REQUIRED <= set(columns):
                raise ValueError("Missing or repeated source columns")
            where = {k: columns.index(k) for k in REQUIRED}
            for values in reader:
                if len(values) != len(columns):
                    raise ValueError("Malformed source row")
                stats["rows"] += 1
                missing.update(k for k, v in zip(columns, values) if not v.strip())
                if (values[where["tag"]].strip().casefold() != "rap"
                        or values[where["language"]].strip().casefold() != "fr"
                        or not (lyrics := values[where["lyrics"]]).strip()):
                    continue
                i, artist = values[where["id"]], values[where["artist"]]
                if not i or i in seen:
                    raise ValueError("Missing or duplicate eligible source ID")
                seen.add(i)
                is_target = unicodedata.normalize("NFKC", artist).strip().casefold() == "jul"
                if is_target != (i in target):
                    raise ValueError("Source JuL IDs do not agree with the shared assignments")
                if not is_target and i in forbidden_broad:
                    continue
                text = clean_lyrics(lyrics)
                if not text:
                    if is_target:
                        raise ValueError("A published JuL assignment has no text after cleaning")
                    stats["empty_after_cleaning"] += 1
                    continue
                words = WORD.findall(unicodedata.normalize("NFKC", text).casefold())
                exact = _sha((" ".join(words) if words else text).encode())
                if is_target:
                    seen_target.add(i)
                    target_hashes.add(exact)
                    split, group = target[i]
                    split = TARGET[split]
                else:
                    group, split = "broad:" + exact, None
                    broad_representatives[group] = min(i, broad_representatives.get(group, i))
                row = dict(id=i, artist=artist, title=values[where["title"]], text=text, group=group)
                spool.write((json.dumps([split, exact, row], ensure_ascii=False) + "\n").encode())
        if (seen_target != set(target) or not forbidden_broad <= seen
                or len(seen) != summary["eligible_french_rap"]):
            raise ValueError("Source corpus and published manifests do not match")
        stats["french_rap"] = len(seen)
        stats["known_external_excluded"] = len(forbidden_broad - target.keys())
        broad = [(g, i) for g, i in broad_representatives.items() if g[6:] not in target_hashes]
        allocation = _allocate(broad, seed, target=False)
        hashes = {s: hashlib.sha256() for s in SPLITS}
        sizes = Counter()
        with ExitStack() as stack:
            outputs = {s: stack.enter_context((work / f"{s}.jsonl").open("wb")) for s in SPLITS}
            membership = stack.enter_context((work / "membership.jsonl").open("wb"))
            staged_input = stack.enter_context(staged.open("rb"))
            for line in staged_input:
                split, exact, row = json.loads(line)
                i, group = row["id"], row["group"]
                if split is None:
                    if exact in target_hashes:
                        stats["broad_exact_target_excluded"] += 1
                        continue
                    if broad_representatives[group] != i:
                        stats["broad_exact_duplicates_removed"] += 1
                        continue
                    split = allocation[group]
                record = (json.dumps(row, ensure_ascii=False) + "\n").encode()
                outputs[split].write(record)
                hashes[split].update(record)
                sizes[split] += 1
                membership.write((json.dumps(dict(group=group, id=i, split=split,
                    role="target" if split.startswith("target") else "broad",
                    representative=True)) + "\n").encode())
        if not sizes["broad_train"] or not sizes["broad_val"]:
            raise ValueError("The shared Study pipeline needs both broad partitions")
        splits = {s: {"songs": sizes[s], "sha256": hashes[s].hexdigest()} for s in SPLITS}
        fingerprint_input = [POLICY, seed, manifest_hashes, splits]
        manifest = dict(fingerprint=_sha(json.dumps(fingerprint_input, sort_keys=True).encode()),
                        seed=seed, source_name=path.name, source_sha256=source_hash.hexdigest(),
                        columns=columns, policy=POLICY, counts=dict(stats),
                        missing_by_column=dict(missing), splits=splits, shared_manifests=manifest_hashes)
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for name in [s + ".jsonl" for s in SPLITS] + ["membership.jsonl", "manifest.json"]:
            (work / name).replace(out / name)
    return manifest
