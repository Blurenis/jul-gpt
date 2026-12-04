"""Read verified split manifests and stream one cleaned song at a time."""
from collections.abc import Iterator
import csv
import json
from pathlib import Path
from .text import clean_lyrics

PARTITIONS = {"train", "validation", "test", "pretrain"}

def iter_documents(cache: Path, manifests: Path, partition: str) -> Iterator[tuple[str,str]]:
    """Yield (Genius id, normalized song) from the private French-rap JSONL."""
    if partition not in PARTITIONS:
        raise ValueError(f"Unknown partition: {partition}")
    with (manifests / "jul_split.csv").open(newline="", encoding="utf-8") as f:
        assignments = {r["genius_id"]:r["split"] for r in csv.DictReader(f)}
    reserved = {i for i, p in assignments.items() if p in {"validation","test"}}
    if partition == "pretrain":
        with (manifests / "pretrain_exclusions.csv").open(newline="", encoding="utf-8") as f:
            excluded = {r["genius_id"] for r in csv.DictReader(f)}
        if not reserved <= excluded:
            raise ValueError("The pretraining manifest does not exclude every held-out JuL song")
        keep = lambda i: i not in excluded
    else:
        keep = lambda i: assignments.get(i) == partition
    with cache.open(encoding="utf-8") as f:
        for line in f:
            song_id, _, lyrics = json.loads(line)
            if keep(song_id):
                clean = clean_lyrics(lyrics)
                if clean:
                    yield song_id, clean
