import csv
import hashlib
import json
import random
import zipfile
from pathlib import Path

import pytest

from julgpt.data import SPLITS, canonical_title, clean_lyrics, prepare


FIELDS = "id artist title tag language lyrics features language_cld3 language_ft".split()


def test_cleaning_preserves_language_and_structure():
    raw = "[Couplet 1 : Jul]\r\nJ’ai rêvé !\r\nJ’ai rêvé !\r\n[Refrain]\r\nEncore là."
    assert clean_lyrics(raw) == "J’ai rêvé !\nJ’ai rêvé !\n\nEncore là."
    assert canonical_title("Là-bas (Remix)") == canonical_title("Là-bas")
    assert canonical_title("Le voyage 2") != canonical_title("Le voyage 1")


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_connected_components_and_reproducibility(tmp_path):
    def row(i, text, **overrides):
        return dict({"id": str(i), "artist": "JuL" if i < 10 else "Autre",
                     "title": f"Essai {i}", "tag": "rap", "language": "fr",
                     "lyrics": text, "features": "{}", "language_cld3": "fr", "language_ft": "fr"}, **overrides)
    def invented(i):
        return " ".join(f"mot{i}x{j}" for j in range(80))
    records = [row(i, invented(i)) for i in range(20)]
    records += [
        row(20, invented(0), artist="Anonyme"),                       # full cross-credit duplicate
        row(21, invented(21), artist="jul", title="Essai 0 (Live)"),   # connects by version
        row(22, invented(21) + " fin inédite", artist="Anonyme"),       # bridges the live version
        row(23, " ".join(invented(2).split()[10:50])),                 # excerpt
        row(24, invented(24), features='{"JuL"}'),
        row(25, invented(25), language_ft="en"),
        row(26, "non"),
        row(27, invented(27), artist="Julien"),                        # distinct name
        row(28, invented(28), language="en"),
        row(29, invented(29) + "\ufffd"),
        row(30, invented(10) + " Deux mots!", artist="Anonyme"),       # broad near-duplicate
    ]
    path = tmp_path / "source.csv"
    write_rows(path, records)
    out = tmp_path / "a"
    manifest = prepare(path, out)
    assert manifest["counts"]["french_rap"] == 30
    assert manifest["counts"]["groups_target"] == 10
    assert manifest["counts"]["groups_broad"] == 11
    assert manifest["counts"]["groups_quarantine"] == 1
    assert manifest["counts"]["target_containment_links"] >= 1
    assert manifest["missing_by_column"]["tag"] == 0
    assert manifest["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    membership = [json.loads(x) for x in (out/"membership.jsonl").read_text().splitlines()]
    ids = {x["id"]: x for x in membership}
    assert len({ids[str(i)]["group"] for i in (0,20,21,22)}) == 1
    assert ids["2"]["group"] == ids["23"]["group"]
    assert ids["10"]["group"] == ids["30"]["group"]
    assert ids["24"]["split"] == "quarantine"
    assert ids["27"]["split"].startswith("broad")
    seen = set()
    for split in SPLITS:
        content = (out/f"{split}.jsonl").read_bytes()
        assert manifest["splits"][split]["sha256"] == hashlib.sha256(content).hexdigest()
        members = {json.loads(line)["group"] for line in content.splitlines()}
        assert seen.isdisjoint(members)
        seen.update(members)
    random.Random(12).shuffle(records)
    write_rows(path, records)
    zipped = tmp_path / "input.zip"
    with zipfile.ZipFile(zipped, "w") as archive:
        archive.write(path, "song_lyrics.csv")
    changed = prepare(zipped, tmp_path/"b")
    assert manifest["fingerprint"] == changed["fingerprint"]


def test_missing_schema(tmp_path):
    path = tmp_path / "wrong.csv"
    path.write_text("artist,lyrics\n", encoding="utf-8")
    with pytest.raises(ValueError, match="columns"):
        prepare(path, tmp_path / "out")
