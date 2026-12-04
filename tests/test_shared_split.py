import csv
import hashlib
import json

import pytest

from julgpt.eda import describe
from julgpt.shared_split import prepare_shared


def fixture(tmp_path):
    path = tmp_path / "source.csv"
    rows = [
        ("1", "JuL", "ligne du même groupe"),
        ("2", "JuL", "ligne du même groupe, version longue"),
        ("3", "JuL", "morceau de validation"),
        ("4", "JuL", "morceau de test"),
        ("5", "autre", "version proche écartée"),
        ("6", "autre", "MORCEAU de test !"),
        ("7", "autre", "un lampion bleu"),
        ("8", "autre", "la porte vermillon"),
        ("9", "autre", "Un lampion bleu."),
        ("10", "autre", "le sable gris"),
        ("11", "autre", "un récit qui ressemble à l’entraînement"),
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "artist", "title", "tag", "language", "lyrics"))
        writer.writerows((i, artist, "Invention " + i, "rap", "fr", lyrics)
                         for i, artist, lyrics in rows)
    manifests = tmp_path / "splits"
    manifests.mkdir()
    (manifests / "jul_split.csv").write_text(
        "genius_id,split,group_id\n1,train,1\n2,train,1\n3,validation,3\n4,test,4\n")
    (manifests / "pretrain_exclusions.csv").write_text("genius_id,reason\n3,validation\n4,test\n5,near_test\n")
    (manifests / "similarity_matches.csv").write_text("source_id,jul_id\n2,1\n5,4\n11,1\n")
    (manifests / "summary.json").write_text(json.dumps(
        dict(split_counts={"train": 2, "validation": 1, "test": 1}, seed=42,
             eligible_french_rap=len(rows), excluded_total=3)))
    return path, manifests


def test_study_preserves_target_ids_and_excludes_matches(tmp_path, monkeypatch):
    source, manifests = fixture(tmp_path)
    out = tmp_path / "study"
    first = prepare_shared(source, out, manifests)
    second = prepare_shared(source, tmp_path / "repeat", manifests)
    assert first["fingerprint"] == second["fingerprint"]
    def ids(name):
        content = (out / f"{name}.jsonl").read_bytes()
        assert hashlib.sha256(content).hexdigest() == first["splits"][name]["sha256"]
        return {json.loads(line)["id"] for line in content.splitlines()}
    assert ids("target_train") == {"1", "2"}
    assert ids("target_val") == {"3"}
    assert ids("target_test") == {"4"}
    assert ids("broad_train") | ids("broad_val") == {"7", "8", "10"}
    assert ids("broad_train").isdisjoint(ids("broad_val"))
    monkeypatch.setattr("julgpt.eda._figures", lambda *args: None)
    audit = describe(out, tmp_path / "eda")["audit"]
    assert audit["unique_retained_ids"] == 7
    assert audit["unique_retained_groups"] == 6


def test_shared_rejects_missing_external_exclusion(tmp_path):
    source, manifests = fixture(tmp_path)
    (manifests / "pretrain_exclusions.csv").write_text(
        "genius_id,reason\n3,validation\n4,test\n11,other\n")
    with pytest.raises(ValueError, match="known match to held-out"):
        prepare_shared(source, tmp_path / "study", manifests)
    assert not (tmp_path / "study" / "manifest.json").exists()


def test_shared_rejects_groups_crossing_partitions(tmp_path):
    source, manifests = fixture(tmp_path)
    p = manifests / "jul_split.csv"
    p.write_text(p.read_text().replace("4,test,4", "4,test,1"))
    with pytest.raises(ValueError, match="group crosses"):
        prepare_shared(source, tmp_path / "study", manifests)
