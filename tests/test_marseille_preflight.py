import importlib.util
import json
from pathlib import Path

from julgpt.tokenization import Tokenizer

path = Path(__file__).resolve().parents[1] / "scripts/count_marseille_candidates.py"
spec = importlib.util.spec_from_file_location("count_marseille_candidates", path)
preflight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preflight)


def test_counts_with_original_credit_fields(tmp_path):
    path = tmp_path / "train.jsonl"
    rows = [
        dict(id="1", artist="Naps", title="A", text="une suite inventée"),
        dict(id="2", artist="IAM", title="B", text="texte inventé"),
        dict(id="3", artist="SCH", title="13’Organisé", text="autre texte"),
        dict(id="4", artist="Hors liste", title="C", text="exemple"),
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    tok = Tokenizer.fit("char", (r["text"] for r in rows))
    credits = {"1": {"features": '{"JUL (FR)","X"}'}, "2": {"features": "{}"}, "3": {"features": "{}"}}
    assert preflight.count(path, tok)["songs"] == 3
    counted = preflight.count(path, tok, credits)
    assert counted["artists"] == {"IAM": 1}
    assert counted["excluded_by_credit_check"] == {"jul_mention": 1, "collective_review": 1}


def load_prepare_module(monkeypatch):
    scripts = path.parent
    monkeypatch.syspath_prepend(str(scripts))
    import prepare_marseille_pilot
    return prepare_marseille_pilot


def test_preflight_guards_credits_and_overlapping_lyrics(monkeypatch):
    prepare = load_prepare_module(monkeypatch)
    overlap = prepare.OverlapIndex()
    words = " ".join(f"mot{i}" for i in range(65))
    assert overlap.accept(words)
    assert not overlap.accept(words.upper())
    assert not overlap.accept(words + " quelques mots en plus")
    assert overlap.accept(" ".join(f"autre{i}" for i in range(65)))
    assert prepare.regional_credit('{"SCH","Quelqu’un"}')
    assert not prepare.regional_credit('{"SCHmidt"}')
    assert prepare.era("1994") == 1990
    assert prepare.era("") is None


def test_close_volume_keeps_whole_tracks(monkeypatch):
    prepare = load_prepare_module(monkeypatch)
    rows = [({"id": str(i)}, n) for i, n in enumerate((55, 37, 14, 8))]
    picked = prepare.close_volume(rows, 100)
    assert sum(n for _, n in picked) == 100
    assert all(item in rows for item in picked)
