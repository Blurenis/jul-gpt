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
