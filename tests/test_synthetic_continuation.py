import importlib.util
import json
from pathlib import Path

from julgpt.tokenization import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("synthetic", ROOT / "scripts/run_synthetic_continuation.py")
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


def test_quota_counts_only_the_tail_and_does_not_invent_an_end():
    # Prefix length 2, three real targets ending in the EOS ID.
    example = ([1, 4, 5, 6, 9], [-100, -100, 6, 9, 2])
    output = list(pilot.examples_at_budget(lambda _: example, 5))
    assert output == [example, ([1, 4, 5, 6], [-100, -100, 6, 9])]
    assert sum(t != -100 for _, y in output for t in y) == 5


def test_synthetic_examples_mask_prefixes_and_keep_evaluation_separate():
    path = ROOT / "reports" / "synthetic-continuations.train.tsv"
    tok = Tokenizer.fit("byte_bpe", [path.read_text(encoding="utf-8")], 1024)
    banks, seen = pilot.synthetic_banks(path, tok)
    assert set(banks) == {"argot", "courant"} and len(seen) == 40
    for bank in banks.values():
        for x, y in bank:
            assert len(x) == len(y) <= pilot.SIZE
            assert x[0] == tok.bos_id and y[0] == -100 and y[-1] == tok.eos_id
    for name in ("marseille-prompts.json", "bpe-argot-prompts.json", "synthetic-probes.json"):
        prompts = json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))["prompts"]
        assert seen.isdisjoint(p["prefix"] for p in prompts)
