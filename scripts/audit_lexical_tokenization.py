"""Measure token fragmentation on invented lexical probes; export only aggregates."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from statistics import mean
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from julgpt.tokenization import Tokenizer, file_hash
from julgpt.windows import rows

LEXICON = {
    "verlan": "chelou meuf reuf keuf teuf ouf vénère téma chanmé relou pécho".split(),
    "argot": "wesh seum daron daronne fréro pote bails taf thune embrouille galère".split(),
    "marseille": "dégun fada peuchère cagole minot tchatche".split(),
    "courant": "étrange soeur policier fête incroyable énervé regarde pénible argent travail famille quartier".split(),
}
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def counted(path):
    vocab = {word for group in LEXICON.values() for word in group}
    target, total = Counter(), 0
    for row in rows(path):
        for word in WORD.findall(unicodedata.normalize("NFC", row["text"]).casefold()):
            total += 1
            if word in vocab:
                target[word] += 1
    return target, total


def verified_split(data, manifest, label):
    path = data / (label + ".jsonl")
    if manifest["splits"][label]["sha256"] != file_hash(path):
        raise ValueError(f"{label} differs from its manifest.")
    return path


def audit(data, tokenizer, other):
    if (data / "target_test.jsonl").exists() or (other / "target_test.jsonl").exists():
        raise ValueError("Do not mount the official test for this audit.")
    man = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    alt = json.loads((other / "manifest.json").read_text(encoding="utf-8"))
    train = verified_split(data, man, "target_train")
    val = verified_split(data, man, "target_val")
    background = verified_split(other, alt, "broad_train")
    tok = Tokenizer.load(tokenizer)
    if tok.metadata.get("source_sha256") != file_hash(train) or tok.metadata.get("fit_split") != "target_train":
        raise ValueError("Expected the tokenizer fitted on JuL train.")
    pool, pool_total = counted(train)
    background_pool, background_total = counted(background)
    texts = [row["text"] for row in rows(train)]
    heldout = [row["text"] for row in rows(val)]
    configs = {tok.vocab_size: tok, **{n: Tokenizer.fit("byte_bpe", texts, n) for n in (2048,4096)}}
    terms, by_group, validation = {}, {}, {}
    for group, words in LEXICON.items():
        by_group[group] = {}
        for n,t in configs.items():
            variants = {w: [len(t.encode(w)), len(t.encode(" "+w))] for w in words}
            by_group[group][n] = mean(sum(x)/2 for x in variants.values())
            for w, counts in variants.items():
                entry = terms.setdefault(w, dict(group=group, target_count=pool[w],
                                                  other_rap_count=background_pool[w], tokens={}))
                entry["tokens"][n] = counts
    for n,t in configs.items():
        encoded = [t.encode(x) for x in heldout]
        assert all(t.decode(y) == x for x,y in zip(heldout,encoded))
        validation[n] = sum(map(len, encoded))
    return dict(pieces_mean=by_group, terms=terms,
                denominator_words=dict(jul_train=pool_total, other_rap_train=background_total),
                validation_subword_positions=validation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "tokenizer", "other"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    a = parser.parse_args()
    print(json.dumps(audit(a.data, a.tokenizer, a.other), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
