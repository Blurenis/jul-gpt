"""Fit tokenizers on one training split and compare them on target validation."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from julgpt.tokenization import characterize, fit_split, texts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("runs/tokenizers"))
    parser.add_argument("--report", type=Path, default=Path("results/tokenizers.json"))
    parser.add_argument("--fit-split", choices=["target_train", "broad_train"], default="target_train")
    parser.add_argument("--kind", nargs="+", choices=["char", "byte_bpe", "bpe"], default=["char", "byte_bpe", "bpe"])
    parser.add_argument("--size", type=int, default=1024)
    args = parser.parse_args()
    rows = []
    for kind in args.kind:
        start = time.perf_counter()
        tokenizer = fit_split(args.data, args.fit_split, kind, args.size)
        fit_seconds = time.perf_counter() - start
        tokenizer.save(args.out / f"{kind}.json")
        row = characterize(tokenizer, texts(args.data / "target_val.jsonl"))
        row.update(tokenizer.metadata, fit_seconds=fit_seconds, evaluation_split="target_val")
        row["invented_probe_tokens"] = {
            probe: {"tokens": len(tokenizer.encode(probe)),
                    "roundtrip": tokenizer.decode(tokenizer.encode(probe)) == probe}
            for probe in ("wesh", "j'décolle", "cœur", "ça\nrepart", "🪁")
        }
        rows.append(row)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Compared {len(rows)} tokenizers on {rows[0]['songs']} validation songs")


if __name__ == "__main__":
    main()
