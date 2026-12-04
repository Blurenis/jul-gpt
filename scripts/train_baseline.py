"""Fit the target-only interpolated character n-gram and score validation songs."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from julgpt.baseline import CharacterNGram
from julgpt.evaluation import read_rows, summarize_lm, verify_split


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="Local gzipped JSON checkpoint")
    p.add_argument("--order", type=int, default=5)
    p.add_argument("--strength", type=float, default=5.0)
    args = p.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    fingerprint = manifest["fingerprint"]
    for split in ["target_train", "target_val"]:
        verify_split(args.data, manifest, split)
    model = CharacterNGram(args.order, args.strength)
    model.fit(r["text"] for r in read_rows(args.data / "target_train.jsonl"))
    val = [model.score_song(r) for r in read_rows(args.data / "target_val.jsonl")]
    model.metadata.update(dataset_fingerprint=fingerprint, stage="baseline", seed=None,
                          order=args.order, strength=args.strength, validation=summarize_lm(val, True))
    model.save(args.out)
    print(json.dumps(model.metadata, indent=2))


if __name__ == "__main__":
    main()
