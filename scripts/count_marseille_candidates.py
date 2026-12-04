"""Count Marseille candidates in broad train/validation; do not emit any lyrics."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from julgpt.tokenization import Tokenizer

SCENE = ("IAM", "Akhenaton", "Fonky Family", "Soprano", "Alonzo", "Psy 4 de la Rime",
         "Naps", "SCH", "Kofs", "Soso Maness", "Elams", "Houari", "Le 3ème Œil")


def name_key(text):
    folded = unicodedata.normalize("NFKD", text.casefold()).replace("œ", "oe")
    return re.sub("[^a-z0-9]", "", folded)


def count(path, tokenizer):
    labels = {name_key(name): name for name in SCENE}
    labels["fonkyfamilyff"] = "Fonky Family"
    count_by_artist, content_tokens = Counter(), 0
    with path.open(encoding="utf-8") as source:
        for record in map(json.loads, source):
            artist = labels.get(name_key(record["artist"]))
            if artist:
                count_by_artist[artist] += 1
                content_tokens += len(tokenizer.encode(record["text"]))
    return {"songs": sum(count_by_artist.values()), "content_tokens": content_tokens,
            "artists": dict(count_by_artist)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    if (args.data / "target_test.jsonl").exists():
        parser.error("Use a train/validation directory without the test file.")
    tokenizer = Tokenizer.load(args.tokenizer)
    counts = {split: count(args.data / f"{split}.jsonl", tokenizer)
              for split in ("broad_train", "broad_val")}
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
