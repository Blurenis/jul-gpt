"""Count Marseille candidates in broad train/validation; do not emit any lyrics."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from julgpt.data import TARGET_MENTION
from julgpt.tokenization import Tokenizer, file_hash

SCENE = ("IAM", "Akhenaton", "Fonky Family", "Soprano", "Alonzo", "Psy 4 de la Rime",
         "Naps", "SCH", "Kofs", "Soso Maness", "Elams", "Houari", "Le 3ème Œil")


def name_key(text):
    folded = unicodedata.normalize("NFKD", text.casefold()).replace("œ", "oe")
    return re.sub("[^a-z0-9]", "", folded)


COLLECTIVE = re.compile(r"13\s*[’'′-]?\s*organis[eé]|bande\s+organis[eé]e", re.I)


def uncertain_credits(artist, title, features):
    if TARGET_MENTION.search(" ".join((artist, title, features))):
        return "jul_mention"
    if COLLECTIVE.search(" ".join((artist, title, features))):
        return "collective_review"
    return None


def count(path, tokenizer, credits=None):
    labels = {name_key(name): name for name in SCENE}
    labels["fonkyfamilyff"] = "Fonky Family"
    count_by_artist, excluded, content_tokens = Counter(), Counter(), 0
    with path.open(encoding="utf-8") as source:
        for record in map(json.loads, source):
            artist = labels.get(name_key(record["artist"]))
            if artist:
                if credits is not None:
                    metadata = credits[str(record["id"])]
                    reason = uncertain_credits(record["artist"], record["title"], metadata["features"])
                    if reason is not None:
                        excluded[reason] += 1
                        continue
                count_by_artist[artist] += 1
                content_tokens += len(tokenizer.encode(record["text"]))
    result = {"songs": sum(count_by_artist.values()), "content_tokens": content_tokens,
              "artists": dict(count_by_artist)}
    if credits is not None:
        result["excluded_by_credit_check"] = dict(excluded)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--credits", type=Path, help="Local output of extract_marseille_credits.py")
    args = parser.parse_args()
    if (args.data / "target_test.jsonl").exists():
        parser.error("Use a train/validation directory without the test file.")
    tokenizer = Tokenizer.load(args.tokenizer)
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    credits = None
    if args.credits is not None:
        record = json.loads(args.credits.read_text(encoding="utf-8"))
        if record["canonical_fingerprint"] != manifest["fingerprint"]:
            parser.error("Credits are from a different dataset.")
        credits = record["metadata"]
    counts = {}
    for split in ("broad_train", "broad_val"):
        path = args.data / f"{split}.jsonl"
        if file_hash(path) != manifest["splits"][split]["sha256"]:
            parser.error(f"{split} differs from its manifest.")
        counts[split] = count(path, tokenizer, credits)
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
