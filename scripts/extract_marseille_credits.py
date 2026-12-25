"""Join verified broad rows to Kaggle by source ID and keep only local metadata."""
import argparse
import json
from pathlib import Path
import sys
import zipfile

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from julgpt.tokenization import file_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "archive", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if (args.data / "target_test.jsonl").exists():
        parser.error("Use a train/validation directory without the test file.")
    if not args.out.name.endswith(".private.json"):
        parser.error("Write the metadata to a *.private.json file outside the repository.")
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    if file_hash(args.archive) != manifest["source_sha256"]:
        parser.error("Use the exact original archive that produced the canonical split.")
    ids = set()
    for split in ("broad_train", "broad_val"):
        path = args.data / f"{split}.jsonl"
        if file_hash(path) != manifest["splits"][split]["sha256"]:
            parser.error(f"{split} differs from its manifest.")
        with path.open(encoding="utf-8") as source:
            ids.update(str(json.loads(line)["id"]) for line in source)
    metadata = {}
    with zipfile.ZipFile(args.archive) as z, z.open("song_lyrics.csv") as data:
        reader = pd.read_csv(data, usecols=["id", "features", "year"], dtype=str,
                             keep_default_na=False, chunksize=50000)
        for block in reader:
            selected = block[block["id"].isin(ids)]
            for song_id, features, year in selected[["id", "features", "year"]].itertuples(index=False, name=None):
                if song_id in metadata:
                    parser.error("Duplicate source ID in Kaggle archive.")
                metadata[song_id] = {"features": features, "year": year}
    if set(metadata) != ids:
        parser.error(f"Missing credits for {len(ids - set(metadata))} broad IDs.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(json.dumps({"canonical_fingerprint": manifest["fingerprint"], "metadata": metadata},
                                    ensure_ascii=False), encoding="utf-8")
    temporary.replace(args.out)
    print(f"Verified source credits for {len(metadata)} broad song IDs.")


if __name__ == "__main__":
    main()
