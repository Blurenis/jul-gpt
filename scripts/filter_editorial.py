"""Copy a training-only folder without the editorial Genius accounts (translations, annotations).

Only broad_train and broad_val change. Their sha256 and song counts are rewritten in the
manifest; the fingerprint is kept, because the tokenizer is fitted on target_train, which
is untouched. The removed counts are recorded under manifest["transfer_filter"].
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

RULE = "artist commence par 'Genius ' (traductions et annotations éditoriales)"


def editorial(row: dict) -> bool:
    return row["artist"].lower().startswith("genius ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=Path("data/train-only"))
    parser.add_argument("--dst", type=Path, default=Path("data/transfer"))
    args = parser.parse_args()
    if (args.src / "target_test.jsonl").exists():
        parser.error("the source folder must not contain the official test")
    shutil.rmtree(args.dst, ignore_errors=True)
    shutil.copytree(args.src, args.dst)
    manifest = json.loads((args.dst / "manifest.json").read_text(encoding="utf-8"))
    removed = {}
    for split in ("broad_train", "broad_val"):
        kept, digest, dropped = 0, hashlib.sha256(), 0
        with (args.src / f"{split}.jsonl").open("rb") as source, \
                (args.dst / f"{split}.jsonl").open("wb") as target:
            for line in source:
                if editorial(json.loads(line)):
                    dropped += 1
                    continue
                target.write(line)
                digest.update(line)
                kept += 1
        manifest["splits"][split].update(songs=kept, sha256=digest.hexdigest())
        removed[split] = dropped
        print(f"{split}: {dropped} removed, {kept} kept")
    manifest["transfer_filter"] = {"rule": RULE, "removed": removed}
    (args.dst / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                            encoding="utf-8")
