"""Build two detached, credit-screened broad variants for a train/validation pilot."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from count_marseille_candidates import SCENE, name_key, uncertain_credits
from build_jul_split import evidence, fingerprints
from julgpt.tokenization import Tokenizer, file_hash
from julgpt.windows import rows

TARGET = ("target_train", "target_val")
BROAD = ("broad_train", "broad_val")
REGIONAL = {name_key(x) for x in SCENE} | {"fonkyfamilyff", "le3eoeil", "3emeoeil", "3eoeil"}
ARMS = ("marseille", "other_rap")
POLICY = "marseille-pilot-v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def era(year):
    if not year.isdecimal() or not 1980 <= int(year) <= 2026:
        return None
    y = int(year)
    return 1990 if y < 2000 else 2000 if y < 2010 else (y // 5) * 5


def regional_credit(features):
    return any(name_key(x) in REGIONAL for x in re.findall(r'"([^"]+)"', features))


class OverlapIndex:
    def __init__(self):
        self.by_shingle = defaultdict(list)
        self.by_exact = set()
        self.sizes = []

    def accept(self, text, *, anchor=False):
        exact, shingles = fingerprints(text)
        if not exact:
            return False
        if not anchor:
            if exact in self.by_exact:
                return False
            counts = Counter(j for s in shingles for j in self.by_shingle.get(s, ()))
            if any(evidence("", "", overlap, len(shingles), self.sizes[j])
                   for j, overlap in counts.items() if overlap >= 25):
                return False
        index = len(self.sizes)
        self.sizes.append(len(shingles))
        self.by_exact.add(exact)
        for shingle in shingles:
            self.by_shingle[shingle].append(index)
        return True


def close_volume(items, budget):
    """Choose whole tracks, in seeded order, then minimize the remaining gap."""
    picked, skipped, size = [], [], 0
    for row, tokens in items:
        if size + tokens <= budget:
            picked.append((row, tokens))
            size += tokens
        else:
            skipped.append((row, tokens))
    if skipped:
        closest = min(skipped, key=lambda x: abs(size + x[1] - budget))
        if abs(size + closest[1] - budget) < abs(size - budget):
            picked.append(closest)
    return picked


def build(data, tokpath, creditpath, output, seed):
    if (data / "target_test.jsonl").exists():
        raise ValueError("Use a train/validation directory without the test file.")
    canonical = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    parent = canonical["fingerprint"]
    credits = json.loads(creditpath.read_text(encoding="utf-8"))
    if credits["canonical_fingerprint"] != parent:
        raise ValueError("Credits are from a different dataset.")
    credits = credits["metadata"]
    tok = Tokenizer.load(tokpath)
    tar_hash = canonical["splits"]["target_train"]["sha256"]
    if (tok.metadata.get("dataset_fingerprint"), tok.metadata.get("source_sha256"),
        tok.metadata.get("fit_split"), tok.kind) != (parent, tar_hash, "target_train", "byte_bpe"):
        raise ValueError("Use the unchanged canonical byte-BPE tokenizer fitted on target train.")
    for split in (*TARGET, *BROAD):
        if file_hash(data / f"{split}.jsonl") != canonical["splits"][split]["sha256"]:
            raise ValueError(f"{split} differs from its manifest.")

    bins = {s: {a: defaultdict(list) for a in ARMS} for s in BROAD}
    stats = {s: {a: Counter() for a in ARMS} for s in BROAD}
    rank = lambda row: digest([seed, str(row["id"])])
    for split in BROAD:
        for row in rows(data / f"{split}.jsonl"):
            meta = credits[str(row["id"])]
            features = meta["features"]
            arm = "marseille" if name_key(row["artist"]) in REGIONAL else "other_rap"
            reason = uncertain_credits(row["artist"], row["title"], features)
            if reason or (arm == "other_rap" and regional_credit(features)):
                stats[split][arm][reason or "regional_guest"] += 1
                continue
            group = era(meta["year"])
            if group is None:
                stats[split][arm]["missing_year"] += 1
                continue
            bins[split][arm][group].append(row)

    # Deduplicate across train/validation and both selected candidate pools. Preserve
    # validation ahead of training; do not read canonical target-test lyrics.
    overlap = OverlapIndex()
    for part in TARGET:
        for row in rows(data / f"{part}.jsonl"):
            overlap.accept(row["text"], anchor=True)
    matched = {s: {a: [] for a in ARMS} for s in BROAD}
    years = {s: {} for s in BROAD}
    for split in reversed(BROAD):
        for group, regional in sorted(bins[split]["marseille"].items()):
            other = bins[split]["other_rap"][group]
            cohorts = (sorted(regional, key=rank), sorted(other, key=rank)[:max(50, len(regional) * 3)])
            unique = []
            for arm, cohort in zip(ARMS, cohorts):
                keep = []
                for row in cohort:
                    if overlap.accept(row["text"]):
                        keep.append((row, len(tok.encode(row["text"]))))
                    else:
                        stats[split][arm]["near_or_exact"] += 1
                unique.append(keep)
            budget = min(sum(n for _, n in subset) for subset in unique)
            if not budget:
                continue
            selected = [close_volume(subset, budget) for subset in unique]
            years[split][group] = {}
            for arm, picked in zip(ARMS, selected):
                matched[split][arm].extend(picked)
                years[split][group][arm] = {"songs": len(picked), "tokens": sum(n for _, n in picked)}

    report = {"policy": POLICY, "seed": seed, "buckets": years, "screened_out": stats, "splits": {}}
    for split in BROAD:
        report["splits"][split] = totals = {
            arm: {"songs": len(matched[split][arm]), "tokens": sum(n for _, n in matched[split][arm])}
            for arm in ARMS}
        volumes = [totals[arm]["tokens"] for arm in ARMS]
        if not min(volumes) or abs(volumes[0] - volumes[1]) / max(volumes) > 0.01:
            raise ValueError(f"{split}: unequal corpus volumes beyond 1%: {volumes}")

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError("Use a fresh output directory.")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp) / "variants"
        for arm in ARMS:
            dest = work / arm
            dest.mkdir(parents=True)
            splits = {}
            for split in TARGET:
                shutil.copyfile(data / f"{split}.jsonl", dest / f"{split}.jsonl")
                splits[split] = canonical["splits"][split]
            for split in BROAD:
                path = dest / f"{split}.jsonl"
                with path.open("w", encoding="utf-8", newline="\n") as f:
                    for row, _ in matched[split][arm]:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                splits[split] = {"sha256": file_hash(path), **report["splits"][split][arm]}
            manifest = {"policy": POLICY, "canonical_fingerprint": parent, "seed": seed,
                        "arm": arm, "splits": splits, "canonical_tokenizer_sha256": file_hash(tokpath)}
            manifest["fingerprint"] = digest(manifest)
            (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            # The exact fitted target-train bytes are unchanged. Rebind provenance only;
            # do not refit or modify vocabulary, normalization or backend rules.
            tok.metadata = {**tok.metadata, "dataset_fingerprint": manifest["fingerprint"]}
            tok.save(dest / "tokenizer.json")
        (work / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        work.replace(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "tokenizer", "credits", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=71)
    a = parser.parse_args()
    print(json.dumps(build(a.data, a.tokenizer, a.credits, a.out, a.seed), indent=2))


if __name__ == "__main__":
    main()
