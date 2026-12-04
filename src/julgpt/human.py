"""Blind, balanced generation review and rating agreement on an ordinal scale."""

import csv
import itertools
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from .evaluation import read_rows


DIMENSIONS = ["coherence", "grammar", "rap_characteristics", "rhythm", "originality", "overall"]


def write_rows(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def packet(specs: list[str], out: Path, raters: int, seed: int):
    rng = random.Random(seed)
    if raters < 2:
        raise ValueError("use at least two raters for agreement")
    strata = defaultdict(dict)
    labels = set()
    common_settings = None
    for spec in specs:
        label, name = spec.split("=", 1)
        if not label or label in labels:
            raise ValueError("provide a unique blinded condition label for each run")
        labels.add(label)
        summary = json.loads((Path(name) / "summary.json").read_text(encoding="utf-8"))
        settings = (summary["dataset_fingerprint"], {k: v for k, v in summary["generation"].items()
                                                     if k not in {"flagged", "empty"}})
        if common_settings is not None and settings != common_settings:
            raise ValueError("blinded comparison requires common prompts and settings")
        common_settings = settings
        for row in read_rows(Path(name) / "samples.jsonl"):
            cell = strata[(row["prompt"], row["generation_seed"])]
            if label in cell:
                raise ValueError("repeated prompt/seed item")
            cell[label] = row
    if len(labels) < 2:
        raise ValueError("use at least two model conditions")
    items, key = [], []
    for responses in strata.values():
        if responses.keys() != labels:
            raise ValueError("conditions have different prompt/seed strata")
        if any(not r["text"].strip() or any(a["screening_flag"] for a in r["overlap"].values())
               for r in responses.values()):
            continue
        for label, response in responses.items():
            identifier = f"I{rng.getrandbits(64):016x}"
            items.append(dict(item_id=identifier, prompt=response["prompt"], synthetic_continuation=response["text"]))
            key.append(dict(item_id=identifier, condition=label, prompt_id=response["prompt_id"],
                            generation_seed=response["generation_seed"]))
    if not items:
        raise ValueError("no complete screen-passing strata available for blind review")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "private_key.csv").exists() or any(out.glob("rater_*.csv")):
        raise ValueError("use a fresh directory to protect existing ratings")
    write_rows(out / "private_key.csv", list(key[0]), key)
    for rater in range(1, raters + 1):
        rng.shuffle(items)
        write_rows(out / f"rater_{rater}.csv", list(items[0]) + DIMENSIONS, items)
    return dict(items=len(items), included_strata=len(items) // len(labels), total_strata=len(strata),
                conditions=len(labels), raters=raters, randomization_seed=seed)


def quadratic_kappa(pairs):
    """Quadratic weighted Cohen kappa for one pair; None for undefined expectation."""
    if not pairs:
        return None
    n = len(pairs)
    l, r = (Counter(pair[i] for pair in pairs) for i in [0, 1])
    expected = sum(a * b * (x - y) ** 2 for x, a in l.items() for y, b in r.items()) / (n * n)
    observed = sum((x - y) ** 2 for x, y in pairs) / n
    return 1 - observed / expected if expected else None


def review(directory: Path):
    with (directory / "private_key.csv").open(encoding="utf-8-sig", newline="") as file:
        model = {r["item_id"]: r["condition"] for r in csv.DictReader(file)}
    ratings = {}
    by_condition = defaultdict(lambda: defaultdict(list))
    for path in sorted(directory.glob("rater_*.csv")):
        scores = {}
        with path.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                item = row["item_id"]
                if item not in model or item in scores:
                    raise ValueError("unknown or repeated item in rating file")
                scores[item] = {}
                for dim in DIMENSIONS:
                    if row[dim].strip():
                        score = int(row[dim])
                        if not 1 <= score <= 5:
                            raise ValueError("ratings use the 1–5 scale")
                        scores[item][dim] = score
                        by_condition[model[item]][dim].append(score)
        ratings[path.stem] = scores
    agreement = []
    for first, second in itertools.combinations(ratings, 2):
        a, b = ratings[first], ratings[second]
        for dim in DIMENSIONS:
            pairs = [(a[k][dim], b[k][dim]) for k in a.keys() & b.keys() if dim in a[k] and dim in b[k]]
            agreement.append(dict(first=first, second=second, dimension=dim, shared_items=len(pairs),
                                  quadratic_weighted_kappa=quadratic_kappa(pairs)))
    summaries = [dict(condition=c, dimension=d, ratings=len(values), median=statistics.median(values),
                      distribution={i: values.count(i) for i in range(1, 6)})
                 for c, dimensions in by_condition.items() for d, values in dimensions.items()]
    return dict(summaries=summaries, agreement=agreement)
