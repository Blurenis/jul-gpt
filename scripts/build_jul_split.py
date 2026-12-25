"""Build grouped Jul-GPT splits and pretraining exclusions without exporting lyrics."""
import argparse, csv, hashlib, json, random, re, unicodedata
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42
JACCARD, CONTAINMENT, LENGTH_RATIO, MIN_SHARED = .65, .88, .50, 25
SECTION = re.compile(r"\[[^\]\r\n]*\]")
WORD = re.compile(r"[^\W_]+", re.UNICODE)

def normalized_tokens(lyrics):
    return WORD.findall(SECTION.sub(" ", unicodedata.normalize("NFKC", lyrics).casefold()))

def fingerprints(lyrics):
    words = normalized_tokens(lyrics)
    exact = hashlib.sha256(" ".join(words).encode()).hexdigest() if words else None
    return exact, {" ".join(words[i:i+5]) for i in range(len(words)-4)}

def rows(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)

def is_jul(artist):
    return unicodedata.normalize("NFKC", artist).strip().casefold() == "jul"

def evidence(left_id, right_id, overlap, left_size, right_size, exact=False):
    smaller, larger = sorted((left_size,right_size))
    jaccard = overlap/(left_size + right_size - overlap) if left_size + right_size > overlap else 0
    containment = overlap/smaller if smaller else 0
    near = overlap >= MIN_SHARED and (jaccard >= JACCARD or (
        containment >= CONTAINMENT and smaller/larger >= LENGTH_RATIO))
    if exact or near:
        return (left_id, right_id, "exact" if exact else "near", round(jaccard, 6), round(containment, 6))
    return None

def main(cache, dest):
    dest.mkdir(parents=True, exist_ok=True)
    jul = {i:fingerprints(l) for i,a,l in rows(cache) if is_jul(a)}
    indexed = defaultdict(list)
    by_exact = defaultdict(list)
    lengths = {}
    for i, (exact, shingles) in jul.items():
        lengths[i] = len(shingles)
        for shingle in shingles:
            indexed[shingle].append(i)
        if exact:
            by_exact[exact].append(i)

    parent = {i:i for i in jul}
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a,b):
        x,y = sorted((find(a), find(b)))
        parent[y] = x

    external_matches = {}
    all_matches = []
    eligible_ids = set()
    for pos,(i,a,lyrics) in enumerate(rows(cache),1):
        if not i or i in eligible_ids:
            raise ValueError(f"Missing or repeated source id at eligible row {pos}: {i}")
        eligible_ids.add(i)
        is_target = i in jul
        exact, shingles = jul[i] if is_target else fingerprints(lyrics)
        counts = Counter(j for s in shingles for j in indexed.get(s, ()))
        exact_ids = set(by_exact.get(exact, ())) if exact else set()
        matched = []
        for j in counts.keys() | exact_ids:
            if is_target and i >= j:
                continue
            edge = evidence(i,j,counts[j],len(shingles),lengths[j],j in exact_ids)
            if edge:
                all_matches.append(edge)
                matched.append(j)
                if is_target:
                    union(i,j)
        if matched and not is_target:
            external_matches[i] = matched
            for j in matched[1:]:
                union(matched[0],j)
        if pos % 25000 == 0:
            print(f"{pos:,} eligible rows checked for overlap", flush=True)

    groups = defaultdict(list)
    for i in sorted(jul):
        groups[find(i)].append(i)
    order = sorted(groups)
    random.Random(SEED).shuffle(order)
    targets = {"validation":round(.1*len(jul)), "test":round(.1*len(jul))}
    roster = {}
    cursor = 0
    for part in ("validation","test"):
        n = 0
        while cursor < len(order) and n < targets[part]:
            g = order[cursor]
            if n and abs(n+len(groups[g])-targets[part]) > abs(n-targets[part]):
                break
            roster[g] = part
            n += len(groups[g])
            cursor += 1
    for g in order[cursor:]:
        roster[g] = "train"
    split = {i:roster[find(i)] for i in jul}
    holdout = {i for i in jul if split[i] != "train"}
    external_holdout = {i for i,near in external_matches.items() if not holdout.isdisjoint(near)}
    excluded = holdout | external_holdout

    assert len(split) == len(jul) == sum(map(len,groups.values()))
    assert holdout.isdisjoint(eligible_ids - excluded)
    assert all(split[a] == split[b] for a,b,*_ in all_matches if a in jul)
    assert all(a in excluded for a,b,*_ in all_matches if a not in jul and b in holdout)
    with (dest/"jul_split.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f, lineterminator='\n'); w.writerow(["genius_id","split","group_id"])
        w.writerows((i,split[i],find(i)) for i in sorted(jul))
    with (dest/"pretrain_exclusions.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f, lineterminator='\n'); w.writerow(["genius_id","reason"])
        w.writerows((i,split[i] if i in holdout else "matched_holdout_lyrics") for i in sorted(excluded))
    with (dest/"similarity_matches.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f, lineterminator='\n'); w.writerow(["source_id","jul_id","match_type","jaccard_5grams","containment_5grams"])
        w.writerows(sorted(all_matches))
    summary = dict(seed=SEED, eligible_french_rap=len(eligible_ids), jul=len(jul),
                   jul_groups=len(groups), grouped_jul_songs=sum(len(v) for v in groups.values() if len(v)>1),
                   target_pair_matches=sum(a in jul for a,*_ in all_matches),
                   external_matches=len(external_matches), excluded_external_holdout=len(external_holdout),
                   excluded_total=len(excluded), allowed_pretrain=len(eligible_ids-excluded),
                   split_counts=dict(Counter(split.values())), thresholds=dict(jaccard=JACCARD,containment=CONTAINMENT,length_ratio=LENGTH_RATIO,min_shared_shingles=MIN_SHARED))
    (dest/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps(summary),flush=True)

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("temporary_cache",type=Path)
    p.add_argument("output_directory",type=Path)
    args=p.parse_args()
    main(args.temporary_cache,args.output_directory)
