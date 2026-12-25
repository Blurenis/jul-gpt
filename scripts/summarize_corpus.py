"""Generate public aggregate EDA from the private Kaggle archive and split files."""
import argparse
import csv
import json
import re
import unicodedata
import zipfile
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

COLUMNS = ["id", "artist", "title", "tag", "language", "language_cld3", "language_ft", "lyrics"]
BRACKETS = re.compile(r"\[[^\]\r\n]*\]")
WORDS = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)

def normalized_title(title):
    return " ".join(WORDS.findall(unicodedata.normalize("NFC", title).casefold()))

def records(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))

def lower(values):
    return values.str.strip().str.casefold()

def quantiles(values):
    series = pd.Series(values, dtype="float64")
    return {f"p{int(p * 100):02d}": round(float(series.quantile(p)), 1)
            for p in (0, .1, .5, .9, .99, 1)}

class TextStats:
    def __init__(self):
        self.chars = []
        self.tokens = []
        self.frequencies = Counter()
        self.section_markers = 0

    def add(self, lyrics):
        text = unicodedata.normalize("NFC", lyrics)
        cleaned, removed = BRACKETS.subn(" ", text)
        words = WORDS.findall(cleaned.casefold())
        self.chars.append(len(text))
        self.tokens.append(len(words))
        self.frequencies.update(words)
        self.section_markers += bool(removed)

    def report(self):
        return {"rows": len(self.chars), "character_quantiles": quantiles(self.chars),
                "lexical_token_quantiles": quantiles(self.tokens),
                "unique_lexical_tokens": len(self.frequencies),
                "rows_with_brackets": self.section_markers,
                "top_words": sorted(self.frequencies.items(),
                                    key=lambda item: (-item[1], item[0]))[:12]}

def run(archive, manifests):
    assignment = {r["genius_id"]:r["split"] for r in records(manifests / "jul_split.csv")}
    excluded = {r["genius_id"]:r["reason"] for r in records(manifests / "pretrain_exclusions.csv")}
    edges = records(manifests / "similarity_matches.csv")
    wanted = {r[k] for r in edges for k in ("source_id", "jul_id")}
    pair_titles = {}
    counts, languages, genres, artists, exclusion_reasons = (Counter() for _ in range(5))
    ju_classification = Counter()
    seen = set()
    ju_train, pretrain = TextStats(), TextStats()
    with zipfile.ZipFile(archive) as source, source.open("song_lyrics.csv") as data:
        for i, block in enumerate(pd.read_csv(data, dtype=str, keep_default_na=False,
                                               usecols=COLUMNS, chunksize=50000)):
            genre, lang, artist = (lower(block[name]) for name in ("tag", "language", "artist"))
            cld, ft = lower(block["language_cld3"]), lower(block["language_ft"])
            target = artist.eq("jul")
            nonempty = block["lyrics"].str.strip().ne("")
            french_rap = genre.eq("rap") & lang.eq("fr")
            eligible = french_rap & nonempty
            counts.update({"rows":len(block), "missing_artist":int(artist.eq("").sum()),
                           "missing_language":int(lang.eq("").sum()), "missing_tag":int(genre.eq("").sum()),
                           "missing_lyrics":int((~nonempty).sum()), "jul_credited":int(target.sum()),
                           "french_rap":int(french_rap.sum()), "eligible_french_rap":int(eligible.sum()),
                           "eligible_disagree_cld3":int((eligible & cld.ne("fr") & cld.ne("")).sum()),
                           "eligible_disagree_fasttext":int((eligible & ft.ne("fr") & ft.ne("")).sum()),
                           "eligible_missing_cld3":int((eligible & cld.eq("")).sum()),
                           "eligible_missing_fasttext":int((eligible & ft.eq("")).sum())})
            languages.update(lang.value_counts().to_dict())
            genres.update(genre.value_counts().to_dict())
            artists.update(artist[eligible].value_counts().to_dict())
            for l,g in zip(lang[target],genre[target]):
                ju_classification[(l or "(vide)",g or "(vide)")] += 1
            for song_id, title, lyrics in block.loc[eligible, ["id","title","lyrics"]].itertuples(index=False, name=None):
                if not song_id or song_id in seen:
                    raise ValueError(f"Identifiant vide ou dupliqué : {song_id!r}")
                seen.add(song_id)
                if song_id in wanted:
                    pair_titles[song_id] = normalized_title(title)
                if assignment.get(song_id) == "train":
                    ju_train.add(lyrics)
                if song_id in excluded:
                    exclusion_reasons[excluded[song_id]] += 1
                else:
                    pretrain.add(lyrics)
            if (i + 1) % 25 == 0:
                print(f"{counts['rows']:,} lignes analysées", flush=True)
    if not (set(assignment) | set(excluded) | wanted) <= seen:
        raise ValueError("Le corpus ne contient pas tous les identifiants attendus du split.")
    holdout = {s for s,p in assignment.items() if p != "train"}
    if not holdout <= set(excluded) or (set(assignment) - holdout) & set(excluded):
        raise ValueError("Les exclusions de pré-entraînement ne correspondent pas au split.")
    pair_audit = []
    for edge in edges:
        left, right = edge["source_id"], edge["jul_id"]
        score = SequenceMatcher(None, pair_titles[left], pair_titles[right]).ratio()
        pair_audit.append({"source_id":left, "jul_id":right,
                           "source_split":assignment.get(left,"hors JuL"),
                           "jul_split":assignment[right],
                           "jaccard":float(edge["jaccard_5grams"]),
                           "title_similarity":round(score, 3),
                           "excluded_cross_artist":left not in assignment and left in excluded})
    return {"source_counts":dict(counts), "top_languages":languages.most_common(10),
            "genre_counts":genres.most_common(), "top_french_rap_artists":artists.most_common(10),
            "jul_language_and_tag":[{"language":l,"tag":g,"count":n}
                                   for (l,g),n in sorted(ju_classification.items())],
            "jul_split":dict(Counter(assignment.values())), "pretraining_exclusions":dict(exclusion_reasons),
            "jul_train_text":ju_train.report(), "pretrain_text":pretrain.report(),
            "near_pair_metadata_audit":pair_audit}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--manifests", type=Path, default=Path("data/splits"))
    parser.add_argument("--output", type=Path, default=Path("reports/corpus_eda.json"))
    args = parser.parse_args()
    report = run(args.archive, args.manifests)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    print(f"EDA written to {args.output}", flush=True)
