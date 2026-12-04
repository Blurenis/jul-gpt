"""Publish aggregate corpus descriptions without song texts or lyric excerpts."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import SPLITS, WORDS, key


def _distribution(values: list[int]) -> dict:
    if not values:
        return {"n": 0}
    array = np.asarray(values)
    stats = {f"p{q}": float(value) for q, value in zip(
        (10,25,50,75,90,95,99), np.percentile(array, (10,25,50,75,90,95,99)))}
    return {"n": len(values), "mean": float(array.mean()), "min": int(array.min()),
            "max": int(array.max()), **stats}


def _figures(out: Path, artists: Counter, metrics: dict, vocab: dict):
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 220, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.axisbelow": True})
    colors = {"broad_train": "#346983", "target_train": "#ad492d"}
    labels = {"broad_train": "Other artists, training", "target_train": "Jul, training"}
    fig, axis = plt.subplots(figsize=(7.1, 4.6), layout="constrained")
    top = artists.most_common(12)[::-1]
    if top:
        names, counts = zip(*top)
        bars = axis.barh(names, counts, color=["#ad492d" if n == "jul" else "#346983" for n in names])
        axis.bar_label(bars, padding=4, fontsize=8)
        axis.set_xlim(0, max(counts) * 1.18)
    axis.set(title="Most represented lead artists in the retained corpus", xlabel="Distinct song groups")
    axis.grid(axis="x", alpha=0.18)
    for extension in ("png","pdf"):
        fig.savefig(out / f"artist_frequency.{extension}")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.5), layout="constrained")
    for ax, metric, xlabel in zip(axes.flat[:3], ("words_per_song","lines_per_song","lines_per_stanza"),
            ("Words per song", "Nonempty lines per song", "Lines per blank-line-delimited stanza")):
        for split in colors:
            data = np.sort(metrics[split][metric])
            if len(data):
                ax.step(data, np.arange(1, len(data)+1)/len(data), where="post",
                        color=colors[split], linewidth=1.6, label=labels[split])
        ax.set(xscale="log", xlabel=xlabel, ylabel="Cumulative proportion", ylim=(0,1.02))
        ax.grid(alpha=0.18)
    axes.flat[0].legend(frameon=False, loc="upper left", fontsize=8)
    for split in colors:
        ranked = np.array(sorted(vocab[split].values(), reverse=True))
        if ranked.size:
            axes.flat[3].loglog(np.arange(1,len(ranked)+1), ranked/ranked.sum(), color=colors[split], lw=1.6)
    axes.flat[3].set(xlabel="Word type rank", ylabel="Relative word frequency")
    axes.flat[3].grid(alpha=0.18)
    for extension in ("png","pdf"):
        fig.savefig(out / f"training_distributions.{extension}")
    plt.close(fig)


def describe(data: Path, out: Path) -> dict:
    """Audit the split files, count corpus units and compare training distributions."""
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    artists, used_ids, used_groups = Counter(), set(), set()
    vocab, chars, metrics, split_info = {}, {}, {}, {}
    french_words = {"le","la","les","de","du","des","je","tu","et","il","on","nous","en","un","une","pas"}
    for split in SPLITS:
        totals = Counter()
        detailed = split in {"target_train","broad_train"}
        metrics[split] = {k: [] for k in ("words_per_song","lines_per_song","lines_per_stanza","characters_per_line")}
        if detailed:
            vocab[split], chars[split] = Counter(), Counter()
        hasher = hashlib.sha256()
        with (data/f"{split}.jsonl").open("rb") as stream:
            for line in stream:
                hasher.update(line)
                song = json.loads(line)
                if song["group"] in used_groups or song["id"] in used_ids:
                    raise ValueError(f"Duplicated group or source ID in {split}")
                used_groups.add(song["group"])
                used_ids.add(song["id"])
                artists[key(song["artist"])] += 1
                text = song["text"]
                word_tokens = WORDS.findall(text.casefold().replace("’","'"))
                lines = [line for line in text.splitlines() if line.strip()]
                stanzas = [s for s in re.split(r"\n\s*\n", text) if s.strip()]
                totals.update({"songs":1, "utf8_bytes":len(text.encode()), "characters":len(text),
                               "words":len(word_tokens), "nonempty_lines":len(lines), "stanzas":len(stanzas)})
                metrics[split]["words_per_song"].append(len(word_tokens))
                metrics[split]["lines_per_song"].append(len(lines))
                # Aggregate validation/test observations never fit a vocabulary or lexical profile.
                if detailed:
                    metrics[split]["characters_per_line"].extend(len(line) for line in lines)
                    metrics[split]["lines_per_stanza"].extend(s.count("\n")+1 for s in stanzas)
                    chars[split].update(text)
                    vocab[split].update(word_tokens)
                    if not french_words.intersection(word_tokens):
                        totals["no_common_french_function_word"] += 1
                    if len(stanzas) == 1:
                        totals["single_stanza"] += 1
        if hasher.hexdigest() != manifest["splits"][split]["sha256"]:
            raise ValueError(f"Hash mismatch for {split}")
        if totals["songs"] != manifest["splits"][split]["songs"]:
            raise ValueError(f"Song count mismatch for {split}")
        info = {**totals, **{k:_distribution(v) for k,v in metrics[split].items() if v}}
        if detailed:
            info.update({"word_types":len(vocab[split]), "character_types":len(chars[split]),
                         "hapax_word_types":sum(n==1 for n in vocab[split].values()),
                         "common_words":vocab[split].most_common(25),
                         "common_characters":chars[split].most_common(40)})
        split_info[split] = info
    with (out/"artist_frequency.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["normalized_lead_artist","retained_song_groups"])
        writer.writerows(sorted(artists.items(), key=lambda pair: (-pair[1], pair[0])))
    with (out/"corpus_counts.csv").open("w", encoding="utf-8", newline="") as stream:
        columns = ["songs","utf8_bytes","characters","words","nonempty_lines","stanzas"]
        writer = csv.writer(stream)
        writer.writerow(["split", *columns])
        for split, info in split_info.items():
            writer.writerow([split, *(info.get(col,0) for col in columns)])
    public = {"source_name": manifest["source_name"], "source_sha256":manifest["source_sha256"],
              "fingerprint": manifest["fingerprint"], "seed":manifest["seed"],
              "columns":manifest["columns"], "counts":manifest["counts"],
              "missing_by_column":manifest["missing_by_column"], "policy":manifest["policy"],
              "splits":split_info, "split_hashes":{s:manifest["splits"][s]["sha256"] for s in SPLITS},
              "lead_artist_count":len(artists), "top_artists":artists.most_common(20),
              "audit":{"unique_retained_ids":len(used_ids),"unique_retained_groups":len(used_groups)}}
    (out/"corpus_summary.json").write_text(json.dumps(public, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    _figures(out, artists, metrics, vocab)
    return public
