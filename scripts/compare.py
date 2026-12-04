"""Compare frozen runs on identical held-out songs; publish aggregate metrics only."""

import argparse
import csv
import itertools
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from julgpt.evaluation import paired_uncertainty, read_rows


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def load_runs(specs):
    runs = defaultdict(dict)
    references = {}
    settings = None
    for spec in specs:
        label, separator, path = spec.partition("=")
        if not label or not separator:
            raise ValueError("use --run LABEL=EVALUATION_DIRECTORY")
        root = Path(path)
        summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        scores = list(read_rows(root / "songs.jsonl"))
        gen = {k: v for k, v in summary["generation"].items() if k not in {"flagged", "empty"}}
        shared = (summary["dataset_fingerprint"], gen, {r["id"]: r["bytes"] for r in scores})
        if settings is not None and settings != shared:
            raise ValueError("runs differ in corpus, target songs or decoding protocol")
        settings = shared
        signature = tuple(summary.get(k) for k in ("stage", "lineage", "token_contract", "model_config",
                                                    "train_fraction", "train_config", "order", "strength"))
        if references.setdefault(label, signature) != signature:
            raise ValueError(f"{label} mixes different experimental configurations")
        seed = summary["seed"]
        if seed in runs[label]:
            raise ValueError(f"duplicate {label} training seed {seed}")
        runs[label][seed] = (summary, scores)
    return runs


def align(left, right):
    if set(left) == {None}:
        return [left[None][1]] * len(right), [right[k][1] for k in right]
    if set(right) == {None}:
        return [left[k][1] for k in left], [right[None][1]] * len(left)
    if left.keys() != right.keys():
        return None
    return [left[s][1] for s in left], [right[s][1] for s in left]


def plot_results(out, rows, pairs, runs):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.bbox": "tight"})
    eligible = [r for r in rows if r["mean_bpb"] is not None]
    if eligible:
        fig, ax = plt.subplots(figsize=(max(5, len(eligible) * 1.3), 3.8))
        x = np.arange(len(eligible))
        dots = [r["mean_bpb"] for r in eligible]
        low = [max(0, r["mean_bpb"] - r["song_ci95_low"]) for r in eligible]
        high = [max(0, r["song_ci95_high"] - r["mean_bpb"]) for r in eligible]
        ax.errorbar(x, dots, yerr=[low, high], fmt="o", capsize=4, color="#115773")
        ax.set(xticks=x, xticklabels=[r["model"] for r in eligible], ylabel="Bits per UTF-8 byte",
               title="Held-out songs · 95% song-bootstrap intervals")
        ax.set_xlim(-0.5, len(eligible) - 0.5)
        ax.grid(axis="y", alpha=0.25)
        fig.savefig(out / "test_bpb.pdf"); fig.savefig(out / "test_bpb.png", dpi=180); plt.close(fig)
    histories = {name: [s.get("learning_curve", []) for s, _ in seeds.values()] for name, seeds in runs.items()}
    if any(any(lines) for lines in histories.values()):
        fig, (a, b) = plt.subplots(1, 2, sharey=True, figsize=(9, 3.5))
        for i, (name, lines) in enumerate(histories.items()):
            for j, points in enumerate(lines):
                if not points:
                    continue
                for ax, key in [(a, "train_loss"), (b, "val_loss")]:
                    ax.plot([p["tokens"] for p in points], [p[key] for p in points],
                            color=plt.get_cmap("tab10")(i % 10), marker=".", linewidth=1.2, alpha=0.75,
                            label=name if j == 0 else None)
        for ax, title in [(a, "Training"), (b, "Validation")]:
            ax.set(title=title, xlabel="Supervised tokens in final stage")
            ax.grid(axis="y", alpha=0.25)
            ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 4))
        a.set_ylabel("Cross-entropy (nats per model token)")
        b.legend(fontsize=8); fig.tight_layout()
        fig.savefig(out / "learning_curves.pdf"); fig.savefig(out / "learning_curves.png", dpi=180); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, help="LABEL=DIR; repeat the label for each training seed")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=7123)
    args = parser.parse_args()
    runs = load_runs(args.run)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, comparisons, per_seed = [], [], []
    for label, seeds in runs.items():
        summaries = [s for s, _ in seeds.values()]
        scores = [rows for _, rows in seeds.values()]
        bpbs = [s["language_model"]["bits_per_byte"] for s in summaries]
        eligible = all(v is not None for v in bpbs)
        ci = {}
        if eligible:
            zero = [[dict(r, nll=0.0) for r in run] for run in scores]
            ci = paired_uncertainty(zero, scores, args.draws, args.seed)
        def average(*keys):
            values = []
            for summary in summaries:
                v = summary
                for key in keys:
                    v = v.get(key) if isinstance(v, dict) else None
                values.append(v)
            return mean(values)
        rows.append(dict(model=label, runs=len(seeds), songs=summaries[0]["language_model"]["songs"],
                         mean_bpb=mean(bpbs) if eligible else None,
                         seed_sd_bpb=statistics.stdev(bpbs) if eligible and len(bpbs) > 1 else None,
                         song_ci95_low=ci.get("ci95_low"), song_ci95_high=ci.get("ci95_high"),
                         mean_token_ppl=average("language_model", "token_perplexity"),
                         token_contract=summaries[0]["token_contract"],
                         word_js_bits=average("style", "word_js_bits"), char3_js_bits=average("style", "char3_js_bits"),
                         tfidf_cosine=average("style", "tfidf_centroid_cosine"),
                         distinct_1=average("style", "generated", "distinct_1"),
                         distinct_2=average("style", "generated", "distinct_2"),
                         flagged_outputs=sum(s["generation"]["flagged"] for s in summaries),
                         total_outputs=sum(s["generation"]["outputs"] for s in summaries),
                         final_stage_training_tokens=average("supervised_tokens") or average("training_tokens"),
                         final_stage_seconds=average("elapsed_seconds") or average("training_seconds"),
                         training_path_tokens=average("training_path_cost", "supervised_tokens") or average("training_tokens"),
                         training_path_seconds=average("training_path_cost", "elapsed_seconds") or average("training_seconds"),
                         mean_peak_cuda_bytes=average("peak_cuda_allocated_bytes")))
        for summary in summaries:
            per_seed.append(dict(model=label, **{k: v for k, v in summary.items() if k != "model"}))
    for first, second in itertools.combinations(runs, 2):
        joined = align(runs[first], runs[second])
        eligible = all(s["language_model"]["lossless"] for name in (first, second) for s, _ in runs[name].values())
        if joined and eligible:
            comparisons.append(dict(first=first, second=second, **paired_uncertainty(*joined, args.draws, args.seed)))
    write_table(args.out / "models.csv", rows)
    if comparisons:
        write_table(args.out / "paired_bpb.csv", comparisons)
    aggregate = dict(models=rows, paired_bpb=comparisons, per_seed=per_seed,
                     uncertainty="Percentile song bootstrap conditional on observed training seeds. Delta = second minus first.")
    (args.out / "comparison.json").write_text(json.dumps(aggregate, indent=2, allow_nan=False), encoding="utf-8")
    plot_results(args.out, rows, comparisons, runs)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
