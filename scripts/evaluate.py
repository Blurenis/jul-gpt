"""Evaluate one frozen model on the fixed target test set and audit synthetic continuations."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from julgpt.baseline import CharacterNGram
from julgpt.evaluation import PROMPTS, fit_idf, read_rows, style_scores, summarize_lm, verify_split
from julgpt.overlap import audit_outputs


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def aggregate_audit(items, scanned):
    def mean(key):
        values = [item[key] for item in items if item[key] is not None]
        return sum(values) / len(values) if values else None
    return dict(training_pool_songs=scanned, outputs=len(items),
                flagged=sum(item["screening_flag"] for item in items),
                exact_continuations=sum(item["exact_continuation"] for item in items),
                near_duplicates=sum(item["near_duplicate"] for item in items),
                max_verbatim_chars=max(item["longest_verbatim_chars"] for item in items),
                max_normalized_words=max(item["longest_normalized_words"] for item in items),
                mean_word5_overlap=mean("unique_word5_overlap"),
                mean_max_song_jaccard=mean("max_song_word3_jaccard"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", choices=["baseline", "gpt"], required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--out", type=Path, required=True, help="Private directory (contains generated text)")
    p.add_argument("--exposure", choices=["target", "broad"], default=None,
                   help="Default inferred from checkpoint stage. Broad checks both pools.")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--max-characters", type=int, default=160,
                   help="Common upper length across tokenizers for descriptive metrics")
    p.add_argument("--prompt-count", type=int, default=len(PROMPTS), choices=range(1, len(PROMPTS) + 1))
    p.add_argument("--generation-seeds", type=int, nargs="+", default=[101, 202])
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=0.95)
    args = p.parse_args()
    started = time.perf_counter()
    if args.max_characters < 1 or args.max_new_tokens < 1 or len(set(args.generation_seeds)) != len(args.generation_seeds):
        p.error("positive generation limits and unique seeds are required")
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    fingerprint = manifest["fingerprint"]
    for split in ["target_test", "target_train"]:
        verify_split(args.data, manifest, split)
    test = list(read_rows(args.data / "target_test.jsonl"))
    trainpath = args.data / "target_train.jsonl"
    if args.model == "baseline":
        model = CharacterNGram.load(args.checkpoint)
        metadata = model.metadata
        token_contract = "unicode-scalars-and-EOS-v1"
        def score():
            return [model.score_song(r) for r in test]
        sample = model.generate
        lossless = True
    else:
        if not args.tokenizer:
            p.error("GPT scoring requires --tokenizer")
        import torch
        from julgpt.generation import generate
        from julgpt.tokenization import Tokenizer
        from julgpt.training import load_model, score_songs
        torch.set_num_threads(args.threads)
        tokenizer = Tokenizer.load(args.tokenizer)
        model, metadata = load_model(args.checkpoint, args.tokenizer, device=args.device)
        token_contract = metadata["tokenizer_sha256"]
        def score():
            return score_songs(model, tokenizer, test, batch_size=args.batch_size)
        def sample(prompt, **kwargs):
            return generate(model, tokenizer, prompt, **kwargs)
        lossless = all(tokenizer.decode(tokenizer.encode(r["text"])) == r["text"] for r in test)
    if metadata["dataset_fingerprint"] != fingerprint:
        raise ValueError("checkpoint dataset differs from evaluation manifest")
    stage = metadata["stage"]
    broad = (stage == "pretrain" or "pretrain" in metadata.get("lineage", []) or
             metadata.get("tokenizer_fit_split") == "broad_train")
    exposure = "broad" if broad else "target"
    if args.exposure == "target" and exposure == "broad":
        raise ValueError("broad-exposed checkpoint requires a broad training audit")
    exposure = args.exposure or exposure
    scores = score()
    lm = summarize_lm(scores, lossless)
    settings = dict(temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                    max_new_tokens=args.max_new_tokens)
    samples = []
    for prompt_id, prompt in enumerate(PROMPTS[:args.prompt_count]):
        for seed in args.generation_seeds:
            continuation = sample(prompt, seed=seed, **settings)
            samples.append(dict(prompt_id=prompt_id, prompt=prompt, generation_seed=seed,
                                synthetic=True, text=continuation, characters=len(continuation)))
    outputs = [s["text"] for s in samples]
    idf = fit_idf(row["text"] for row in read_rows(trainpath))
    style = style_scores([t[:args.max_characters] for t in outputs], [r["text"] for r in test], idf)
    audit = {}
    pools = ["target_train"] + (["broad_train"] if exposure == "broad" else [])
    for pool in pools:
        if pool == "broad_train":
            verify_split(args.data, manifest, pool)
        reports, scanned = audit_outputs(outputs, read_rows(args.data / f"{pool}.jsonl"))
        for sample_row, report in zip(samples, reports):
            sample_row.setdefault("overlap", {})[pool] = report
        audit[pool] = aggregate_audit(reports, scanned)
    safety_flags = sum(any(r["screening_flag"] for r in s["overlap"].values()) for s in samples)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = dict(dataset_fingerprint=fingerprint, model=args.model, seed=metadata.get("seed"), stage=stage,
                   token_contract=token_contract, test_split="target_test", language_model=lm,
                   generation=dict(**settings, max_characters=args.max_characters, prompts=args.prompt_count,
                                   seeds=args.generation_seeds, outputs=len(outputs), flagged=safety_flags,
                                   empty=sum(not t for t in outputs)), style=style, overlap=audit,
                   evaluation_seconds=time.perf_counter() - started)
    # Hash the checkpoint without loading its contents into memory.
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    summary["checkpoint_sha256"] = digest.hexdigest()
    for key in ["training_seconds", "training_tokens", "observed_contexts", "order", "strength",
                "model_config", "parameter_count", "lineage", "train_fraction", "tokenizer_fit_split",
                "training_songs", "train_config", "device_name", "parent_sha256", "parent_cost"]:
        if key in metadata:
            summary[key] = metadata[key]
    metrics_path = args.checkpoint.parent / "metrics.json"
    if args.model == "gpt" and metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics["dataset_fingerprint"] != fingerprint or metrics["stage"] != stage or metrics["seed"] != metadata["seed"]:
            raise ValueError("sibling cost metrics refer to another run")
        for key in ["elapsed_seconds", "update_seconds", "supervised_tokens", "peak_cuda_allocated_bytes",
                    "dense_positions", "best_step", "step"]:
            summary[key] = metrics[key]
        if "training_path_cost" in metrics:
            summary["training_path_cost"] = metrics["training_path_cost"]
        history = args.checkpoint.parent / "history.jsonl"
        if history.is_file():
            summary["learning_curve"] = list(read_rows(history))
    write_jsonl(args.out / "songs.jsonl", scores)
    write_jsonl(args.out / "samples.jsonl", samples)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(dict(stage=stage, seed=summary["seed"], language_model=lm,
                          flagged=safety_flags, output_directory=str(args.out)), indent=2))


if __name__ == "__main__":
    main()
