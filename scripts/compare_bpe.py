"""Compare BPE sizes with a fixed supervised-token budget on JuL validation."""
import argparse
import json
from pathlib import Path
import random
from statistics import median
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from julgpt.evaluation import paired_uncertainty, summarize_lm
from julgpt.generation import generate
from julgpt.overlap import audit_outputs
from julgpt.tokenization import Tokenizer, file_hash
from julgpt.training import load_model
from julgpt.windows import fixed_probe, rows, score_songs


def expect(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "control", "candidate", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    data, out = args.data, args.out
    expect(not (data / "target_test.jsonl").exists(), "Do not mount the official test.")
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    train = data / "target_train.jsonl"
    train_sha = file_hash(train)
    expect(train_sha == manifest["splits"]["target_train"]["sha256"], "Unexpected target train hash.")
    val = fixed_probe(data / "target_val.jsonl", 79, manifest["splits"]["target_val"]["sha256"])
    expect(len(val) == 79, "Expected 79 validation songs.")
    specpaths = {"historical": ROOT / "reports" / "marseille-prompts.json",
                 "slang": ROOT / "reports" / "bpe-argot-prompts.json"}
    probes = []
    for group, specpath in specpaths.items():
        spec = json.loads(specpath.read_text(encoding="utf-8"))
        probes.extend((group, p, seed) for p in spec["prompts"] for seed in spec["generation_seeds"])
    decode = {"temperature": .9, "top_p": .95, "max_new_tokens": 32}
    torch.set_num_threads(3)
    results, samples, contracts, per_song = {}, {}, {}, {}
    for size, run, tokpath in ((1024, args.control, data / "tokenizer.json"),
                                (2048, args.candidate, args.candidate / "tokenizer.json")):
        tok = Tokenizer.load(tokpath)
        expect(tok.kind == "byte_bpe" and tok.vocab_size == size
               and tok.metadata.get("fit_split") == "target_train"
               and tok.metadata.get("source_sha256") == train_sha, "Unexpected tokenizer.")
        stages = []
        for stage, steps, positions in (("matched", 600, 614400), ("finetune", 200, 819200)):
            model, meta = load_model(run / stage / "last.pt", tokpath)
            expect(meta["stage"] == stage and meta["seed"] == 11 and meta["train_split"] == "target_train"
                   and meta["validation_split"] == "target_val" and meta.get("train_fraction", 1.0) == 1
                   and meta["dataset_fingerprint"] == manifest["fingerprint"]
                   and meta["train_config"]["steps"] == steps
                   and meta["train_config"].get("objective", "uniform") == "uniform"
                   and meta["checkpoint_cost"]["supervised_tokens"] == positions
                   and model.config.context_length == 128, f"Incompatible arm: {size}/{stage}")
            lineage = [] if stage == "matched" else ["matched"]
            parent = None if stage == "matched" else file_hash(run / "matched" / "last.pt")
            expect(meta["lineage"] == lineage and meta["parent_sha256"] == parent, "Wrong parent.")
            stages.append((meta["train_config"], {k: v for k, v in meta["model_config"].items() if k != "vocab_size"}))
        contracts[size] = stages
        expect(all(tok.decode(tok.encode(row["text"])) == row["text"] for row in val),
               "Tokenizer must be lossless on validation.")
        per_song[size] = score_songs(model, tok, val, batch_size=16)
        lm = summarize_lm(per_song[size], True)
        texts, elapsed, token_counts = [], [], []
        for _, prompt, seed in probes:
            start = time.perf_counter()
            info = {}
            texts.append(generate(model, tok, prompt["prefix"], seed=seed, telemetry=info, **decode))
            elapsed.append(time.perf_counter() - start)
            token_counts.append(info["generated_tokens"])
        flags = [x["screening_flag"] or x["exact_continuation"] for x in audit_outputs(texts, rows(train))[0]]
        samples[size] = [None if flag or not s.strip() else s for flag, s in zip(flags, texts)]
        generated = {}
        for group in specpaths:
            ids = [i for i, (g, _, _) in enumerate(probes) if g == group]
            generated[group] = {"outputs": len(ids), "flagged": sum(flags[i] for i in ids),
                                "empty": sum(not texts[i].strip() for i in ids),
                                "median_output_utf8_bytes": median(len(texts[i].encode("utf-8")) for i in ids),
                                "median_output_tokens": median(token_counts[i] for i in ids),
                                "median_seconds_generation": median(elapsed[i] for i in ids)}
        results[str(size)] = {"parameters": model.parameter_count, "validation": lm,
                              "generation": generated, "training_cost": meta["checkpoint_cost"]}
    expect(contracts[1024] == contracts[2048], "Training configuration or model backbone differs.")
    expect(results["2048"]["parameters"] - results["1024"]["parameters"] == 1024 * model.config.d_model,
           "Parameter increase must be confined to tied vocabulary embeddings.")
    rng = random.Random(9714)
    key, packet = {}, []
    for i, (group, p, seed) in enumerate(probes):
        order = sorted(samples)
        rng.shuffle(order)
        items = []
        for j, size in enumerate(order):
            name = f"{p['id']}-{seed}-{j + 1}"
            key[name] = str(size)
            items.append({"id": name, "text": samples[size][i]})
        packet.append({"group": group, "prompt": p, "seed": seed, "items": items})
    summary = {"test_used": False, "decode": decode,
               "prompt_sha256": {g: file_hash(p) for g, p in specpaths.items()},
               "delta_bpb_2048_minus_1024": paired_uncertainty([per_song[1024]], [per_song[2048]], 5000, 407),
               "arms": results}
    for name, value in (("blind.private.json", packet), ("key.private.json", key), ("aggregate.json", summary)):
        temporary = out / (name + ".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(out / name)


if __name__ == "__main__":
    main()
