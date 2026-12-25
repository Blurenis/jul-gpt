"""Evaluate finishing a line and explicitly stopping, on validation only."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from statistics import median

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from julgpt.evaluation import summarize_lm
from julgpt.generation import generate
from julgpt.model import summed_nll
from julgpt.overlap import audit_outputs
from julgpt.tokenization import Tokenizer
from julgpt.training import load_model
from julgpt.windows import fixed_probe, line_cuts, line_example, padded_batch, rows, score_songs


@torch.inference_mode()
def conditional_score(model, tokenizer, probe):
    examples, song_ids, songs = [], [], 0
    for row in probe:
        text = row["text"]
        by_line = {}
        for start, cut in line_cuts(text):
            by_line.setdefault(start, []).append((start, cut))
        rng = random.Random(hashlib.sha256(str(row["id"]).encode()).digest())
        starts = sorted(by_line)
        rng.shuffle(starts)
        found = []
        for pos in starts:
            cut = rng.choice(by_line[pos])
            example = line_example(text, cut, tokenizer, model.config.context_length, 32, stop_at_line=True)
            if example is not None:
                found.append(example)
            if len(found) == 2:
                break
        songs += bool(found)
        examples.extend(found)
        song_ids.extend([str(row["id"])] * len(found))
    if not examples:
        raise ValueError("No line continuations fit the held-out validation probe.")
    total, tokens = 0.0, 0
    for i in range(0, len(examples), 16):
        xs, ys = padded_batch(examples[i:i + 16], tokenizer.pad_id, "cpu")
        total += float(summed_nll(model(xs), ys))
        tokens += int((ys != -100).sum())
    # For the same true suffix, replace only the prompt with a different
    # song's prompt of the same encoded length. The positional indices and
    # teacher-forced suffix stay unchanged in the paired comparison.
    by_length = defaultdict(list)
    sizes = [labels.count(-100) for _, labels in examples]
    for i, size in enumerate(sizes):
        by_length[size].append(i)
    rng = random.Random(48715)
    true, decoy = [], []
    for i, ((xs, ys), size) in enumerate(zip(examples, sizes)):
        alternatives = [j for j in by_length[size] if song_ids[j] != song_ids[i]
                        and examples[j][0][:size + 1] != xs[:size + 1]]
        if alternatives:
            j = rng.choice(alternatives)
            true.append((xs, ys))
            decoy.append((examples[j][0][:size + 1] + xs[size + 1:], ys))
    def nlls(batch):
        x, y = padded_batch(batch, tokenizer.pad_id, "cpu")
        return torch.nn.functional.cross_entropy(model(x).float().transpose(1, 2), y,
                                                   reduction="none", ignore_index=-100).sum(1).tolist()
    margin, wins, paired_tokens = 0.0, 0, 0
    for i in range(0, len(true), 16):
        a,b = true[i:i + 16], decoy[i:i + 16]
        for x,y, (_, labels) in zip(nlls(a), nlls(b), a):
            margin += y - x
            wins += x < y
            paired_tokens += sum(t != -100 for t in labels)
    return {"songs": songs, "examples": len(examples), "targets": tokens, "nats_per_target": total / tokens,
            "paired_prompt_examples": len(true), "true_prompt_wins": wins,
            "decoy_minus_true_nats_per_target": margin / paired_tokens if paired_tokens else None}


@torch.inference_mode()
def contrast_score(model, tok):
    pairs = json.loads((ROOT / "reports" / "line-contrast.json").read_text(encoding="utf-8"))
    scores = []
    for (p, right), (q, swapped) in pairs:
        def score(prompt, tail):
            head, labels = tok.encode(prompt), tok.encode(tail)
            xs = [tok.bos_id, *head, *labels[:-1]]
            ys = [-100] * len(head) + labels
            if len(xs) > model.config.context_length or not labels:
                raise ValueError("Invalid contrast data.")
            inp, target = padded_batch([(xs,ys)], tok.pad_id, "cpu")
            return float(summed_nll(model(inp), target)) / len(labels)
        scores.extend([score(p, swapped) - score(p, right), score(q, right) - score(q, swapped)])
    return {"prompts": len(scores), "preferred_coherent": sum(s > 0 for s in scores),
            "mean_decoy_minus_true_nats_per_token": sum(scores) / len(scores)}


def compare(data, previous, run, out):
    if (data / "target_test.jsonl").exists():
        raise ValueError("Use a train/validation directory without the test file.")
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    tokpath = data / "tokenizer.json"
    tok = Tokenizer.load(tokpath)
    probe = fixed_probe(data / "target_val.jsonl", 79, manifest["splits"]["target_val"]["sha256"])
    rubric = json.loads((ROOT / "reports" / "marseille-prompts.json").read_text(encoding="utf-8"))
    prompts = [(p, seed) for p in rubric["prompts"] for seed in rubric["generation_seeds"]]
    result, samples, contracts = {}, {}, []
    torch.set_num_threads(3)
    for arm, expected, checkpoint in (("continuation", "line_continuation", previous),
                                       ("stop", "line_stop", run / "stop" / "last.pt")):
        model, meta = load_model(checkpoint, tokpath)
        config = dict(meta["train_config"])
        objective = config.pop("objective", "uniform")
        if (objective != expected or meta["stage"] != "finetune" or meta["seed"] != 11
                or meta["dataset_fingerprint"] != manifest["fingerprint"] or meta["train_split"] != "target_train"):
            raise ValueError("Incompatible checkpoint lineage, setup or objective.")
        contracts.append((meta["parent_sha256"], meta["lineage"], meta["model_config"], config,
                          meta["checkpoint_cost"]["supervised_tokens"], meta["tokenizer_sha256"]))
        lm = summarize_lm(score_songs(model, tok, probe, batch_size=16), True)
        conditional = conditional_score(model, tok, probe)
        generated, elapsed, stopping = [], [], []
        for p, seed in prompts:
            start = time.perf_counter()
            info = {}
            generated.append(generate(model, tok, p["prefix"], seed=seed, temperature=.9, top_p=.95,
                                      max_new_tokens=32, telemetry=info))
            stopping.append(info)
            elapsed.append(time.perf_counter() - start)
        audit, _ = audit_outputs(generated, rows(data / "target_train.jsonl"))
        flags = [x["screening_flag"] or x["exact_continuation"] for x in audit]
        samples[arm] = [None if flags[i] or not x.strip() else x for i, x in enumerate(generated)]
        result[arm] = {"validation": lm, "line_validation": conditional, "parameters": model.parameter_count,
                       "positions": meta["checkpoint_cost"]["supervised_tokens"],
                       "positions_in_finetune": meta["checkpoint_cost"]["supervised_tokens"]
                       - meta["parent_cost"]["supervised_tokens"],
                       "train_seconds_finetune": meta["checkpoint_cost"]["elapsed_seconds"]
                       - meta["parent_cost"]["elapsed_seconds"], "inference_median_seconds": median(elapsed),
                       "outputs": len(generated), "flagged": sum(flags),
                       "eos": sum(x["stop_reason"] == "eos" for x in stopping),
                       "nonempty_single_line_eos": sum(bool(text.strip()) and len(text.strip().splitlines()) == 1
                           and x["stop_reason"] == "eos" for text, x in zip(generated, stopping)),
                       "median_generated_tokens": median(x["generated_tokens"] for x in stopping),
                       "semantic_contrast": contrast_score(model, tok),
                       "empty": sum(not x.strip() for x in generated)}
    if contracts[0] != contracts[1] or not contracts[0][0]:
        raise ValueError("Models must share parent, architecture, tokenizer and supervised budget.")
    rng = random.Random(60351)
    packet, key = [], {}
    for i, (p, seed) in enumerate(prompts):
        arms = sorted(samples)
        rng.shuffle(arms)
        items = []
        for j, arm in enumerate(arms):
            identifier = f"{p['id']}-{seed}-{j + 1}"
            key[identifier] = arm
            items.append({"id": identifier, "text": samples[arm][i]})
        packet.append({"prompt": p, "seed": seed, "items": items})
    out.mkdir(parents=True, exist_ok=True)
    for name, value in (("blind.private.json", packet), ("key.private.json", key), ("verification.json", result)):
        temporary = out / (name + ".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(out / name)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "previous", "run", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    a = parser.parse_args()
    if any((a.out / x).exists() for x in ("blind.private.json", "key.private.json", "verification.json")):
        parser.error("Choose a fresh output directory to protect existing results.")
    print(json.dumps(compare(a.data, a.previous, a.run, a.out), indent=2))


if __name__ == "__main__":
    main()
