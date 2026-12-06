"""Small fixed-token supervised pilot; uses only original examples and train/validation."""
import argparse
import csv
import json
from pathlib import Path
import random
from statistics import median
import sys
import time
from collections import Counter

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from julgpt.evaluation import summarize_lm
from julgpt.generation import generate
from julgpt.model import summed_nll
from julgpt.overlap import audit_outputs
from julgpt.tokenization import Tokenizer, file_hash
from julgpt.training import TrainConfig, initialize_runtime, load_model, new_optimizer
from julgpt.windows import LineContinuationIndex, fixed_probe, padded_batch, rows, score_songs

SIZE, BATCH, STEPS = 128, 8, 100
BUDGET = SIZE * BATCH
DECODE = dict(seed=0, temperature=.9, top_p=.95, max_new_tokens=32)


def synthetic_banks(path, tok):
    banks = {"courant": [], "argot": []}
    prompts = set()
    with path.open(encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream, delimiter="\t"):
            group, head, tail = (record[k] for k in ("registre", "amorce", "suite"))
            if not head.strip() or head in prompts or not tail.startswith(" ") or not tail.strip():
                raise ValueError("Synthetic rows need unique prompts and nonempty continuations.")
            prompts.add(head)
            x, y = tok.encode(head), [*tok.encode(tail), tok.eos_id]
            if not 0 < len(x) < SIZE or len(x) + len(y) > SIZE:
                raise ValueError("Synthetic example does not fit the model.")
            banks[group].append(([tok.bos_id, *x, *y[:-1]], [-100] * len(x) + y))
    if any(len(bank) != 20 for bank in banks.values()):
        raise ValueError("Expected 20 independent prompts per register.")
    return banks, prompts


def examples_at_budget(draw, quota):
    """Fill exactly, without supervising a prompt or adding a false EOS."""
    while quota:
        x, y = draw(quota)
        offset = y.count(-100)
        take = min(len(y) - offset, quota)
        if take <= 0 or len(x) != len(y):
            raise ValueError("Invalid example for token budgeting.")
        stop = offset + take
        yield x[:stop], y[:stop]
        quota -= take


def fixed_metrics(model, tok, val, probes, train):
    model.eval()
    lm = summarize_lm(score_songs(model, tok, val, batch_size=16), True)
    outputs, stats = {}, {}
    for group, items in probes.items():
        timing, texts = [], []
        for p, seed in items:
            start = time.perf_counter()
            cfg = {**DECODE, "seed": seed}
            texts.append(generate(model, tok, p["prefix"], **cfg))
            timing.append(time.perf_counter() - start)
        flags = [x["screening_flag"] or x["exact_continuation"]
                 for x in audit_outputs(texts, rows(train))[0]]
        outputs[group] = [None if flag or not t.strip() else t for t, flag in zip(texts, flags)]
        c = Counter(t for t in outputs[group] if t)
        stats[group] = dict(outputs=len(texts), flagged=sum(flags), empty=sum(not t.strip() for t in texts),
                            identical_pairs=sum(n*(n-1)//2 for n in c.values()),
                            median_seconds=median(timing))
    return dict(validation=lm, generation=stats), outputs


def train_arm(name, parent, tokpath, index, banks, out):
    cpu = torch.device("cpu")
    model, meta = load_model(parent, tokpath)
    cfg = TrainConfig(steps=STEPS, batch_size=BATCH, learning_rate=.00015, warmup=10, amp=False)
    initialize_runtime(1709, cpu, 4)
    model.train()
    optimizer = new_optimizer(model, cfg)
    real, synthetic, shuffle = (random.Random(s) for s in (8134, 4589, 9420))
    total, dense, history = Counter(), 0, []
    start = time.perf_counter()
    for step in range(1, STEPS+1):
        for group in optimizer.param_groups:
            group["lr"] = cfg.lr(step)
        quotas = {"courant": 64, "argot": 64} if name == "mixed" else {}
        quotas["real"] = BUDGET - sum(quotas.values())
        examples = list(examples_at_budget(lambda q: index.example(real, SIZE, q), quotas["real"]))
        for register in banks:
            examples.extend(examples_at_budget(lambda q: synthetic.choice(banks[register]), quotas.get(register, 0)))
        shuffle.shuffle(examples)
        optimizer.zero_grad(set_to_none=True)
        nll = 0.
        for i in range(0, len(examples), BATCH):
            x, y = padded_batch(examples[i:i + BATCH], index.tokenizer.pad_id, cpu)
            dense += x.numel()
            loss = summed_nll(model(x), y)
            (loss / BUDGET).backward()
            nll += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip, error_if_nonfinite=True)
        optimizer.step()
        total.update(quotas)
        if step % 25 == 0:
            history.append(dict(step=step, nats_per_target=nll / BUDGET))
            print(name, history[-1], flush=True)
    stats = dict(targets=dict(total), dense_positions=dense, seconds=time.perf_counter()-start, history=history)
    torch.save({"model": model.state_dict()}, out / f"{name}.private.pt")
    return model, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "parent", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    a = parser.parse_args()
    if (a.data / "target_test.jsonl").exists():
        parser.error("Do not mount the official test.")
    a.out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((a.data / "manifest.json").read_text(encoding="utf-8"))
    tokpath = a.data / "tokenizer.json"
    tok = Tokenizer.load(tokpath)
    _, meta = load_model(a.parent, tokpath)
    if (meta["stage"] != "finetune" or meta["train_config"].get("objective") != "line_stop"
            or meta["model_config"]["context_length"] != SIZE or tok.vocab_size != 1024
            or meta["dataset_fingerprint"] != manifest["fingerprint"] or meta["seed"] != 11):
        raise ValueError("Expected the BPE 1,024 checkpoint from the line-stop pilot.")
    train = a.data / "target_train.jsonl"
    val = fixed_probe(a.data / "target_val.jsonl", 79, manifest["splits"]["target_val"]["sha256"])
    if len(val) != 79:
        raise ValueError("Expected 79 validation songs.")
    path = ROOT / "reports" / "synthetic-continuations.train.tsv"
    banks, seen = synthetic_banks(path, tok)
    probes = {}
    for group, file in (("historical", "marseille-prompts.json"), ("slang", "bpe-argot-prompts.json"),
                        ("fresh", "synthetic-probes.json")):
        spec = json.loads((ROOT / "reports" / file).read_text(encoding="utf-8"))
        if any(p["prefix"] in seen for p in spec["prompts"]):
            raise ValueError("Training prompts must not occur in the evaluation.")
        probes[group] = [(p, seed) for p in spec["prompts"] for seed in spec["generation_seeds"]]
    all_stats, samples = {}, {}
    index = LineContinuationIndex(train, tok, 1, 42, manifest["splits"]["target_train"]["sha256"],
                                  stop_at_line=True)
    try:
        for name in ("control", "mixed"):
            model, stats = train_arm(name, a.parent, tokpath, index, banks, a.out)
            metrics, samples[name] = fixed_metrics(model, tok, val, probes, train)
            all_stats[name] = dict(training=stats, **metrics)
    finally:
        index.close()
    rng = random.Random(90113)
    packet, key = [], {}
    for group, cases in probes.items():
        for i, (p, seed) in enumerate(cases):
            names = sorted(samples)
            rng.shuffle(names)
            items = []
            for j, name in enumerate(names):
                label = f"{p['id']}-{seed}-{j+1}"
                items.append(dict(id=label,text=samples[name][group][i]))
                key[label] = name
            packet.append(dict(group=group, prompt=p, seed=seed, items=items))
    aggregate = dict(test_used=False, train_rows=len(seen), parent_sha256=file_hash(a.parent),
                     training_file_sha256=file_hash(path),
                     decode={k:v for k,v in DECODE.items() if k != "seed"}, arms=all_stats)
    for name, info in (("blind.private", packet), ("key.private", key), ("aggregate", aggregate)):
        (a.out / f"{name}.json").write_text(json.dumps(info, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
