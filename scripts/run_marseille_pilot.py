"""Run three matched validation-only arms; keep all generated text local."""
import argparse
import json
from pathlib import Path
import random
import sys

import torch
from filelock import FileLock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from julgpt.evaluation import summarize_lm
from julgpt.generation import generate
from julgpt.overlap import audit_outputs
from julgpt.tokenization import Tokenizer, file_hash
from julgpt.training import load_model, train
from julgpt.windows import fixed_probe, rows, score_songs

ROOT = Path(__file__).resolve().parents[1]
# Use the regional manifest for the JuL-only arm; neither stage reads broad rows.
ARMS = {"jul_only": ("marseille", "matched"), "other_rap": ("other_rap", "pretrain"),
        "marseille": ("marseille", "pretrain")}


def load_contract(variants):
    contracts = []
    for arm in ("marseille", "other_rap"):
        d = variants / arm
        if (d / "target_test.jsonl").exists():
            raise ValueError("The official test must not be present.")
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        if m["arm"] != arm:
            raise ValueError("The variant identity does not match its directory.")
        tok = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
        tok.pop("metadata")
        targets = [m["splits"][s]["sha256"] for s in ("target_train", "target_val")]
        contracts.append((m["canonical_fingerprint"], m["canonical_tokenizer_sha256"], tok, targets))
    if contracts[0] != contracts[1]:
        raise ValueError("The variants must share the exact target partitions and token mapping.")


def run(variants, config, output, seed, smoke):
    load_contract(variants)
    output.mkdir(parents=True, exist_ok=True)
    spec = ROOT / "reports/marseille-prompts.json"
    rubric = json.loads(spec.read_text(encoding="utf-8"))
    prompts = [(p, s) for p in rubric["prompts"] for s in rubric["generation_seeds"]]
    if smoke:
        prompts = prompts[:2]
    result = {}
    batches = {}
    for label, (variant, first_stage) in ARMS.items():
        data = variants / variant
        tokenpath = data / "tokenizer.json"
        manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
        prefix = output / label
        initial = None
        for stage in (first_stage, "finetune"):
            runpath = prefix / stage
            metrics_path = runpath / "metrics.json"
            if not metrics_path.exists():
                train(stage=stage, data=data, tokenizer_path=tokenpath, config_path=config,
                      out=runpath, seed=seed, device_name="cpu", init=initial,
                      resume=(runpath / "last.pt").exists())
            initial = runpath / "last.pt"
        tok = Tokenizer.load(tokenpath)
        model, meta = load_model(initial, tokenpath)
        if (meta["dataset_fingerprint"] != manifest["fingerprint"] or meta["lineage"] != [first_stage]
                or meta["seed"] != seed):
            raise ValueError("Checkpoint lineage, variant or seed mismatch.")
        probe = fixed_probe(data / "target_val.jsonl", 79, manifest["splits"]["target_val"]["sha256"])
        torch.set_num_threads(3)
        lm = summarize_lm(score_songs(model, tok, probe, batch_size=16), True)
        samples = [generate(model, tok, p["prefix"], seed=s, temperature=.9, top_p=.95,
                            max_new_tokens=32) for p, s in prompts]
        audits = [audit_outputs(samples, rows(data / f"{split}.jsonl"))[0]
                  for split in (("target_train",) if first_stage == "matched" else ("target_train", "broad_train"))]
        flags = [any(part[j]["screening_flag"] or part[j]["exact_continuation"] for part in audits)
                 for j in range(len(samples))]
        empty = [not sample.strip() for sample in samples]
        result[label] = {"validation": lm, "params": model.parameter_count,
                         "positions": meta["checkpoint_cost"]["supervised_tokens"],
                         "outputs": len(samples), "flagged": sum(flags), "empty": sum(empty)}
        batches[label] = [None if flags[i] or empty[i] else v for i, v in enumerate(samples)]
    if len({(x["positions"], x["params"]) for x in result.values()}) != 1:
        raise ValueError("The comparison must use identical architecture and update budgets.")
    key, queue = {}, []
    rng = random.Random(7271)
    for i, (p, s) in enumerate(prompts):
        labels = list(ARMS)
        rng.shuffle(labels)
        items = []
        for j, label in enumerate(labels):
            item_id = f"{p['id']}-{s}-{j+1}"
            key[item_id] = label
            items.append({"id": item_id, "text": batches[label][i]})
        queue.append({"prompt": p, "seed": s, "items": items})
    for name, value in (("blind.private.json", queue), ("key.private.json", key), ("summary.json", result)):
        temporary = output / (name + ".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(output / name)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("variants", "config", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    # Bind an output directory to its setup so completed checkpoints cannot be mixed
    # after changing the config, mode, variants, or frozen prompts.
    protocol = {"config_sha256": file_hash(a.config), "seed": a.seed, "smoke": a.smoke,
                "prompt_sha256": file_hash(ROOT / "reports/marseille-prompts.json"),
                "manifests": {arm: file_hash(a.variants / arm / "manifest.json")
                              for arm in ("marseille", "other_rap")}}
    with FileLock(a.out / ".pilot.lock", timeout=0):
        record = a.out / "protocol.json"
        if record.exists() and json.loads(record.read_text(encoding="utf-8")) != protocol:
            parser.error("Use a fresh output directory for a different protocol.")
        record.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
        result = run(a.variants, a.config, a.out, a.seed, a.smoke)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
