"""Generate an unlabelled small-vs-large capacity packet and an aggregate."""
import argparse
import json
from pathlib import Path
import random
import sys
from statistics import median
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from julgpt.evaluation import summarize_lm
from julgpt.generation import generate
from julgpt.overlap import audit_outputs
from julgpt.tokenization import Tokenizer
from julgpt.training import load_model
from julgpt.windows import fixed_probe, rows, score_songs

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "pilot", "large-checkpoint", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    data, d = args.data, args.out
    if (data / "target_test.jsonl").exists():
        parser.error("Use a train/validation directory without the test file.")
    d.mkdir(parents=True, exist_ok=True)
    if any((d / x).exists() for x in ("blind.private.json", "key.private.json", "verification.json")):
        parser.error("Choose a fresh output directory to protect existing results.")
    manifest = json.loads((data / "manifest.json").read_text())
    tokpath = data / "tokenizer.json"
    tok = Tokenizer.load(tokpath)
    spec = json.loads((ROOT / "reports" / "marseille-prompts.json").read_text())
    prompts = [(p, s) for p in spec["prompts"] for s in spec["generation_seeds"]]
    torch.set_num_threads(3)
    probe = fixed_probe(data / "target_val.jsonl", 79, manifest["splits"]["target_val"]["sha256"])
    summary, samples, meta_all = {}, {}, {}
    for label, path, expected in (
        ("small", args.pilot / "jul_only" / "finetune" / "last.pt", 742528),
        ("large", args.large_checkpoint, 3454464),
    ):
        model, meta = load_model(path, tokpath)
        assert model.parameter_count == expected and meta["seed"] == 11 and meta["lineage"] == ["matched"]
        assert meta["dataset_fingerprint"] == manifest["fingerprint"] and model.config.context_length == 128
        assert meta["checkpoint_cost"]["supervised_tokens"] == 819200
        meta_all[label] = meta
        val = summarize_lm(score_songs(model, tok, probe, batch_size=16), True)
        outputs, elapsed = [], []
        for p,s in prompts:
            start = time.perf_counter()
            outputs.append(generate(model, tok, p["prefix"], seed=s, temperature=.9, top_p=.95, max_new_tokens=32))
            elapsed.append(time.perf_counter() - start)
        flags = [x["screening_flag"] or x["exact_continuation"]
                 for x in audit_outputs(outputs, rows(data / "target_train.jsonl"))[0]]
        samples[label] = [None if f or not text.strip() else text for f,text in zip(flags,outputs)]
        summary[label] = dict(params=expected, validation=val, outputs=len(outputs), flagged=sum(flags),
                              empty=sum(not s.strip() for s in outputs), training_cost=meta["checkpoint_cost"],
                              median_inference_seconds=median(elapsed))
    a,b = meta_all["small"],meta_all["large"]
    assert a["train_config"] == b["train_config"]
    assert all(v==b["model_config"][k] for k,v in a["model_config"].items() if k not in {"d_model","n_layers"})
    first = args.pilot
    baseline = json.loads((first/"summary.json").read_text())["jul_only"]
    assert abs(baseline["validation"]["bits_per_byte"] - summary["small"]["validation"]["bits_per_byte"]) < 1e-8
    original = json.loads((first/"blind.private.json").read_text())
    original_key = json.loads((first/"key.private.json").read_text())
    assert samples["small"] == [next(x["text"] for x in row["items"] if original_key[x["id"]]=="jul_only") for row in original]
    rng = random.Random(9352)
    key, packet = {}, []
    for i,(p,s) in enumerate(prompts):
        labels = sorted(samples)
        rng.shuffle(labels)
        items = []
        for j,label in enumerate(labels):
            identifier = f"{p['id']}-{s}-{j+1}"
            key[identifier] = label
            items.append({"id":identifier,"text":samples[label][i]})
        packet.append(dict(prompt=p,seed=s,items=items))
    for name,payload in (("blind.private.json",packet),("key.private.json",key),("verification.json",summary)):
        tmp = d/(name+".tmp")
        tmp.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
        tmp.replace(d/name)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
