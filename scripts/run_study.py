"""Reproduce the fixed-budget arms on an already prepared, fingerprinted corpus."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def call(script, *args):
    command = [sys.executable, str(ROOT / "scripts" / script), *map(str, args)]
    print(subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    p.add_argument("--out", type=Path, default=Path("runs/pilot"))
    p.add_argument("--report", type=Path, default=Path("results/pilot"))
    p.add_argument("--tokenizer", type=Path, default=Path("runs/tokenizers/byte_bpe.json"))
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    p.add_argument("--phase", choices=["train", "evaluate", "all"], default="all")
    p.add_argument("--skip-half", action="store_true", help="Omit the data-size sensitivity arm.")
    p.add_argument("--allow-experimental-split", action="store_true",
                   help="Allow a noncanonical dataset for a synthetic smoke run.")
    p.add_argument("--resume", action="store_true", help="Verify and resume existing GPT runs.")
    a = p.parse_args()
    if len(set(a.seeds)) != len(a.seeds):
        p.error("Use unique seeds")
    # Resolve relative to the caller before invoking tools from the repository root.
    data, config, out, report, tokenizer = (v.resolve() for v in (a.data, a.config, a.out, a.report, a.tokenizer))
    manifest_path = data / "manifest.json"
    if not manifest_path.is_file():
        p.error(f"Missing {manifest_path}; run scripts/prepare_data.py first")
    with manifest_path.open(encoding="utf-8") as file:
        manifest = json.load(file)
    if not a.allow_experimental_split and not manifest.get("shared_manifests"):
        p.error("Expected the shared JuL split; regenerate the data with scripts/prepare_data.py")
    import torch
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    evaluations = []
    baseline = out / "A" / "model.json.gz"
    if a.phase != "evaluate":
        call("train_baseline.py", "--data", data, "--out", baseline, "--order", 5, "--strength", 5)
    if a.phase != "train":
        call("evaluate.py", "--data", data, "--model", "baseline", "--checkpoint", baseline,
             "--out", baseline.parent / "eval", "--max-new-tokens", 160)
        evaluations.append(("A", baseline.parent / "eval"))
    for seed in a.seeds:
        seed_dir = out / str(seed)
        stages = [
            ("B", "artist", None), ("pretrain", "pretrain", None),
            ("C", "finetune", "pretrain"), ("matched_first", "matched", None),
            ("B-matched", "finetune", "matched_first"),
        ]
        if not a.skip_half:
            stages.append(("B-half", "artist", None))
        for label, stage, parent in stages:
            run = seed_dir / label
            if a.phase != "evaluate":
                extra = ["--init", seed_dir / parent / "last.pt"] if parent else []
                if label == "B-half":
                    extra += ["--train-fraction", 0.5]
                if a.resume and (run / "last.pt").exists():
                    extra += ["--resume"]
                call("train_gpt.py", "--data", data, "--config", config, "--stage", stage,
                     "--seed", seed, "--tokenizer", tokenizer, "--out", run, "--device", device, *extra)
            if a.phase != "train" and label in {"B", "C", "B-matched", "B-half"}:
                call("evaluate.py", "--data", data, "--model", "gpt", "--checkpoint", run / "last.pt",
                     "--tokenizer", tokenizer, "--device", device, "--out", run / "eval", "--max-new-tokens", 160)
                evaluations.append((label, run / "eval"))
    if evaluations:
        args = [arg for label, path in evaluations for arg in ("--run", f"{label}={path}")]
        call("compare.py", *args, "--out", report)


if __name__ == "__main__":
    main()
