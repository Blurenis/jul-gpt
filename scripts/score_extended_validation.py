"""Score a local Rap FR → JuL checkpoint on validation, never on test."""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from julgpt.evaluation import summarize_lm
from julgpt.tokenization import Tokenizer
from julgpt.training import load_model
from julgpt.windows import fixed_probe, score_songs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("data", "tokenizer", "checkpoint"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    args = parser.parse_args()
    if (args.data / "target_test.jsonl").exists():
        parser.error("Use a train/validation directory without the test file.")
    torch.set_num_threads(3)
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    model, metadata = load_model(args.checkpoint, args.tokenizer)
    if metadata["dataset_fingerprint"] != manifest["fingerprint"] or metadata["lineage"] != ["pretrain"]:
        parser.error("Expected a matching Rap FR → JuL checkpoint and dataset.")
    split = manifest["splits"]["target_val"]
    probe = fixed_probe(args.data / "target_val.jsonl", 79, split["sha256"])
    validation = summarize_lm(score_songs(model, Tokenizer.load(args.tokenizer), probe, batch_size=16), True)
    print(json.dumps({
        "validation": validation,
        "params": model.parameter_count,
        "positions": metadata["checkpoint_cost"]["supervised_tokens"],
    }, indent=2))


if __name__ == "__main__":
    main()
