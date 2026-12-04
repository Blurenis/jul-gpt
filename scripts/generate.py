"""Generate a private, synthetic continuation and write it to standard output."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from julgpt.generation import generate
from julgpt.tokenization import Tokenizer
from julgpt.training import load_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    arguments = vars(parser.parse_args())
    tokenizer_path = arguments.pop("tokenizer")
    device = arguments.pop("device")
    model, meta = load_model(arguments.pop("checkpoint"), tokenizer_path, device)
    if device == "cpu":
        torch.set_num_threads(meta["train_config"]["cpu_threads"])
    output = generate(model, Tokenizer.load(tokenizer_path), **arguments)
    print("Synthetic continuation")
    print(output)
