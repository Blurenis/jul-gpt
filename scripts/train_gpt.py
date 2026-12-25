"""Fit one randomized GPT, transfer stage, or compute-control stage."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from julgpt.training import train


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["artist", "matched", "pretrain", "finetune"], required=True)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--tokenizer", dest="tokenizer_path", type=Path, required=True)
    parser.add_argument("--config", dest="config_path", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--init", type=Path, help="Pretrain or matched parent checkpoint for finetune.")
    parser.add_argument("--resume", action="store_true", help="Restore the latest saved validation boundary.")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--device", dest="device_name", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--train-fraction", type=float, default=1.0, help="Hash-selected fraction of train groups.")
    parser.add_argument("--subset-seed", type=int, default=42, help="Independent of the optimizer seed.")
    train(**vars(parser.parse_args()))
