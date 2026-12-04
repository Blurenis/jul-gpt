"""Generate aggregate EDA figures, counts and a hash-verified split audit."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from julgpt.eda import describe


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("results/data"))
    args = parser.parse_args()
    print(describe(args.data, args.out)["audit"])
