"""Prepare Study files using the published JuL split (CSV or Kaggle ZIP input)."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from julgpt.data import prepare
from julgpt.shared_split import prepare_shared


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--manifests", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data" / "splits")
    parser.add_argument("--experimental-resplit", action="store_true",
                        help="Use the old splitter for synthetic fixtures only (not comparable).")
    parser.add_argument("--seed", type=int,
                        help="Override the seed only with --experimental-resplit.")
    args = parser.parse_args()
    if args.seed is not None and not args.experimental_resplit:
        parser.error("--seed requires --experimental-resplit; the common split is fixed")
    manifest = (prepare(args.input, args.out, args.seed if args.seed is not None else 42)
                if args.experimental_resplit else prepare_shared(args.input, args.out, args.manifests))
    print(json.dumps(manifest, indent=2))
