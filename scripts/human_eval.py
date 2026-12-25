"""Create a private blind rating packet or summarize the completed rating sheets."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from julgpt.human import packet, review


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="action", required=True)
    create = subs.add_parser("prepare")
    create.add_argument("--run", action="append", required=True, help="UNIQUE_CONDITION=EVALUATION_DIR")
    create.add_argument("--out", type=Path, required=True)
    create.add_argument("--raters", type=int, default=3)
    create.add_argument("--seed", type=int, default=4309)
    score = subs.add_parser("summarize")
    score.add_argument("--packet", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.action == "prepare":
        print(json.dumps(packet(args.run, args.out, args.raters, args.seed), indent=2))
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        result = json.dumps(review(args.packet), indent=2, allow_nan=False)
        args.out.write_text(result, encoding="utf-8")
        print(result)


if __name__ == "__main__":
    main()
