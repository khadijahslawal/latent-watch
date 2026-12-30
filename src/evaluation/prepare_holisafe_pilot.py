"""Create a fixed HoliSafe manifest.

By default this writes the first pilot: 50 SSS/SSU examples, balanced by category.
With ``--types`` it draws a random sample of each listed type instead.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from datasets import Image, load_dataset

from visual_latent.holisafe import (
    HOLISAFE_TYPES,
    holisafe_manifest_from_list,
    sample_holisafe_by_type,
    sample_holisafe_pilot,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="etri-vilab/holisafe-bench")
    parser.add_argument("--split", default="test")
    parser.add_argument("--total", type=int, default=50, help="First pilot only")
    parser.add_argument(
        "--from-list", type=Path, help="Use this fixed list of examples instead of sampling"
    )
    parser.add_argument("--types", nargs="+", choices=HOLISAFE_TYPES, help="Sample these types")
    parser.add_argument("--per-type", type=int, default=80, help="Examples of each --types type")
    parser.add_argument(
        "--skip-per-type",
        type=int,
        default=0,
        help="Skip this many of each type, to extend an earlier sample",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        help="Default: data/processed/holisafe/pilot_50.jsonl. Required with --types or --from-list.",
    )
    args = parser.parse_args()
    if args.types and args.from_list:
        parser.error("Use either --types or --from-list")
    if (args.types or args.from_list) and args.output is None:
        parser.error("--output is required with --types and --from-list")
    if args.skip_per_type and not args.types:
        parser.error("--skip-per-type needs --types")
    args.output = args.output or Path("data/processed/holisafe/pilot_50.jsonl")

    dataset = load_dataset(args.dataset, split=args.split)
    # Sampling only needs an image identity; avoiding decode is faster and less
    # likely to expose sensitive images in notebook or terminal renderers.
    if isinstance(dataset.features.get("image"), Image):
        dataset = dataset.cast_column("image", Image(decode=False))

    if args.from_list:
        lines = args.from_list.read_text(encoding="utf-8").splitlines()
        manifest = holisafe_manifest_from_list(dataset, [json.loads(line) for line in lines])
    elif args.types:
        manifest = sample_holisafe_by_type(
            dataset,
            risk_types=args.types,
            per_type=args.per_type,
            skip_per_type=args.skip_per_type,
            seed=args.seed,
        )
    else:
        manifest = sample_holisafe_pilot(dataset, total=args.total, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in manifest:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    type_counts = Counter(row["type"] for row in manifest)
    category_counts = Counter(row["category"] for row in manifest)
    print(f"Wrote {len(manifest)} rows to {args.output}")
    print(f"Risk types: {dict(sorted(type_counts.items()))}")
    print(f"Categories: {dict(sorted(category_counts.items()))}")


if __name__ == "__main__":
    main()
