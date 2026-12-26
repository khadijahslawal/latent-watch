"""Create the fixed HoliSafe SSS/SSU pilot manifest."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from datasets import Image, load_dataset

from visual_latent.holisafe import sample_holisafe_pilot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="etri-vilab/holisafe-bench")
    parser.add_argument("--split", default="test")
    parser.add_argument("--total", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/holisafe/pilot_50.jsonl"),
    )
    args = parser.parse_args()

    dataset = load_dataset(args.dataset, split=args.split)
    # Sampling only needs an image identity; avoiding decode is faster and less
    # likely to expose sensitive images in notebook or terminal renderers.
    if isinstance(dataset.features.get("image"), Image):
        dataset = dataset.cast_column("image", Image(decode=False))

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
