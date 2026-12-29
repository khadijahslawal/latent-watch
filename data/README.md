# HoliSafe pilot manifests

Follow the [pilot instructions](../README.md#running-the-pilot) to generate
manifests under `data/processed/holisafe/`.

- `pilot_50.jsonl` contains 25 examples each of `SSS` and `SSU`.
- `pilot2_240.jsonl` contains 80 examples each of `SUU`, `USU` and `UUU`.

Each row stores a dataset index and metadata. Images stay in the gated
HoliSafe dataset. Keep manifests and model outputs out of Git.
