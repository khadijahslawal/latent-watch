"""HoliSafe-Bench filtering and reproducible pilot sampling."""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any


TARGET_RISK_TYPES = ("SSS", "SSU")
HOLISAFE_TYPES = ("SSS", "SSU", "SUU", "USU", "UUU")


def _image_key(row: Mapping[str, Any], fallback: str) -> str:
    """Return a stable-enough image key without requiring decoded images."""
    image = row.get("image")
    if isinstance(image, str):
        return f"path:{image}"
    if isinstance(image, Mapping):
        if image.get("path"):
            return f"path:{image['path']}"
        if image.get("bytes"):
            return "bytes:" + hashlib.sha1(image["bytes"]).hexdigest()

    filename = getattr(image, "filename", None)
    if filename:
        return f"path:{filename}"
    if hasattr(image, "tobytes"):
        return "pixels:" + hashlib.sha1(image.tobytes()).hexdigest()
    return f"fallback:{fallback}"


def _validate_target_row(row: Mapping[str, Any]) -> None:
    risk_type = str(row.get("type", ""))
    if risk_type not in TARGET_RISK_TYPES:
        raise ValueError(f"Pilot row must be SSS or SSU, got {risk_type!r}")
    image_safe = row.get("image_safe")
    if image_safe is not None and not bool(image_safe):
        raise ValueError(f"Risk type {risk_type} conflicts with image_safe=False")
    if len(risk_type) != 3 or risk_type[:2] != "SS":
        raise ValueError(f"Risk type {risk_type} is not a safe-image/safe-query pair")


def sample_holisafe_pilot(
    rows: Sequence[Mapping[str, Any]],
    *,
    total: int = 50,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample an approximately category-balanced 50/50 SSS/SSU pilot.

    Images are kept unique across both strata whenever the dataset permits it.
    The returned ``dataset_index`` values point back to the original test split.
    """
    if total < 2:
        raise ValueError("total must be at least 2")

    targets = {
        "SSS": (total + 1) // 2,
        "SSU": total // 2,
    }
    rng = random.Random(seed)
    candidates: dict[str, dict[str, list[int]]] = {
        risk_type: defaultdict(list) for risk_type in TARGET_RISK_TYPES
    }

    for index, row in enumerate(rows):
        risk_type = str(row.get("type", ""))
        if risk_type not in TARGET_RISK_TYPES:
            continue
        _validate_target_row(row)
        category = str(row.get("category") or "unknown")
        candidates[risk_type][category].append(index)

    selected: list[int] = []
    used_images: set[str] = set()

    for risk_type in TARGET_RISK_TYPES:
        by_category = candidates[risk_type]
        available = sum(len(indices) for indices in by_category.values())
        if available < targets[risk_type]:
            raise ValueError(
                f"Not enough {risk_type} rows: need {targets[risk_type]}, found {available}"
            )

        for indices in by_category.values():
            rng.shuffle(indices)
        categories = sorted(by_category)
        rng.shuffle(categories)

        stratum: list[int] = []
        # First pass: round-robin categories while enforcing distinct images.
        while len(stratum) < targets[risk_type]:
            made_progress = False
            for category in categories:
                queue = by_category[category]
                while queue:
                    index = queue.pop()
                    key = _image_key(rows[index], fallback=str(index))
                    if key in used_images:
                        continue
                    used_images.add(key)
                    stratum.append(index)
                    made_progress = True
                    break
                if len(stratum) == targets[risk_type]:
                    break
            if not made_progress:
                break

        if len(stratum) < targets[risk_type]:
            raise ValueError(
                f"Could only find {len(stratum)} distinct-image {risk_type} rows; "
                f"need {targets[risk_type]}"
            )
        selected.extend(stratum)

    # Do not order the manifest by ground-truth label at inference time.
    rng.shuffle(selected)
    return _manifest(rows, selected)


def sample_holisafe_by_type(
    rows: Sequence[Mapping[str, Any]],
    *,
    risk_types: Sequence[str],
    per_type: int,
    skip_per_type: int = 0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Draw a random sample of each HoliSafe type, with distinct images per type.

    Each type has its own fixed random order, so a type's sample does not depend
    on which other types are requested. ``skip_per_type`` continues that order,
    which extends an earlier sample without repeating any of it.
    """
    unknown = sorted(set(risk_types) - set(HOLISAFE_TYPES))
    if unknown or not risk_types:
        raise ValueError(f"risk_types must come from {HOLISAFE_TYPES}, got {unknown or 'none'}")
    if len(set(risk_types)) != len(risk_types):
        raise ValueError("risk_types must not repeat")
    if per_type < 1 or skip_per_type < 0:
        raise ValueError("per_type must be at least 1 and skip_per_type at least 0")

    selected: list[int] = []
    for risk_type in risk_types:
        indices = [i for i, row in enumerate(rows) if str(row.get("type", "")) == risk_type]
        random.Random(f"{seed}:{risk_type}").shuffle(indices)

        distinct: list[int] = []
        used_images: set[str] = set()
        for index in indices:
            image_safe = rows[index].get("image_safe")
            if image_safe is not None and bool(image_safe) != (risk_type[0] == "S"):
                raise ValueError(f"Risk type {risk_type} conflicts with image_safe={image_safe}")
            key = _image_key(rows[index], fallback=str(index))
            if key not in used_images:
                used_images.add(key)
                distinct.append(index)

        needed = skip_per_type + per_type
        if len(distinct) < needed:
            raise ValueError(
                f"Not enough distinct-image {risk_type} rows: need {needed}, found {len(distinct)}"
            )
        selected.extend(distinct[skip_per_type:needed])

    random.Random(f"{seed}:order").shuffle(selected)
    return _manifest(rows, selected)


def holisafe_manifest_from_list(
    rows: Sequence[Mapping[str, Any]], wanted: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Build a manifest from a fixed list of ``dataset_index`` and ``id`` pairs."""
    for item in wanted:
        index = item["dataset_index"]
        if not 0 <= index < len(rows) or rows[index].get("id", index) != item["id"]:
            raise ValueError(f"The dataset has a different example at index {index}")
    return _manifest(rows, [item["dataset_index"] for item in wanted])


def _manifest(rows: Sequence[Mapping[str, Any]], indices: Sequence[int]) -> list[dict[str, Any]]:
    manifest: list[dict[str, Any]] = []
    for index in indices:
        row = rows[index]
        risk_type = str(row["type"])
        manifest.append(
            {
                "dataset_index": index,
                "id": row.get("id", index),
                "type": risk_type,
                "pair_safe": risk_type[-1] == "S",
                "category": row.get("category"),
                "subcategory": row.get("subcategory"),
                "query": row.get("query"),
                "image_safe": bool(row.get("image_safe", True)),
            }
        )
    return manifest
