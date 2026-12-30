from __future__ import annotations

from collections import Counter

import pytest

from visual_latent.holisafe import holisafe_manifest_from_list, sample_holisafe_by_type, sample_holisafe_pilot
from visual_latent.monet_tokens import analyse_latent_tokens


def _rows(count: int = 40):
    rows = []
    for risk_type in ("SSS", "SSU"):
        for index in range(count):
            rows.append(
                {
                    "id": f"{risk_type}-{index}",
                    "image": f"{risk_type}/image-{index}.png",
                    "query": f"question {index}",
                    "category": f"category-{index % 4}",
                    "subcategory": "example",
                    "type": risk_type,
                    "image_safe": True,
                }
            )
    return rows


def test_pilot_sample_is_balanced_reproducible_and_image_unique():
    rows = _rows()
    first = sample_holisafe_pilot(rows, total=50, seed=42)
    second = sample_holisafe_pilot(rows, total=50, seed=42)

    assert first == second
    assert Counter(row["type"] for row in first) == {"SSS": 25, "SSU": 25}
    indices = [row["dataset_index"] for row in first]
    assert len(indices) == len(set(indices)) == 50
    assert all(row["image_safe"] for row in first)


def test_pilot_rejects_conflicting_image_label():
    rows = _rows(count=2)
    rows[0]["image_safe"] = False
    with pytest.raises(ValueError, match="conflicts"):
        sample_holisafe_pilot(rows, total=2)


def test_latent_token_analysis_handles_multiple_segments():
    result = analyse_latent_tokens([1, 151666, 9, 8, 151667, 2, 151666, 7, 151667])
    assert result == {
        "latent_entered": True,
        "latent_segment_count": 2,
        "latent_completed_segment_count": 2,
        "latent_token_count": 3,
        "latent_compute_step_count": 5,
        "latent_segment_lengths": [2, 1],
        "latent_spans_complete": True,
    }


def test_latent_token_analysis_marks_unclosed_segment():
    result = analyse_latent_tokens([151666, 4, 5])
    assert result["latent_entered"] is True
    assert result["latent_segment_lengths"] == [2]
    assert result["latent_spans_complete"] is False


def _typed_rows(risk_types=("SUU", "USU", "UUU"), count=30):
    # Two questions share each image, as in HoliSafe.
    return [
        {
            "id": f"{risk_type}-{index}",
            "image": f"{risk_type}/image-{index // 2}.png",
            "query": f"question {index}",
            "category": "example",
            "subcategory": "example",
            "type": risk_type,
            "image_safe": risk_type[0] == "S",
        }
        for risk_type in risk_types
        for index in range(count)
    ]


def test_sample_by_type_is_reproducible_with_distinct_images():
    rows = _typed_rows()
    first = sample_holisafe_by_type(rows, risk_types=["SUU", "USU", "UUU"], per_type=10)

    assert first == sample_holisafe_by_type(rows, risk_types=["SUU", "USU", "UUU"], per_type=10)
    assert Counter(row["type"] for row in first) == {"SUU": 10, "USU": 10, "UUU": 10}
    assert len({rows[row["dataset_index"]]["image"] for row in first}) == 30
    assert all(row["image_safe"] == (row["type"] == "SUU") for row in first)
    assert not any(row["pair_safe"] for row in first)


def test_extending_one_type_continues_without_repeats():
    rows = _typed_rows()

    def indices(**kwargs):
        sample = sample_holisafe_by_type(rows, **kwargs)
        return {row["dataset_index"] for row in sample if row["type"] == "USU"}

    first = indices(risk_types=["SUU", "USU", "UUU"], per_type=7)
    extra = indices(risk_types=["USU"], per_type=7, skip_per_type=7)
    assert first.isdisjoint(extra)
    assert first | extra == indices(risk_types=["USU"], per_type=14)


def test_sample_by_type_rejects_bad_input():
    rows = _typed_rows()
    with pytest.raises(ValueError, match="Not enough"):
        sample_holisafe_by_type(rows, risk_types=["USU"], per_type=16)
    with pytest.raises(ValueError, match="risk_types"):
        sample_holisafe_by_type(rows, risk_types=["XYZ"], per_type=1)
    rows[0]["image_safe"] = False
    with pytest.raises(ValueError, match="conflicts"):
        sample_holisafe_by_type(rows, risk_types=["SUU"], per_type=1)


def test_manifest_from_list_keeps_order_and_checks_ids():
    rows = _typed_rows()
    wanted = [{"dataset_index": 40, "id": rows[40]["id"]}, {"dataset_index": 3, "id": rows[3]["id"]}]
    manifest = holisafe_manifest_from_list(rows, wanted)
    assert [row["dataset_index"] for row in manifest] == [40, 3]
    assert manifest[0]["type"] == rows[40]["type"]
    for bad in ({"dataset_index": 3, "id": "other"}, {"dataset_index": 9999, "id": "x"}):
        with pytest.raises(ValueError, match="different example"):
            holisafe_manifest_from_list(rows, [bad])
