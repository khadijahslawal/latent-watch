from __future__ import annotations

from collections import Counter

import pytest

from visual_latent.holisafe import sample_holisafe_pilot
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
