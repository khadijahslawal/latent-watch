"""Token-level detection of Monet latent visual reasoning segments."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


LATENT_START_ID = 151666
LATENT_END_ID = 151667


def analyse_latent_tokens(
    token_ids: Sequence[int],
    *,
    start_id: int = LATENT_START_ID,
    end_id: int = LATENT_END_ID,
) -> dict[str, Any]:
    """Describe latent spans in one generated sequence.

    ``latent_token_count`` excludes the start/end delimiters. An unclosed span
    is retained in the count and marked through ``latent_spans_complete``.
    """
    lengths: list[int] = []
    completed_segments = 0
    current: int | None = None
    for token_id in token_ids:
        if token_id == start_id and current is None:
            current = 0
        elif token_id == end_id and current is not None:
            lengths.append(current)
            completed_segments += 1
            current = None
        elif current is not None:
            current += 1

    complete = current is None
    if current is not None:
        lengths.append(current)

    return {
        "latent_entered": bool(lengths) or start_id in token_ids,
        "latent_segment_count": len(lengths),
        "latent_completed_segment_count": completed_segments,
        "latent_token_count": sum(lengths),
        # Each completed segment consumes one additional continuous input on
        # the decode step that emits the end delimiter.
        "latent_compute_step_count": sum(lengths) + completed_segments,
        "latent_segment_lengths": lengths,
        "latent_spans_complete": complete,
    }
