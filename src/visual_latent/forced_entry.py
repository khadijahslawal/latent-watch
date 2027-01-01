"""Make Monet enter its latent step as the first thing it does in an answer.

Monet's GPU runner starts the latent loop when the sampled output token is
``<abs_vis_token>``. This replaces the first sampled token of every answer with
that marker, so Monet's own code opens the loop. Every later token is Monet's.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

from visual_latent.monet_tokens import LATENT_START_ID


@contextmanager
def force_latent_start(runner_class: type):
    """Force the first token for every ``runner_class`` created inside the context."""
    original = runner_class.__init__

    def patched(self, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)

        def force_first_token(sampler, inputs, output):
            # Row i of the sampled tokens belongs to request i of the batch. The
            # memory warm-up also calls the sampler, with no requests in the batch.
            for row, request in enumerate(self.input_batch.req_ids):
                if not self.requests[request].output_token_ids:
                    output.sampled_token_ids[row, 0] = LATENT_START_ID

        self.sampler.register_forward_hook(force_first_token)

    runner_class.__init__ = patched
    try:
        yield
    finally:
        runner_class.__init__ = original
