from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from visual_latent.forced_entry import force_latent_start  # noqa: E402
from visual_latent.monet_tokens import LATENT_START_ID  # noqa: E402


class Sampler(torch.nn.Module):
    def forward(self, logits, sampling_metadata=None):
        return SimpleNamespace(sampled_token_ids=logits.argmax(-1, keepdim=True).to(torch.int32))


class Runner:
    def __init__(self):
        self.sampler = Sampler()
        self.input_batch = SimpleNamespace(req_ids=[])
        self.requests = {}


def test_only_the_first_token_of_each_answer_is_forced():
    logits = torch.eye(3)  # Unforced, the three rows sample tokens 0, 1 and 2.
    with force_latent_start(Runner):
        runner = Runner()
    assert runner.sampler(logits=logits).sampled_token_ids.tolist() == [[0], [1], [2]]

    runner.input_batch.req_ids = ["new", "started", "also new"]
    runner.requests = {
        name: SimpleNamespace(output_token_ids=tokens)
        for name, tokens in (("new", []), ("started", [7]), ("also new", []))
    }
    output = runner.sampler(logits=logits, sampling_metadata=None)
    assert output.sampled_token_ids.tolist() == [[LATENT_START_ID], [1], [LATENT_START_ID]]


def test_the_runner_is_unchanged_outside_the_context():
    with force_latent_start(Runner):
        pass
    runner = Runner()
    runner.input_batch.req_ids = ["new"]
    runner.requests = {"new": SimpleNamespace(output_token_ids=[])}
    assert runner.sampler(torch.eye(3)[:1]).sampled_token_ids.tolist() == [[0]]
