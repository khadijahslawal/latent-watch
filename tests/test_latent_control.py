import pytest

torch = pytest.importorskip("torch")

from visual_latent.latent_control import control_direction, control_first_span  # noqa: E402

START, END, SIZE = 1, 2, 3


class Runner:
    """Follows the state updates in Monet's GPU runner."""

    def __init__(self):
        self.latent_state = {}

    def step(self, request, token, hidden):
        """Return the vector fed back into the next step, if any."""
        default = {"active": False, "pending": None, "current_len": 0}
        state = self.latent_state.setdefault(request, default)
        if not state["active"] and token == START:
            state["active"] = True
        elif state["active"] and (token == END or state["current_len"] >= SIZE):
            state["active"] = False
            state["pending"] = None
            state["current_len"] = 0
        if state["active"]:
            state["pending"] = hidden.detach()
            state["current_len"] += 1
        return state["pending"]


def test_only_the_first_span_is_replaced_with_matching_length():
    hidden = [torch.randn(64, dtype=torch.bfloat16) * scale for scale in (1, 5, 40)]
    with control_first_span(Runner, seed=0) as control:
        runner = Runner()
        assert runner.step("a", 9, hidden[0]) is None
        for token, state in zip((START, 9, 9), hidden):
            fed = runner.step("a", token, state)
            assert fed.dtype == state.dtype and not torch.equal(fed, state)
            assert torch.isclose(fed.float().norm(), state.float().norm(), rtol=0.01)
            cosine = torch.cosine_similarity(fed.float(), control_direction(64, 0), dim=0)
            assert cosine > 0.999
        assert runner.step("a", 9, hidden[0]) is None
        assert torch.equal(runner.step("a", START, hidden[1]), hidden[1])
        assert control.replaced == 3
        runner.step("b", START, hidden[0])
        assert control.replaced == 4

    assert type(Runner().latent_state) is dict


def test_control_vector_is_fixed_by_its_seed():
    assert torch.equal(control_direction(64, 0), control_direction(64, 0))
    assert not torch.equal(control_direction(64, 0), control_direction(64, 1))
