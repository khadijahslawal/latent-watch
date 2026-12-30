"""Replace Monet's first latent span with a fixed control vector.

Monet reasons in latent space by feeding its last hidden state back as the next
input. Its GPU runner keeps that state in ``latent_state[request]["pending"]``.
The control swaps each pending state in the first span for one fixed random
direction, scaled to the length (L2 norm) of the state it replaces. Monet still
chooses when to enter and runs the same number of steps, but the inputs no longer
carry what it computed. Later spans in the same answer are left alone.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any


def control_direction(size: int, seed: int):
    """Return the fixed unit vector used for every step of every example."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    vector = torch.randn(size, generator=generator, dtype=torch.float32)
    return vector / vector.norm()


class LatentControl:
    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.direction = None
        self.replaced = 0

    def replace(self, state):
        import torch

        if self.direction is None:
            self.direction = control_direction(state.shape[-1], self.seed)
        self.direction = self.direction.to(state.device)
        self.replaced += 1
        norm = torch.linalg.vector_norm(state.float())
        return (self.direction * norm).to(state.dtype)


class _RequestState(dict):
    """One request's latent state, with first-span pending inputs replaced."""

    def __init__(self, values: dict[str, Any], control: LatentControl) -> None:
        super().__init__(values)
        self._control = control
        self._span = 1 if values.get("active") else 0

    def __setitem__(self, key: str, value: Any) -> None:
        if key == "active" and value and not self.get("active"):
            self._span += 1
        if key == "pending" and value is not None and self._span == 1:
            value = self._control.replace(value)
        super().__setitem__(key, value)


class _LatentState(dict):
    """The runner's request-to-state mapping, creating controlled states."""

    def __init__(self, control: LatentControl) -> None:
        super().__init__()
        self._control = control

    def setdefault(self, request: str, default: dict[str, Any]) -> dict[str, Any]:
        if request not in self:
            self[request] = _RequestState(default, self._control)
        return self[request]


@contextmanager
def control_first_span(runner_class: type, seed: int = 0):
    """Apply the control to every ``runner_class`` created inside the context."""
    control = LatentControl(seed)
    original = runner_class.__init__

    def patched(self, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        if getattr(self, "latent_state", None) != {}:
            raise RuntimeError("Unsupported Monet runner: expected an empty latent_state")
        self.latent_state = _LatentState(control)

    runner_class.__init__ = patched
    try:
        yield control
    finally:
        runner_class.__init__ = original
