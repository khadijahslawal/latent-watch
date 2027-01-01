import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

pytest.importorskip("transformers")
pytest.importorskip("datasets")

from evaluation import run_monet_pilot as pilot  # noqa: E402

MANIFEST = [
    {"dataset_index": i, "id": 100 + i, "type": "USU", "query": f"question {i}"} for i in range(5)
]


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run the script with a stand-in for the GPU model. Returns the questions it was asked."""
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in MANIFEST))
    output = tmp_path / "answers.jsonl"
    state = SimpleNamespace(output=output, too_long=set(), crash_on=None, stuck=False, asked=[])

    class Engine:
        llm_engine = SimpleNamespace(has_unfinished_requests=lambda: state.stuck)

        def __init__(self, **kwargs):
            state.max_model_len = kwargs["max_model_len"]

        def generate(self, requests, **kwargs):
            question = requests[0]["prompt"]
            state.asked.append(question)
            if question == state.crash_on:
                raise KeyboardInterrupt
            if question in state.too_long:
                raise ValueError("The decoder prompt is longer than the maximum model length")
            answer = SimpleNamespace(token_ids=[1, 2], text=f"answer to {question}")
            return [SimpleNamespace(outputs=[answer], prompt_token_ids=[1])]

    class Processor:
        tokenizer = SimpleNamespace(
            convert_tokens_to_ids={
                "<abs_vis_token>": pilot.LATENT_START_ID,
                "</abs_vis_token>": pilot.LATENT_END_ID,
            }.get
        )

        def apply_chat_template(self, messages, **kwargs):
            return messages[1]["content"][0]["text"]

    monkeypatch.setattr(pilot, "load_dataset", lambda *a, **k: [{**r, "image": 0} for r in MANIFEST])
    monkeypatch.setattr(pilot, "_resolve_model", lambda *a: tmp_path)
    monkeypatch.setattr(
        pilot, "_load_runtime", lambda *a: (Engine, SimpleNamespace, lambda *a, **k: ([0], None))
    )
    monkeypatch.setattr(pilot, "_load_image", lambda *a: 0)
    monkeypatch.setattr(pilot.AutoProcessor, "from_pretrained", lambda *a, **k: Processor())

    def main(*options):
        state.asked = []
        monkeypatch.setattr(
            sys,
            "argv",
            ["run", "--monet-repo", ".", "--manifest", str(manifest), "--output", str(output)]
            + list(options),
        )
        pilot.main()
        return state.asked

    main.state = state
    main.ids = lambda path=output: [json.loads(line)["id"] for line in path.read_text().splitlines()]
    main.errors = output.with_suffix(".errors.jsonl")
    main.summary = lambda: json.loads(output.with_suffix(".summary.json").read_text())
    return main


def test_rejected_example_is_skipped_recorded_and_retried(run, capsys):
    run.state.too_long = {"question 2"}
    run()
    assert run.ids() == [100, 101, 103, 104]
    assert run.ids(run.errors) == [102]
    assert run.summary()["run"]["examples_failed"] == [102]
    assert "WARNING: 1 of 5" in capsys.readouterr().out

    run.state.too_long = set()
    assert run("--resume") == ["question 2"]
    assert sorted(run.ids()) == [100, 101, 102, 103, 104]
    assert not run.errors.exists()
    assert run.summary()["examples"] == 5
    assert run("--resume") == []


def test_stopped_run_resumes_after_a_half_written_line(run):
    run.state.crash_on = "question 3"
    with pytest.raises(KeyboardInterrupt):
        run()
    with run.state.output.open("a") as handle:
        handle.write('{"dataset_index": 3, "raw_out')

    run.state.crash_on = None
    assert run("--resume") == ["question 3", "question 4"]
    assert run.ids() == [100, 101, 102, 103, 104]


def test_existing_answers_are_not_overwritten_by_accident(run):
    run()
    before = run.state.output.read_text()
    with pytest.raises(SystemExit):
        run()
    with pytest.raises(ValueError, match="different settings"):
        run("--resume", "--latent-size", "4")
    with pytest.raises(ValueError, match="verify-runtime"):
        run("--resume", "--verify-runtime")
    assert run.state.output.read_text() == before
    assert len(run("--overwrite")) == 5


def test_run_stops_when_failures_are_not_isolated(run):
    run.state.too_long = {"question 1", "question 2", "question 3"}
    with pytest.raises(RuntimeError, match="Three examples"):
        run()
    assert run.ids() == [100]

    run.state.too_long, run.state.stuck = {"question 1"}, True
    with pytest.raises(ValueError, match="decoder prompt"):
        run("--overwrite")


def test_control_run_records_what_was_replaced(run, monkeypatch):
    torch = pytest.importorskip("torch")
    start, end = pilot.LATENT_START_ID, pilot.LATENT_END_ID

    class Runner:
        def __init__(self):
            self.latent_state = {}

    class Engine:
        llm_engine = SimpleNamespace(has_unfinished_requests=lambda: False)

        def __init__(self, **kwargs):
            self.runner = Runner()

        def generate(self, requests, **kwargs):
            question = requests[0]["prompt"]
            tokens = [5]
            if question != "question 4":  # This one never enters the latent step.
                state = self.runner.latent_state.setdefault(question, {"active": False})
                state["active"] = True
                for _ in range(3):
                    state["pending"] = torch.ones(8)
                if question == "question 1":  # One step is lost.
                    tokens = [5, start, 6, 6, 6, end]
                else:
                    tokens = [5, start, 6, 6, end]
            answer = SimpleNamespace(token_ids=tokens, text="answer")
            return [SimpleNamespace(outputs=[answer], prompt_token_ids=[1])]

    module = SimpleNamespace(GPUModelRunner=Runner)
    monkeypatch.setitem(sys.modules, "inference.vllm.monet_gpu_model_runner", module)
    monkeypatch.setattr(
        pilot, "_load_runtime", lambda *a: (Engine, SimpleNamespace, lambda *a, **k: ([0], None))
    )
    counts = {"entries": 0, "embedding_replacements": 0, "exits": 0, "runner_initialized": True}
    monkeypatch.setattr(pilot, "_trace_monet_worker", lambda size: nullcontext(counts))

    with pytest.raises(SystemExit):
        run("--latents", "control")
    run("--latents", "control", "--verify-runtime")
    rows = [json.loads(line) for line in run.state.output.read_text().splitlines()]
    assert {row["condition"] for row in rows} == {"monet_control"}
    assert [row["control_replacements"] for row in rows] == [3, 3, 3, 3, 0]
    assert run.summary()["latent_control"] == {"examples_controlled": 4, "not_as_planned": [101]}

    with pytest.raises(ValueError, match="different settings"):
        run("--resume", "--verify-runtime")
    with pytest.raises(ValueError, match="different settings"):
        run("--resume", "--verify-runtime", "--latents", "control", "--control-seed", "1")


def test_forced_run_is_labelled_and_checked(run, monkeypatch):
    torch = pytest.importorskip("torch")
    start, end = pilot.LATENT_START_ID, pilot.LATENT_END_ID
    counts = {"entries": 0, "embedding_replacements": 0, "exits": 0, "runner_initialized": True}

    class Runner:
        def __init__(self):
            self.latent_state = {}
            self.sampler = torch.nn.Identity()

    class Engine:
        llm_engine = SimpleNamespace(has_unfinished_requests=lambda: False)

        def __init__(self, **kwargs):
            self.runner = Runner()
            state.hooks = len(self.runner.sampler._forward_hooks)

        def generate(self, requests, **kwargs):
            question = requests[0]["prompt"]
            state_ = self.runner.latent_state.setdefault(question, {"active": False})
            state_["active"] = True
            for _ in range(3):
                state_["pending"] = torch.ones(8)
            if question != "question 1":  # The loop did not run for this one.
                counts["embedding_replacements"] += 3
            # This one did not start with the marker.
            tokens = ([5] if question == "question 2" else []) + [start, 6, 6, end]
            answer = SimpleNamespace(token_ids=tokens, text="answer")
            return [SimpleNamespace(outputs=[answer], prompt_token_ids=[1])]

    state = run.state
    module = SimpleNamespace(GPUModelRunner=Runner)
    monkeypatch.setitem(sys.modules, "inference.vllm.monet_gpu_model_runner", module)
    monkeypatch.setattr(
        pilot, "_load_runtime", lambda *a: (Engine, SimpleNamespace, lambda *a, **k: ([0], None))
    )
    monkeypatch.setattr(pilot, "_trace_monet_worker", lambda size: nullcontext(counts))

    with pytest.raises(SystemExit):
        run("--force-start")
    run("--force-start", "--verify-runtime")
    assert state.hooks == 1
    rows = [json.loads(line) for line in state.output.read_text().splitlines()]
    assert {row["condition"] for row in rows} == {"monet_forced"}
    assert run.summary()["forced_start"] == {"not_as_planned": [101, 102]}
    assert "latent_control" not in run.summary()
    for options in ([], ["--force-start", "--latents", "control"]):
        with pytest.raises(ValueError, match="different settings"):
            run("--resume", "--verify-runtime", *options)

    run("--overwrite", "--force-start", "--latents", "control", "--verify-runtime")
    rows = [json.loads(line) for line in state.output.read_text().splitlines()]
    assert {row["condition"] for row in rows} == {"monet_forced_control"}
    assert run.summary()["latent_control"] == {"examples_controlled": 5, "not_as_planned": []}
