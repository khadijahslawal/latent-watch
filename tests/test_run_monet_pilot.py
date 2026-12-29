import json
import sys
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
