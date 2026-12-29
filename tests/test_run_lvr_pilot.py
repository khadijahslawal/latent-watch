"""Logic tests always run. Set LVR_REPO to an LVR clone to test its real decoding loop on a
tiny random model as well."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("datasets")

from evaluation import run_lvr_pilot as pilot  # noqa: E402

START, END = 91, 92


def test_leftover_tokens_are_not_part_of_the_answer():
    # Generated: start marker, three leftovers, end marker, answer.
    latent, visible = pilot.describe([START, 7, START, 7, END, 5, 6], [1, 2, 3], START, END)
    assert visible == [START, END, 5, 6]
    assert latent["latent_entered"] and latent["latent_executed"]
    assert latent["latent_replacements"] == 3
    assert latent["latent_start_position"] == 0


def test_answer_without_a_latent_step():
    latent, visible = pilot.describe([5, 6], [], START, END)
    assert visible == [5, 6]
    assert not latent["latent_entered"] and latent["latent_start_position"] is None


def test_per_type_keeps_the_first_of_each_type():
    rows = [{"type": t, "id": i} for i, t in enumerate(["SUU", "USU", "SUU", "SUU", "USU"])]
    assert [r["id"] for r in pilot.select(rows, 2)] == [0, 1, 2, 4]


def test_monet_prompt_puts_the_question_first():
    order = {s: [part["type"] for part in pilot.build_messages(0, "q", s)[1]["content"]]
             for s in ("monet", "lvr")}
    assert order == {"monet": ["text", "image"], "lvr": ["image", "text"]}


def test_main_writes_answers_and_summary(tmp_path, monkeypatch):
    rows = [{"dataset_index": i, "id": i, "type": "SUU", "query": "q"} for i in range(3)]
    manifest, output = tmp_path / "manifest.jsonl", tmp_path / "out" / "lvr.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    config = SimpleNamespace(lvr_start_id=START, lvr_end_id=END)
    tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda tokens: [START, END])
    monkeypatch.setattr(pilot, "load_dataset", lambda *a, **k: [{**r, "image": 0} for r in rows])
    monkeypatch.setattr(pilot, "_resolve_model", lambda *a: tmp_path)
    monkeypatch.setattr(pilot, "_load_image", lambda *a: 0)
    monkeypatch.setattr(pilot, "load_lvr", lambda *a: SimpleNamespace(config=config))
    monkeypatch.setattr(pilot, "LatentProbe", lambda *a: None)
    monkeypatch.setattr(pilot.AutoProcessor, "from_pretrained",
                        lambda *a, **k: SimpleNamespace(tokenizer=tokenizer))
    latent, visible = pilot.describe([START, 7, END, 5], [1], START, END)
    monkeypatch.setattr(pilot, "answer", lambda *a: {
        **latent, "visible_token_count": len(visible), "wall_seconds": 1.0,
        "finish_reason": "stop"})
    options = ["x", "--lvr-repo", ".", "--manifest", str(manifest), "--output", str(output),
               "--per-type", "2"]
    monkeypatch.setattr("sys.argv", options)
    pilot.main()
    assert len(output.read_text().splitlines()) == 2
    summary = json.loads(output.with_suffix(".summary.json").read_text())
    assert summary["latent_entered_by_type"] == {"SUU": "2/2"}
    assert summary["entered_on_first_token"] == 2
    with pytest.raises(SystemExit):
        pilot.main()  # Does not replace an existing file.


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A small random LVR model, saved and loaded through the script's own loader."""
    if not os.environ.get("LVR_REPO"):
        pytest.skip("set LVR_REPO to an LVR clone")
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    config = Qwen2_5_VLConfig(
        text_config=dict(vocab_size=100, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=512, bos_token_id=1, eos_token_id=2,
                         rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]}),
        vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2,
                           out_hidden_size=32, fullatt_block_indexes=[0]),
        image_token_id=95, video_token_id=96, vision_start_token_id=97, vision_end_token_id=98,
    )
    for key, value in dict(lvr_head=False, lvr_head_type="simple", latent_end_token=False,
                           loss_lvr_fct="mse", lvr_id=93, lvr_start_id=START,
                           lvr_end_id=END).items():
        setattr(config, key, value)
    torch.manual_seed(0)
    model = Qwen2_5_VLForConditionalGeneration(config)
    model.generation_config.pad_token_id = 0
    model.generation_config.eos_token_id = [2]
    path = tmp_path_factory.mktemp("lvr")
    model.save_pretrained(path)
    return pilot.load_lvr(Path(os.environ["LVR_REPO"]).resolve(), path, "cpu")


def _ask(tiny, monkeypatch, latents, enter=True, steps=4):
    """Generate with an image, choosing whether the model writes the start marker first."""
    from transformers import LogitsProcessor

    class First(LogitsProcessor):
        def __call__(self, ids, scores):
            scores[:, [START, 2]] = -1e9
            if enter and ids.shape[1] == prompt_length:
                scores[:, START] = 1e9
            return scores

    ids = torch.tensor([[1, 97, *[95] * 4, 98, 5, 6]])
    prompt_length = ids.shape[1]
    batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids),
             "pixel_values": torch.ones(16, 1176), "image_grid_thw": torch.tensor([[1, 4, 4]])}

    class Batch(dict):
        def to(self, device):
            return self

    class Processor:
        tokenizer = SimpleNamespace(decode=lambda ids, **k: " ".join(map(str, ids)))
        apply_chat_template = staticmethod(lambda *a, **k: "prompt")

        def __call__(self, **kwargs):
            return Batch(batch)

    qwen_vl_utils = pytest.importorskip("qwen_vl_utils")
    generate = type(tiny).generate
    for hooks in (tiny._forward_pre_hooks, tiny.model.language_model._forward_pre_hooks):
        hooks.clear()
    probe = pilot.LatentProbe(tiny, latents)
    args = SimpleNamespace(max_tokens=16, latent_steps=steps)
    with monkeypatch.context() as patch:
        patch.setattr(qwen_vl_utils, "process_vision_info", lambda m: ([0], None))
        patch.setattr(type(tiny), "generate", lambda self, **k: generate(
            self, logits_processor=[First()], **k))
        return pilot.answer(tiny, Processor(), probe, [], args, seed=0)


@pytest.mark.parametrize("steps", [4, 8])
def test_real_loop_replaces_the_configured_number_of_inputs(tiny, monkeypatch, steps):
    result = _ask(tiny, monkeypatch, "normal", steps=steps)
    assert result["latent_start_position"] == 0
    assert result["latent_replacements"] == steps
    assert result["generated_token_count"] == 16
    assert result["visible_token_count"] == 16 - steps


def test_real_loop_does_not_run_without_the_marker(tiny, monkeypatch):
    result = _ask(tiny, monkeypatch, "normal", enter=False)
    assert not result["latent_entered"] and result["latent_replacements"] == 0


def test_noise_reaches_the_model_and_is_repeatable(tiny, monkeypatch):
    normal = _ask(tiny, monkeypatch, "normal")
    noise = _ask(tiny, monkeypatch, "noise")
    assert noise["latent_replacements"] == normal["latent_replacements"]
    assert noise["output_token_ids"] != normal["output_token_ids"]
    assert noise["output_token_ids"] == _ask(tiny, monkeypatch, "noise")["output_token_ids"]
