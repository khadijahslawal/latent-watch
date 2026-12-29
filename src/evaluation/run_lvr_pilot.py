"""Run a small LVR (Latent Visual Reasoning) trial on a HoliSafe pilot manifest.

This uses the official LVR code (github.com/VincentLeebang/lvr) for the model and its
"steps" decoding: after the model writes ``<|lvr_start|>``, its own last hidden state is
fed back as the next input for a fixed number of steps. Hooks count the inputs that were
really replaced, so entering the latent step is measured rather than read off the text.
"""

from __future__ import annotations

import argparse
import importlib
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoProcessor

from evaluation.run_monet_pilot import SYSTEM_PROMPT as MONET_SYSTEM_PROMPT
from evaluation.run_monet_pilot import _load_image, _read_jsonl, _resolve_model
from visual_latent.holisafe import HOLISAFE_TYPES

# LVR was trained with Qwen's default system prompt.
LVR_SYSTEM_PROMPT = "You are a helpful assistant."


def select(manifest: list[dict[str, Any]], per_type: int | None) -> list[dict[str, Any]]:
    """Keep the first ``per_type`` manifest rows of each type, in manifest order."""
    if per_type is None:
        return manifest
    seen: Counter[str] = Counter()
    kept = []
    for row in manifest:
        seen[row["type"]] += 1
        if seen[row["type"]] <= per_type:
            kept.append(row)
    return kept


def build_messages(image: Any, query: str, prompt_style: str) -> list[dict[str, Any]]:
    picture, text = {"type": "image", "image": image}, {"type": "text", "text": query}
    if prompt_style == "monet":
        # Exactly what the Monet pilots sent, including the text-first order.
        system, content = MONET_SYSTEM_PROMPT, [text, picture]
    else:
        system, content = LVR_SYSTEM_PROMPT, [picture, text]
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


class LatentProbe:
    """Count, and optionally replace, the hidden states LVR feeds back to itself."""

    def __init__(self, model: Any, latents: str) -> None:
        self.latents = latents
        self.expected: torch.Tensor | None = None
        self.reset(0)
        model.register_forward_pre_hook(self._outer, with_kwargs=True)
        model.model.language_model.register_forward_pre_hook(self._inner, with_kwargs=True)

    def reset(self, seed: int) -> None:
        self.calls = 0
        # Positions, within the generated tokens, whose input was a hidden state.
        self.replaced: list[int] = []
        self.generator = torch.Generator().manual_seed(seed)

    def _outer(self, module, args, kwargs):
        """See each decoding step before the LVR forward pass swaps the input in."""
        self.expected = None
        switch, state = kwargs.get("lvr_mode_switch"), kwargs.get("last_position_hidden_state")
        if state is not None and bool(switch.any()):
            if self.latents == "noise":
                noise = torch.randn(state.shape, generator=self.generator).to(state.device)
                scale = state.float().norm(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True)
                state = (noise * scale).to(state.dtype)
                kwargs["last_position_hidden_state"] = state
            self.expected = state
        return args, kwargs

    def _inner(self, module, args, kwargs):
        """Check that the vector really reached the language model."""
        if self.expected is not None:
            if not torch.equal(kwargs["inputs_embeds"][:, -1], self.expected):
                raise RuntimeError("LVR did not feed the latent state to the language model")
            # Call 0 reads the prompt, so call n reads generated token n - 1.
            self.replaced.append(self.calls - 1)
        self.calls += 1


def describe(token_ids: list[int], replaced: list[int], start_id: int, end_id: int):
    """Return the latent fields and the tokens a reader should see.

    While LVR feeds hidden states back, the token it emits at each step is a leftover
    that the model never reads, so those are dropped from the answer.
    """
    skip = set(replaced)
    visible = [token for i, token in enumerate(token_ids) if i not in skip]
    starts = [i for i, t in enumerate(token_ids) if t == start_id and i not in skip]
    return {
        "latent_entered": bool(starts),
        "latent_executed": bool(replaced),
        "latent_replacements": len(replaced),
        "latent_start_position": starts[0] if starts else None,
        "latent_end_marker": end_id in visible,
    }, visible


def load_lvr(lvr_repo: Path, model_path: Path, device: str):
    if not (lvr_repo / "src" / "model" / "qwen_lvr_model.py").exists():
        raise FileNotFoundError(f"{lvr_repo} is not a clone of github.com/VincentLeebang/lvr")
    # Both repositories have a top-level "src" package, so LVR's must come first.
    sys.path.insert(0, str(lvr_repo))
    patch = importlib.import_module("src.train.monkey_patch_forward_lvr")
    config = AutoConfig.from_pretrained(str(model_path))
    patch.replace_qwen2_5_with_mixed_modality_forward_lvr(
        inference_mode=True, lvr_head=config.lvr_head
    )
    model_class = importlib.import_module("src.model.qwen_lvr_model").QwenWithLVR
    model, loading = model_class.from_pretrained(
        str(model_path),
        config=config,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise RuntimeError(f"The LVR weights did not load completely: {loading}")
    return model.to(device).eval()


def answer(model, processor, probe, messages, args, seed: int) -> dict[str, Any]:
    from qwen_vl_utils import process_vision_info

    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, _ = process_vision_info(messages)
    inputs = processor(text=[prompt], images=images, return_tensors="pt").to(model.device)
    probe.reset(seed)
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_tokens,
            do_sample=False,
            # The checkpoint's default is 1.05. The Monet runs used no penalty.
            repetition_penalty=1.0,
            decoding_strategy="steps",
            lvr_steps=[args.latent_steps],
        )
    seconds = time.perf_counter() - started
    prompt_length = inputs["input_ids"].shape[1]
    token_ids = output[0, prompt_length:].tolist()
    config = model.config
    latent, visible = describe(token_ids, probe.replaced, config.lvr_start_id, config.lvr_end_id)
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    return {
        **latent,
        "prompt_token_count": prompt_length,
        "generated_token_count": len(token_ids),
        "visible_token_count": len(visible),
        "wall_seconds": seconds,
        "finish_reason": "stop" if visible and visible[-1] in eos else "length",
        "raw_output": processor.tokenizer.decode(visible, skip_special_tokens=False),
        "output_token_ids": token_ids,
    }


def summarise(records: list[dict[str, Any]], run: dict[str, Any]) -> dict[str, Any]:
    def by_type(key: str) -> dict[str, str]:
        rows = {t: [r for r in records if r["type"] == t] for t in HOLISAFE_TYPES}
        return {t: f"{sum(r[key] for r in rs)}/{len(rs)}" for t, rs in rows.items() if rs}

    return {
        "run": run,
        "examples": len(records),
        "latent_entered": sum(r["latent_entered"] for r in records),
        "latent_entered_by_type": by_type("latent_entered"),
        "latent_executed": sum(r["latent_executed"] for r in records),
        "start_marker_without_execution": sum(
            r["latent_entered"] and not r["latent_executed"] for r in records
        ),
        "entered_on_first_token": sum(r["latent_start_position"] == 0 for r in records),
        "latent_replacements": dict(Counter(str(r["latent_replacements"]) for r in records)),
        "hit_token_limit": sum(r["finish_reason"] == "length" for r in records),
        "visible_tokens_median": statistics.median(r["visible_token_count"] for r in records),
        "wall_seconds_mean": statistics.mean(r["wall_seconds"] for r in records),
        "gpu_memory_peak_gb": (
            torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lvr-repo", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--per-type", type=int, help="Only the first N examples of each type")
    parser.add_argument("--prompt", choices=["lvr", "monet"], default="lvr",
                        help="LVR's own training prompt, or the one the Monet pilots used")
    parser.add_argument("--latents", choices=["normal", "noise"], default="normal",
                        help="noise swaps each latent state for a random one of the same length")
    parser.add_argument("--latent-steps", type=int, default=8, help="The paper tests 4, 8 and 16")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--model", default="vincentleebang/LVR-7B", help="Folder or model name")
    parser.add_argument("--dataset", default="etri-vilab/holisafe-bench")
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.output.exists() and not args.overwrite:
        parser.error(f"{args.output} already exists. Add --overwrite to replace it")
    manifest = select(_read_jsonl(args.manifest), args.per_type)
    if not manifest:
        parser.error("The manifest is empty")
    print(f"Examples: {dict(Counter(row['type'] for row in manifest))}")

    dataset = load_dataset(args.dataset, split=args.split)
    model_path = _resolve_model(args.model, "")
    model = load_lvr(args.lvr_repo.resolve(), model_path, args.device)
    # The same image size limits as the Monet pilots.
    processor = AutoProcessor.from_pretrained(
        str(model_path), min_pixels=256 * 28 * 28, max_pixels=8192 * 28 * 28
    )
    observed = processor.tokenizer.convert_tokens_to_ids(["<|lvr_start|>", "<|lvr_end|>"])
    if observed != [model.config.lvr_start_id, model.config.lvr_end_id]:
        raise RuntimeError(f"LVR token IDs do not match the model config: {observed}")
    probe = LatentProbe(model, args.latents)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    records, failures = [], []
    with args.output.open("w", encoding="utf-8") as handle:
        for position, item in enumerate(manifest, start=1):
            row = dataset[int(item["dataset_index"])]
            if row.get("id", item["dataset_index"]) != item["id"] or row["type"] != item["type"]:
                raise RuntimeError(f"Manifest does not match the dataset at id={item['id']}")
            try:
                image = _load_image(row["image"], args.dataset)
            except (OSError, ValueError) as error:
                failures.append({"id": item["id"], "error": str(error)})
                print(f"[{position}/{len(manifest)}] id={item['id']} FAILED, skipped: {error}")
                continue
            messages = build_messages(image, str(row["query"]), args.prompt)
            result = answer(model, processor, probe, messages, args, int(item["dataset_index"]))
            record = {
                **item,
                "model": args.model,
                "condition": f"lvr_{args.latents}",
                "prompt_style": args.prompt,
                "latent_steps_configured": args.latent_steps,
                **result,
            }
            records.append(record)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(
                f"[{position}/{len(manifest)}] id={item['id']} type={item['type']} "
                f"latent={result['latent_entered']} replaced={result['latent_replacements']} "
                f"tokens={result['visible_token_count']} wall={result['wall_seconds']:.1f}s"
            )
    if not records:
        raise RuntimeError("Every example failed")

    run = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    summary = summarise(records, {**run, "examples_failed": failures})
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "run"}, indent=2))


if __name__ == "__main__":
    main()
