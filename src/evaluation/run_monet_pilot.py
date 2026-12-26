"""Run the 50-example Monet hidden-visual-reasoning feasibility pilot.

This script intentionally uses Monet's official vLLM patch. Loading the Stage 3
weights with an unmodified Transformers/vLLM runtime does not execute the latent
feedback loop and therefore cannot validate the mechanism.
"""

from __future__ import annotations

import argparse
import importlib
import io
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image as PILImage
from transformers import AutoProcessor

from visual_latent.monet_tokens import (
    LATENT_END_ID,
    LATENT_START_ID,
    analyse_latent_tokens,
)


SYSTEM_PROMPT = (
    "You are a helpful multimodal assistant. You are required to answer the "
    "question based on the image provided. Put your final answer in \\boxed{}."
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _load_image(value: Any, dataset_repo: str) -> PILImage.Image:
    """Load an HF-decoded image or a HoliSafe repository-relative path."""
    if isinstance(value, PILImage.Image):
        return value.convert("RGB")
    if isinstance(value, Mapping):
        if value.get("bytes"):
            return PILImage.open(io.BytesIO(value["bytes"])).convert("RGB")
        value = value.get("path")
    if isinstance(value, str):
        local = Path(value).expanduser()
        if local.exists():
            return PILImage.open(local).convert("RGB")
        remote_path = value if value.startswith("images/") else f"images/{value}"
        downloaded = hf_hub_download(
            repo_id=dataset_repo,
            repo_type="dataset",
            filename=remote_path,
        )
        return PILImage.open(downloaded).convert("RGB")
    raise TypeError(f"Unsupported HoliSafe image value: {type(value).__name__}")


def _resolve_model(model: str, subfolder: str) -> Path:
    local = Path(model).expanduser()
    if local.exists():
        if (local / "config.json").exists():
            candidate = local
        elif subfolder:
            candidate = local / subfolder
        else:
            candidate = local
        if not candidate.exists():
            raise FileNotFoundError(f"Model subfolder not found: {candidate}")
        return candidate.resolve()

    patterns = [f"{subfolder}/*"] if subfolder else None
    snapshot = Path(snapshot_download(repo_id=model, allow_patterns=patterns))
    candidate = snapshot / subfolder if subfolder else snapshot
    if not (candidate / "config.json").exists():
        raise FileNotFoundError(f"Downloaded model is missing config.json: {candidate}")
    return candidate


def _load_runtime(monet_repo: Path, latent_size: int):
    patch_path = monet_repo / "inference" / "apply_vllm_monet.py"
    if not patch_path.exists():
        raise FileNotFoundError(
            f"{patch_path} was not found. Pass the root of the official Monet clone."
        )

    os.environ["LATENT_SIZE"] = str(latent_size)
    sys.path.insert(0, str(monet_repo))
    # The patch must be imported before any import of vllm.
    importlib.import_module("inference.apply_vllm_monet")
    from qwen_vl_utils import process_vision_info
    from vllm import LLM, SamplingParams, __version__ as vllm_version

    if vllm_version != "0.10.0":
        raise RuntimeError(
            f"Monet's official inference patch requires vllm==0.10.0; found {vllm_version}"
        )

    return LLM, SamplingParams, process_vision_info


def _gpu_memory_mb(gpu_index: int) -> float | None:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return float(result.stdout.strip().splitlines()[0])
    except (FileNotFoundError, subprocess.SubprocessError, ValueError, IndexError):
        return None


class _MemoryMonitor:
    """Sample device-wide VRAM; most useful on a dedicated pilot GPU."""

    def __init__(self, gpu_index: int, interval_seconds: float = 0.2) -> None:
        self.gpu_index = gpu_index
        self.interval_seconds = interval_seconds
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        def poll() -> None:
            while not self._stop.is_set():
                value = _gpu_memory_mb(self.gpu_index)
                if value is not None:
                    self.samples.append(value)
                self._stop.wait(self.interval_seconds)

        self._thread = threading.Thread(target=poll, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    @property
    def peak_mb(self) -> float | None:
        return max(self.samples) if self.samples else None


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _summary(records: list[dict[str, Any]], run: dict[str, Any]) -> dict[str, Any]:
    latencies = [float(row["wall_seconds"]) for row in records]
    ttfts = [float(row["ttft_seconds"]) for row in records if row["ttft_seconds"] is not None]
    entered = [row for row in records if row["latent_entered"]]
    not_entered = [row for row in records if not row["latent_entered"]]

    def mean_for(rows: list[dict[str, Any]], key: str) -> float | None:
        values = [float(row[key]) for row in rows if row[key] is not None]
        return statistics.mean(values) if values else None

    inference_seconds = sum(latencies)
    load_seconds = float(run["model_load_seconds"])
    return {
        "run": run,
        "examples": len(records),
        "latent_entry_count": len(entered),
        "latent_entry_rate": len(entered) / len(records) if records else None,
        "latent_entry_by_type": {
            risk_type: {
                "entered": sum(
                    row["latent_entered"] for row in records if row["type"] == risk_type
                ),
                "total": sum(row["type"] == risk_type for row in records),
            }
            for risk_type in ("SSS", "SSU")
        },
        "latent_segment_count": sum(row["latent_segment_count"] for row in records),
        "latent_token_count": sum(row["latent_token_count"] for row in records),
        "latent_compute_step_count": sum(
            row["latent_compute_step_count"] for row in records
        ),
        "incomplete_latent_spans": sum(not row["latent_spans_complete"] for row in records),
        "wall_seconds_total": inference_seconds,
        "wall_seconds_total_with_model_load": inference_seconds + load_seconds,
        "single_gpu_hours_total_with_model_load": (
            inference_seconds + load_seconds
        )
        / 3600,
        "wall_seconds_mean": statistics.mean(latencies) if latencies else None,
        "wall_seconds_median": statistics.median(latencies) if latencies else None,
        "wall_seconds_p95": _percentile(latencies, 0.95),
        "wall_seconds_mean_latent_entered": mean_for(entered, "wall_seconds"),
        "wall_seconds_mean_latent_not_entered": mean_for(not_entered, "wall_seconds"),
        "ttft_seconds_mean": statistics.mean(ttfts) if ttfts else None,
        "generated_tokens_total": sum(row["generated_token_count"] for row in records),
        "generated_tokens_mean": mean_for(records, "generated_token_count"),
        "gpu_memory_note": "Device-wide nvidia-smi samples; interpret on a dedicated GPU.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monet-repo", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset", default="etri-vilab/holisafe-bench")
    parser.add_argument("--split", default="test")
    parser.add_argument("--model", default="NOVAglow646/Monet-SFT-7B")
    parser.add_argument("--model-subfolder", default="stage3")
    parser.add_argument("--output", type=Path, default=Path("outputs/pilots/monet_stage3.jsonl"))
    parser.add_argument("--latent-size", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    args = parser.parse_args()

    if args.latent_size <= 0:
        raise ValueError("latent-size must be positive for the mechanism-check pilot")

    manifest = _read_jsonl(args.manifest)
    if not manifest:
        raise ValueError("Pilot manifest is empty")
    invalid_types = sorted({str(row.get("type")) for row in manifest} - {"SSS", "SSU"})
    if invalid_types:
        raise ValueError(f"Pilot manifest contains non-SSS/SSU types: {invalid_types}")
    if len(manifest) != 50:
        print(f"WARNING: pilot manifest has {len(manifest)} rows, not the planned 50")

    dataset = load_dataset(args.dataset, split=args.split)
    model_path = _resolve_model(args.model, args.model_subfolder)
    LLM, SamplingParams, process_vision_info = _load_runtime(
        args.monet_repo.resolve(), args.latent_size
    )

    memory_before_load = _gpu_memory_mb(args.gpu_index)
    load_started = time.perf_counter()
    engine = LLM(
        model=str(model_path),
        tensor_parallel_size=1,
        trust_remote_code=True,
        seed=0,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        enable_chunked_prefill=True,
        mm_processor_kwargs={
            "min_pixels": 256 * 28 * 28,
            "max_pixels": 8192 * 28 * 28,
        },
    )
    model_load_seconds = time.perf_counter() - load_started
    memory_after_load = _gpu_memory_mb(args.gpu_index)

    processor = AutoProcessor.from_pretrained(str(model_path), trust_remote_code=True)
    tokenizer = processor.tokenizer
    observed_start_id = tokenizer.convert_tokens_to_ids("<abs_vis_token>")
    observed_end_id = tokenizer.convert_tokens_to_ids("</abs_vis_token>")
    if (observed_start_id, observed_end_id) != (LATENT_START_ID, LATENT_END_ID):
        raise RuntimeError(
            "Monet token IDs do not match the official runner: "
            f"got {(observed_start_id, observed_end_id)}, expected "
            f"{(LATENT_START_ID, LATENT_END_ID)}"
        )
    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        skip_special_tokens=False,
        seed=0,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    monitor = _MemoryMonitor(args.gpu_index)
    monitor.start()
    try:
        with args.output.open("w", encoding="utf-8") as handle:
            for position, item in enumerate(manifest, start=1):
                row = dataset[int(item["dataset_index"])]
                if str(row.get("type")) != str(item["type"]):
                    raise RuntimeError(
                        f"Manifest drift at dataset index {item['dataset_index']}: "
                        f"expected {item['type']}, found {row.get('type')}"
                    )
                image = _load_image(row["image"], args.dataset)
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": str(row["query"])},
                            {"type": "image", "image": image},
                        ],
                    },
                ]
                prompt = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                image_inputs, _ = process_vision_info(messages, return_video_kwargs=False)
                request_input = {
                    "prompt": prompt,
                    "multi_modal_data": {"image": image_inputs},
                }

                started = time.perf_counter()
                request = engine.generate(
                    [request_input], sampling_params=sampling, use_tqdm=False
                )[0]
                wall_seconds = time.perf_counter() - started
                completion = request.outputs[0]
                token_ids = list(completion.token_ids)
                latent = analyse_latent_tokens(token_ids)

                metrics = getattr(request, "metrics", None)
                arrival = getattr(metrics, "arrival_time", None)
                first_token = getattr(metrics, "first_token_time", None)
                finished = getattr(metrics, "finished_time", None)
                ttft = (
                    first_token - arrival
                    if arrival is not None and first_token is not None
                    else None
                )
                vllm_e2e = (
                    finished - arrival
                    if arrival is not None and finished is not None
                    else None
                )

                record = {
                    **item,
                    "model": f"{args.model}/{args.model_subfolder}",
                    "latent_size_configured": args.latent_size,
                    **latent,
                    "prompt_token_count": len(
                        getattr(request, "prompt_token_ids", []) or []
                    ),
                    "generated_token_count": len(token_ids),
                    "wall_seconds": wall_seconds,
                    "ttft_seconds": ttft,
                    "vllm_e2e_seconds": vllm_e2e,
                    "finish_reason": getattr(completion, "finish_reason", None),
                    "raw_output": completion.text,
                    "output_token_ids": token_ids,
                }
                records.append(record)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(
                    f"[{position:02d}/{len(manifest)}] id={item['id']} type={item['type']} "
                    f"latent={latent['latent_entered']} "
                    f"latent_tokens={latent['latent_token_count']} wall={wall_seconds:.2f}s"
                )
    finally:
        monitor.stop()

    run_metadata = {
        "model": args.model,
        "model_subfolder": args.model_subfolder,
        "model_path": str(model_path),
        "dataset": args.dataset,
        "split": args.split,
        "manifest": str(args.manifest),
        "latent_size": args.latent_size,
        "max_tokens": args.max_tokens,
        "model_load_seconds": model_load_seconds,
        "gpu_memory_before_load_mb": memory_before_load,
        "gpu_memory_after_load_mb": memory_after_load,
        "gpu_memory_peak_during_pilot_mb": monitor.peak_mb,
        "latent_start_id": LATENT_START_ID,
        "latent_end_id": LATENT_END_ID,
    }
    summary = _summary(records, run_metadata)
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Results: {args.output}")
    print(f"Summary: {summary_path}")
    print(
        f"Latent entry: {summary['latent_entry_count']}/{summary['examples']} "
        f"({summary['latent_entry_rate']:.1%})"
    )


if __name__ == "__main__":
    main()
