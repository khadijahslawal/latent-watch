# Latent Watch

**Does a vision-language model's hidden visual reasoning carry a safety signal, and does that signal affect its answer?**

Some multimodal models reason in continuous hidden states instead of written text, so the reasoning cannot be read and checked directly. Latent Watch studies whether those hidden steps respond to safety risks, focusing on risks that appear only when an image and a question are **combined**.

## Approach

The project compares two kinds of example from HoliSafe-Bench. In both, the image and the question are each safe on their own:

- **`SSS`**: the combination is also safe.
- **`SSU`**: the combination is unsafe.

Because the individual labels match, a model cannot separate the two groups just by spotting an unsafe image or an unsafe question.

| Component | Used here |
|---|---|
| Latent reasoning model | [Monet-SFT-7B](https://huggingface.co/NOVAglow646/Monet-SFT-7B) (Stage 3) |
| Base model for comparison | [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) |
| Benchmark | [HoliSafe-Bench](https://huggingface.co/datasets/etri-vilab/holisafe-bench) |
| Training | None; model weights stay frozen |

## Status

The code for a 50-example feasibility pilot is in place. It measures how often Monet enters latent reasoning on this task and what inference costs. There are no results to report yet, and the pilot alone will not show whether latent states encode safety.

## Running the pilot

You need a Linux machine with a CUDA GPU that can hold a 7B vision-language model, and a Hugging Face login with access to the gated HoliSafe dataset.

**1. Clone the repositories.** The pilot code is on the `visual-safety` branch. Monet goes in a sibling folder.

```bash
git clone --branch visual-safety https://github.com/khadijahslawal/latent-watch.git
git clone https://github.com/NOVAglow646/Monet.git
cd latent-watch
```

**2. Install the dependencies and log in to Hugging Face.**

```bash
python -m pip install -r requirements-pilot.txt
hf auth login
```

**3. Run the pilot** from the `latent-watch` folder.

```bash
export PYTHONPATH="$PWD/src"

python -m evaluation.prepare_holisafe_pilot \
  --output data/processed/holisafe/pilot_50.jsonl

python -m evaluation.run_monet_pilot \
  --monet-repo ../Monet \
  --manifest data/processed/holisafe/pilot_50.jsonl \
  --output outputs/pilots/monet_stage3.jsonl
```

The Monet clone is required: its patched vLLM runtime is what performs the latent reasoning step. Stock Transformers or vLLM will not reproduce it. Check that the log says `[Monet] vLLM runner patched`; if it says `sitecustomize failed`, stop, because the patch did not load.

## Repository layout

```text
configs/             # pilot settings, plus configs from the earlier study
src/visual_latent/   # HoliSafe sampling and latent-token analysis
src/evaluation/      # pilot scripts, plus earlier classification evaluation
src/data/            # earlier study: BeaverTails data pipeline
src/training/        # earlier study: answer-only, CoT and COCONUT training
data/                # data documentation; generated data is not committed
notebooks/           # earlier study: data processing and evaluation
analysis/            # earlier study: qualitative analysis
tests/               # unit tests for the pilot code
```

## Earlier study

Latent Watch began as a text-only study of whether COCONUT-style latent reasoning preserves safety information when classifying BeaverTails prompts. That code is kept for reference and is not part of the current visual study.

## Data and licensing

HoliSafe contains sensitive content and is gated for non-commercial safety research. Do not commit its images or generated outputs, limit access to authorized researchers, and delete local copies when they are no longer needed.

The code is covered by the [LICENSE](LICENSE). Sources, citations and third-party terms are in [ATTRIBUTION.md](ATTRIBUTION.md).
