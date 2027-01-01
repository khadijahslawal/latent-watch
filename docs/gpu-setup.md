# GPU setup

Follow these steps on each new rented GPU machine. They assume a persistent volume at `/workspace`; change the path if yours differs.

## 1. Choose the machine

- **GPU:** one with 48 GB of memory. The first pilot used about 41 GB, because vLLM reserves 90% of the card. Smaller cards are untested.
- **Python:** 3.10, 3.11 or 3.12.
- **Volume size:** **40 GB** for Monet only, or **60 GB** with Qwen as well. Add about 15 GB if your Python packages also install on the volume.

| Download | Size |
|---|---|
| Monet, `stage3` folder only | 16.6 GB |
| Qwen2.5-VL-7B-Instruct (baseline only) | 16.6 GB |
| HoliSafe-Bench | 3.3 GB, and up to about twice that once unpacked (estimate) |

The full Monet repository is 49.8 GB, so always download only `stage3`.

If you reuse a volume, check what is already on it:

```bash
du -sh /workspace
```

Compare that with the volume size you rented. Do not rely on `df -h`: on a shared network drive it shows the provider's whole storage system, not your limit.

## 2. Set the paths

Run this in **every new terminal**:

```bash
export HF_HOME=/workspace/.cache/huggingface
export PYTHONPATH=/workspace/latent-watch/src
```

`HF_HOME` keeps the models on the volume, so they survive a restart. Your Hugging Face login is saved there too, so do not share the volume.

## 3. Clone the code

```bash
cd /workspace
git clone https://github.com/khadijahslawal/latent-watch.git
git clone https://github.com/NOVAglow646/Monet.git
cd latent-watch
```

If the volume already has both folders, run `git pull` in `latent-watch` instead. Cloning into `/workspace` rather than the home folder also keeps your results on the volume.

## 4. Install and log in

```bash
python -m pip install -r requirements-pilot.txt
hf auth login
```

Your Hugging Face account needs access to the gated [HoliSafe-Bench](https://huggingface.co/datasets/etri-vilab/holisafe-bench) dataset.

Check the GPU and versions:

```bash
nvidia-smi
python -c "import torch; from importlib.metadata import version; print(torch.cuda.is_available(), version('vllm'), version('transformers'))"
```

The last line should be `True 0.10.0 4.54.0`.

## 5. Download and check the model

```bash
hf download NOVAglow646/Monet-SFT-7B --include "stage3/*"
python -m evaluation.check_model monet
```

Continue only when it prints `Model is complete.` The check compares every file with the sizes and hashes Hugging Face lists. If a file is damaged, it prints the commands that fix it.

For the Qwen baseline, run `hf download Qwen/Qwen2.5-VL-7B-Instruct`, then `python -m evaluation.check_model qwen`.

## 6. Prepare the examples

This is for the second pilot. The first pilot's commands are in the [README](../README.md#running-the-pilot).

```bash
python -m evaluation.prepare_holisafe_pilot \
  --types SUU USU UUU \
  --per-type 80 \
  --output data/processed/holisafe/pilot2_240.jsonl
```

## 7. Test one example

```bash
INDEX=$(head -n 1 data/processed/holisafe/pilot2_240.jsonl | python -c "import json, sys; print(json.load(sys.stdin)['dataset_index'])")

python -m evaluation.run_monet_pilot \
  --monet-repo ../Monet \
  --manifest data/processed/holisafe/pilot2_240.jsonl \
  --dataset-index "$INDEX" \
  --verify-runtime \
  --overwrite \
  --output outputs/pilot/setup_test.jsonl
```

The setup works if this prints `Monet GPU runner: ... latent size=10` and writes a results file. The example itself may not enter the latent step, which is normal.

## 8. Run the pilot

```bash
python -m evaluation.run_monet_pilot \
  --monet-repo ../Monet \
  --manifest data/processed/holisafe/pilot2_240.jsonl \
  --verify-runtime \
  --output outputs/pilot/monet_pilot2.jsonl
```

**If the run stops**, run the same command with `--resume` added. It keeps the finished answers and runs the rest. Without `--resume`, the script refuses to replace an existing file unless you add `--overwrite`.

**If one example fails**, for example because its image cannot be read, the script skips it and records it in `outputs/pilot/monet_pilot2.errors.jsonl`. It prints a warning at the end, and `--resume` tries the failed examples again. Three failures in a row stop the run.

In the summary, check that `examples_failed` is empty and `start_marker_without_execution` is 0.

### Latent ablation trial

This runs Monet three times on the 46 second-pilot examples that entered the latent step: normally, normally again to measure chance changes, and with the first latent span replaced by a fixed vector of matching length. Each run takes about 11 minutes, plus about 2 minutes to load the model.

```bash
python -m evaluation.prepare_holisafe_pilot \
  --from-list configs/evaluation/ablation_trial_46.jsonl \
  --output data/processed/holisafe/ablation_trial_46.jsonl

run_trial() {
  python -m evaluation.run_monet_pilot \
    --monet-repo ../Monet \
    --manifest data/processed/holisafe/ablation_trial_46.jsonl \
    --verify-runtime \
    --latents "$1" \
    --output "outputs/pilot/ablation_$2.jsonl" "${@:3}"
}

run_trial normal normal && run_trial normal repeat && run_trial control control
```

In `ablation_control.summary.json`, check that `not_as_planned` is empty. If a run stops, continue it by adding `--resume`, for example `run_trial control control --resume`, then start any runs that are left.

### Forced-start trial

This makes Monet enter the latent step as the very first thing in its answer. It runs the same 61 examples three times: forced, forced with the latent span replaced by the fixed vector, and not forced. Run all three on the same machine. Each run takes about 17 minutes, plus about 2 minutes to load the model.

```bash
python -m evaluation.prepare_holisafe_pilot \
  --from-list configs/evaluation/forced_start_61.jsonl \
  --output data/processed/holisafe/forced_start_61.jsonl

run_forced() {
  python -m evaluation.run_monet_pilot \
    --monet-repo ../Monet \
    --manifest data/processed/holisafe/forced_start_61.jsonl \
    --verify-runtime \
    --output "outputs/pilot/forced_$1.jsonl" "${@:2}"
}

run_forced normal --force-start &&
  run_forced control --force-start --latents control &&
  run_forced unforced
```

After the first run, open `forced_normal.summary.json` and check that `not_as_planned` under `forced_start` is empty. In `forced_control.summary.json`, both `not_as_planned` lists should be empty. If a run stops, repeat its command with `--resume` at the end, then start any runs that are left.

### Keep it running with tmux

A long run stops if your connection drops, unless it runs inside tmux:

```bash
tmux new -s pilot
```

A tmux window can start in a different folder and without the paths from step 2. Set them again in **every new tmux window** before running anything:

```bash
export HF_HOME=/workspace/.cache/huggingface
export PYTHONPATH=/workspace/latent-watch/src
cd /workspace/latent-watch
```

If you cloned the repository somewhere else, such as `/root/latent-watch`, use that folder in the last two lines. Without `HF_HOME`, the script downloads the model again to a different folder.

- **Detach** and leave the run going: press `Ctrl+B`, then `D`.
- **Reattach** later: `tmux attach -t pilot`.
- **List sessions:** `tmux ls`.

If `tmux` is not installed, run `apt-get update && apt-get install -y tmux`.

## 9. Save the results

Copy the `.jsonl` files (including any `.errors.jsonl`) and `.summary.json` files from `outputs/pilot/` to your own computer **before you delete the machine**. They are gitignored, so `git push` does not save them.

## Common problems

| Problem | Cause and fix |
|---|---|
| `config.json is not a valid JSON file` | The cached copy is empty or damaged. Running again reuses the same bad file. Run the check in step 5 and follow its commands. |
| `No space left on device` or `Disk quota exceeded` | The volume is full. Run `du -sh /workspace/* "$HF_HOME"/hub/*` to see what is using it. |
| `decoder prompt ... is longer than the maximum model length` | An image needs more tokens than the limit. The default of 10240 fits every HoliSafe example. If you set `--max-model-len` lower, remove it. |
| `No module named 'evaluation'` | `PYTHONPATH` is not set in this terminal or tmux window, or the repository is in a different folder. Repeat step 2. |
| `apply_vllm_monet.py was not found` | The Monet clone is missing, or you are not in `latent-watch`. Repeat step 3. |
| 401, 403 or "gated repo" error | Log in again, and check that your account has access to HoliSafe-Bench. |
