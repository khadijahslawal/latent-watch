"""Check that a cached model matches Hugging Face before starting a GPU run.

The Hugging Face library reuses a cached file without checking its contents, so a
damaged file stays damaged on every rerun. This compares the size and hash of each
cached file with the ones Hugging Face lists for the same version.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from huggingface_hub import HfApi, constants, snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

MODELS = {
    "monet": ("NOVAglow646/Monet-SFT-7B", "stage3"),
    "qwen": ("Qwen/Qwen2.5-VL-7B-Instruct", ""),
}


def file_problem(path: Path, size: int, sha256: str | None, blob_id: str | None) -> str | None:
    """Return what is wrong with a file, or None if it matches."""
    if not path.exists():
        return "missing"
    actual = path.stat().st_size
    if actual != size:
        return f"wrong size: {actual} bytes, expected {size}"
    # Large files are listed by SHA-256, small ones by their Git blob ID.
    digest = hashlib.sha256() if sha256 else hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != (sha256 or blob_id):
        return "contents do not match"
    return None


def check_model(repo: str, subfolder: str) -> list[str]:
    patterns = [f"{subfolder}/*"] if subfolder else None
    snapshot = Path(snapshot_download(repo, allow_patterns=patterns, local_files_only=True))
    info = HfApi().model_info(repo, revision=snapshot.name, files_metadata=True)
    prefix = f"{subfolder}/" if subfolder else ""
    files = [item for item in info.siblings if item.rfilename.startswith(prefix)]
    if not files:
        raise RuntimeError(f"Hugging Face lists no files for {repo}/{subfolder}")

    problems = []
    for item in files:
        sha256 = item.lfs.sha256 if item.lfs else None
        problem = file_problem(snapshot / item.rfilename, item.size, sha256, item.blob_id)
        print(f"{'BAD' if problem else 'ok '} {item.rfilename}{f': {problem}' if problem else ''}")
        if problem:
            problems.append(item.rfilename)
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    repo, subfolder = MODELS[parser.parse_args().model]
    cache = Path(constants.HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}"
    include = f' --include "{subfolder}/*"' if subfolder else ""

    try:
        problems = check_model(repo, subfolder)
    except LocalEntryNotFoundError:
        sys.exit(f"{repo} is not downloaded. Run:\n  hf download {repo}{include}")
    if problems:
        sys.exit(
            f"\n{len(problems)} damaged or missing file(s). Delete this copy and download it again:\n"
            f'  rm -rf "{cache}"\n'
            f"  hf download {repo}{include}"
        )
    print("\nModel is complete.")


if __name__ == "__main__":
    main()
