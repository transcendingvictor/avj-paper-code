"""Download the six backbones into the Hugging Face cache ($HF_HOME), e.g. on a login node before submitting jobs.

The Llama models are gated: accept their licence on Hugging Face and log in first (`huggingface-cli login`).

Usage:
    python scripts/00_download_models.py                      # the six backbones of the paper
    python scripts/00_download_models.py --models_file cluster/models.txt
"""
import argparse
import os
import sys

from huggingface_hub import snapshot_download

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.models import BACKBONES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=None, help="Hugging Face ids (default: the six backbones).")
    parser.add_argument("--models_file", type=str, default=None, help="Text file with one Hugging Face id per line.")
    args = parser.parse_args()

    models = args.models or BACKBONES
    if args.models_file:
        with open(args.models_file) as f:
            models = [line.strip() for line in f if line.strip() and not line.startswith("#")]

    print(f"HF cache: {os.environ.get('HF_HOME', '~/.cache/huggingface')}")
    failed = []
    for name in models:
        try:
            snapshot_download(repo_id=name, library_name="transformers")
            print(f"[ok] {name}")
        except Exception as e:
            print(f"[failed] {name}: {e}")
            failed.append(name)
    if failed:
        sys.exit(f"{len(failed)} downloads failed: {failed}")


if __name__ == "__main__":
    main()
