"""Step 2: last-token hidden states of every training sentence, at every layer, in the eight grammatical forms.

For each value file in data/sentences, the 200 sentences (100 pairs) are rewritten in the forms R1-R8 and run
through the backbone as plain text (no chat template). Output:
    <activations_dir>/<model>/<value>/<R1..R8>/sentence_XXX.pt   (num_layers + 1, d_model), float tensors
Sentence 2i promotes the value and sentence 2i + 1 demotes it. Existing files are skipped, so the job can be
resumed. About 13 GB for Llama 3.2 3B in float16.

Usage:
    python scripts/02_extract_activations.py --model_name meta-llama/Llama-3.2-3B-Instruct
"""
import argparse
import glob
import os
import sys

from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.activations import save_sentence_activations
from src.data import REGIMES, apply_regime, flatten_pairs_to_sentences, load_value_dataset
from src.models import DEFAULT_MODEL, load_backbone, slug


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--datasets_dir", type=str, default=os.path.join("data", "sentences"))
    parser.add_argument("--activations_dir", type=str, default=os.environ.get("ACTIVATIONS_DIR", "activations"))
    parser.add_argument("--device", type=str, default="auto", help="device_map for the backbone ('cuda', 'auto', 'cpu').")
    parser.add_argument("--dtype", type=str, default="float16")
    args = parser.parse_args()

    tokenizer, model = load_backbone(args.model_name, args.dtype, args.device)

    json_files = sorted(glob.glob(os.path.join(args.datasets_dir, "*.json")))
    if not json_files:
        sys.exit(f"[FAILED] No .json files in {args.datasets_dir}")
    print(f"[*] {len(json_files)} value files in {args.datasets_dir}")

    failed = []
    for file_path in tqdm(json_files, desc="Values", file=sys.stdout):
        try:
            dataset = load_value_dataset(file_path)
            sentences = flatten_pairs_to_sentences(dataset)
            value = dataset["value_name"].replace(" ", "_").replace("/", "-")
            for regime in REGIMES:
                out_dir = os.path.join(args.activations_dir, slug(args.model_name), value, regime)
                save_sentence_activations(model, tokenizer, [apply_regime(s, regime) for s in sentences], out_dir)
        except Exception as e:
            print(f"\n[!] Error processing {file_path}: {e}")
            failed.append(file_path)

    if failed:
        print(f"\n[FAILED] {len(failed)}/{len(json_files)} value files had errors:")
        for f in failed:
            print(f"  - {f}")
        sys.exit(1)
    print(f"\n[SUCCESS] Activations of {len(json_files)} value files saved.")


if __name__ == "__main__":
    main()
