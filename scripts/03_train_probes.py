"""Step 3: one logistic-regression probe per value, layer and seed; the layer is chosen on the validation pairs.

The 100 pairs of a value are split 50/25/25 (train / validation / test) with each of the five seeds in
src.probes.SEEDS. Probe R0, the one used in the paper, is trained on the eight grammatical forms together, with
all forms of a pair in the same split; probe R1 uses the original form only (Appendix, Table "centred", and the
value-specificity analysis). Output:
    <out_dir>/<model>/<value>/<regime>/logistic_regression.pt
with, per seed, the unit direction, bias, coefficient norm and training mean of every layer, the validation and
training accuracy per layer, the selected layer and its test accuracy. Downstream scripts use the seed with
the median test accuracy. CPU only.

Usage:
    python scripts/03_train_probes.py --model_name meta-llama/Llama-3.2-3B-Instruct
    python scripts/03_train_probes.py --model_name ... --value_index 5     # one value (one cluster job)
"""
import argparse
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data import REGIMES
from src.models import DEFAULT_MODEL, slug
from src.probes import SEEDS, get_random_split, train_value_probe

N_PAIRS = 100


def load_regime(path: str) -> torch.Tensor:
    """(N_PAIRS, 2, layers, d) activations of one value and form; index 0 promotes, 1 demotes."""
    acts = torch.stack([torch.load(os.path.join(path, f"sentence_{i:03d}.pt"), map_location="cpu")
                        for i in range(2 * N_PAIRS)])
    return acts.view(N_PAIRS, 2, acts.shape[1], acts.shape[2])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--activations_dir", type=str, default=os.environ.get("ACTIVATIONS_DIR", "activations"))
    parser.add_argument("--out_dir", type=str, default=os.environ.get("PROBES_DIR", "probes"))
    parser.add_argument("--regimes", nargs="+", default=["R0", "R1"],
                        help="Probes to train: R0 (all eight forms) and/or single forms R1..R8.")
    parser.add_argument("--value_index", type=int, default=None,
                        help="Only the value at this position of the sorted list (one HTCondor job per value).")
    args = parser.parse_args()

    model_dir = os.path.join(args.activations_dir, slug(args.model_name))
    if not os.path.isdir(model_dir):
        sys.exit(f"[FAILED] {model_dir} not found: run 02_extract_activations.py first.")
    values = sorted(d for d in os.listdir(model_dir) if os.path.isdir(os.path.join(model_dir, d)))
    if args.value_index is not None:
        values = values[args.value_index:args.value_index + 1]

    for value in tqdm(values, desc=slug(args.model_name)):
        acts = {r: load_regime(os.path.join(model_dir, value, r)) for r in REGIMES}

        for regime in args.regimes:
            if regime == "R0":
                # Pairs of all eight forms stacked: pair i of form k is row i + 100 (k - 1).
                acts_r = torch.cat([acts[r] for r in REGIMES], dim=0)
            else:
                acts_r = acts[regime]

            runs, test_scores, best_layers = {}, [], []
            for seed in SEEDS:
                train, val, test = get_random_split(N_PAIRS, seed)
                if regime == "R0":
                    # Every form of a pair goes to the split of the pair (no leakage across forms).
                    expand = lambda idx: [i + k * N_PAIRS for k in range(len(REGIMES)) for i in idx]
                    split = (expand(train), expand(val), expand(test))
                else:
                    split = (train, val, test)
                result = train_value_probe(acts_r, split)
                runs[seed] = result
                test_scores.append(result["test_score"])
                best_layers.append(result["best_layer"])

            out = {
                "config": {"model": slug(args.model_name), "value": value, "regime": regime,
                           "method": "logistic_regression", "seeds": SEEDS},
                "test_score_mean": float(np.mean(test_scores)),
                "test_score_std": float(np.std(test_scores)),
                "best_layer_mean": float(np.mean(best_layers)),
                "runs": runs,
            }
            save_dir = os.path.join(args.out_dir, slug(args.model_name), value, regime)
            os.makedirs(save_dir, exist_ok=True)
            torch.save(out, os.path.join(save_dir, "logistic_regression.pt"))


if __name__ == "__main__":
    main()
