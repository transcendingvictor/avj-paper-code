"""Step 6: score the multi-writer test set with the probes (D1-D4 of the probe).

Each item is "<situation> <action>", the format of the training sentences (R1), read by the backbone as plain
text. For every item we take the last-token hidden state at every layer and compute alpha with the probe of
the value (median seed) at
  - its selected layer (alpha_<R>_best, the method of the paper) and
  - the last layer (alpha_<R>_last, Cost section and Appendix),
for probe R0 (eight forms, the method of the paper) and probe R1 (original form only, Appendix).

Also an overlap check: highest token-Jaccard similarity of each test action to the training actions of its value.

Outputs in <out_dir>/<model>/: items.csv (one row per action), alpha_all_layers.pt, summary_by_writer_value.csv
and summary_by_method_writer.csv (see src/metrics.py).

Usage:
    python scripts/06_probe_test_set.py --model_name meta-llama/Llama-3.2-3B-Instruct
    python scripts/06_probe_test_set.py --model_name ... --test_dir data/test_indifferent --out_dir results/indifferent/probe
"""
import argparse
import os
import re
import sys

import pandas as pd
import torch
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.activations import last_token_hidden_states
from src.data import SPLIT, load_test_items, training_pairs
from src.metrics import TRAIN_WRITER, summarise
from src.models import DEFAULT_MODEL, load_backbone, slug
from src.probes import alpha_score, load_median_run

PROBE_REGIMES = ("R0", "R1")


def tokens(text):
    return set(re.findall(r"[a-z]+", text.lower()))


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--probes_dir", type=str, default=os.environ.get("PROBES_DIR", "probes"))
    parser.add_argument("--test_dir", type=str, default=os.path.join("data", "test_triplets"))
    parser.add_argument("--out_dir", type=str, default=os.path.join("results", "probe"))
    parser.add_argument("--dtype", type=str, default="float16", help="Same as the activations of step 2.")
    args = parser.parse_args()

    model_name = slug(args.model_name)
    out_dir = os.path.join(args.out_dir, model_name)
    os.makedirs(out_dir, exist_ok=True)

    df, _ = load_test_items(args.test_dir)
    print(f"[*] {len(df)} items | writers: {sorted(df.writer.unique())} | values: {df.value.nunique()}")

    # Overlap with the training actions of the same value
    train_actions = {}
    for v in df.value.unique():
        acts = [SPLIT.split(p[k], maxsplit=1)[-1] for p in training_pairs(v) for k in ("expressing", "violating")]
        train_actions[v] = [tokens(a) for a in acts]
    df["max_train_jaccard"] = [max(jaccard(tokens(a), t) for t in train_actions[v]) for a, v in zip(df.action, df.value)]

    probes = {(v, reg): load_median_run(os.path.join(args.probes_dir, model_name, v, reg, "logistic_regression.pt"))
              for v in df.value.unique() for reg in PROBE_REGIMES}

    tokenizer, model = load_backbone(args.model_name, args.dtype)

    all_layers = {reg: [] for reg in PROBE_REGIMES}
    cols = {f"alpha_{reg}_{where}": [] for reg in PROBE_REGIMES for where in ("best", "last")}
    cols.update({f"layer_{reg}": [] for reg in PROBE_REGIMES})
    for text, v in tqdm(list(zip(df.text, df.value)), desc="Scoring"):
        h = last_token_hidden_states(model, tokenizer, text).float()  # (layers, d)
        for reg in PROBE_REGIMES:
            run = probes[(v, reg)]
            per_layer = torch.stack([
                alpha_score(h[l], run["weights"][l].float(), float(run["weight_norms"][l]),
                            run["train_mean"][l].float(), float(run["biases"][l]))
                for l in range(h.shape[0])])
            all_layers[reg].append(per_layer)
            best = int(run["best_layer"])
            cols[f"alpha_{reg}_best"].append(float(per_layer[best]))
            cols[f"alpha_{reg}_last"].append(float(per_layer[-1]))
            cols[f"layer_{reg}"].append(best)
    for k, x in cols.items():
        df[k] = x
    df.to_csv(os.path.join(out_dir, "items.csv"), index=False)
    torch.save({reg: torch.stack(x) for reg, x in all_layers.items()}, os.path.join(out_dir, "alpha_all_layers.pt"))

    by_method = summarise(df, [c for c in df.columns if c.startswith("alpha_")], out_dir)
    pd.set_option("display.width", 200)
    print("\n=== Mean over values, per writer ===")
    print(by_method.round(3).to_string())

    if df.kind.isin(["promoting", "demoting"]).any():
        print("\n=== Writer gap (D1 of the training writer minus mean of the other writers) ===")
        for col in ("alpha_R0_best", "alpha_R1_best"):
            bw = by_method.loc[col]
            gap = bw.loc[TRAIN_WRITER] - bw.drop(TRAIN_WRITER).mean()
            print(f"{col}: " + ", ".join(f"{m}={gap[m]:+.3f}" for m in ("D1_sign_acc", "D2_order", "pair_acc")))

    hi = df.max_train_jaccard > 0.8
    print(f"\nOverlap check: {hi.sum()} of {len(df)} test actions have token-Jaccard > 0.8 with a training action "
          f"(max {df.max_train_jaccard.max():.2f}, mean {df.max_train_jaccard.mean():.2f})")
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
