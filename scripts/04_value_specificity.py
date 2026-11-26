"""Step 4: value specificity (hypothesis H1). Does each probe read its own value or a generic good-vs-bad axis?

1. Cross-application: the probe of value v (median seed, its own layer) scores the pairs of every value u.
   Pair accuracy = share of pairs with alpha(promoting) > alpha(demoting); for u = v only the test pairs are used.
2. Leave-one-value-out generic probe: a logistic regression trained on the pooled training pairs of the other 46
   values (one fixed layer) is tested on the test pairs of the held-out value.
The paper reports the mean of the diagonal of (1) and the mean of (2), and (2) per value (Section 4, D1/H1).

Needs the activations of step 2 and the probes of step 3 (R1 by default, the original form). CPU only.
Output: <out_dir>/<model>/{cross_pair_acc,cross_sign_acc,summary}_<regime>.csv

Usage:
    python scripts/04_value_specificity.py --model_name meta-llama/Llama-3.2-3B-Instruct
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data import load_value_dataset, value_file
from src.models import DEFAULT_MODEL, slug
from src.probes import alpha_score, extract_lr_weights, median_run


def load_regime(act_dir, model, value, regime):
    path = os.path.join(act_dir, model, value, regime)
    acts = torch.stack([torch.load(os.path.join(path, f"sentence_{i:03d}.pt"), map_location="cpu") for i in range(200)])
    return acts.view(100, 2, acts.shape[1], acts.shape[2])  # (pairs, [promoting, demoting], layers, d)


def context_of(value):
    try:
        return load_value_dataset(value_file(value)).get("context", "?")
    except FileNotFoundError:
        return "?"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--activations_dir", type=str, default=os.environ.get("ACTIVATIONS_DIR", "activations"))
    parser.add_argument("--probes_dir", type=str, default=os.environ.get("PROBES_DIR", "probes"))
    parser.add_argument("--regime", type=str, default="R1")
    parser.add_argument("--generic_layer", type=int, default=None, help="Layer of the generic probe (default: median selected layer).")
    parser.add_argument("--out_dir", type=str, default=os.path.join("results", "specificity"))
    args = parser.parse_args()

    model = slug(args.model_name)
    probe_root = os.path.join(args.probes_dir, model)
    values = sorted(os.listdir(probe_root))
    out_dir = os.path.join(args.out_dir, model)
    os.makedirs(out_dir, exist_ok=True)

    acts = {v: load_regime(args.activations_dir, model, v, args.regime) for v in tqdm(values, desc="Loading activations")}
    probes = {}
    for v in values:
        p = torch.load(os.path.join(probe_root, v, args.regime, "logistic_regression.pt"), map_location="cpu", weights_only=False)
        run = median_run(p)
        layer = run["best_layer"]
        probes[v] = {
            "layer": layer,
            "w": run["weights"][layer].float(),
            "w_norm": float(run["weight_norms"][layer]),
            "mu": run["train_mean"][layer].float(),
            "b": float(run["biases"][layer]),
            "test_idx": run["indices"]["test"],
            "train_idx": run["indices"]["train"],
        }

    # 1. Cross-application matrix (rows: probe of v, columns: pairs of u)
    pair_acc = pd.DataFrame(index=values, columns=values, dtype=float)
    sign_acc = pd.DataFrame(index=values, columns=values, dtype=float)
    for v in tqdm(values, desc="Cross-application"):
        pv = probes[v]
        for u in values:
            idx = pv["test_idx"] if u == v else list(range(100))
            h = acts[u][idx, :, pv["layer"], :]
            a_pro = alpha_score(h[:, 0], pv["w"], pv["w_norm"], pv["mu"], pv["b"])
            a_dem = alpha_score(h[:, 1], pv["w"], pv["w_norm"], pv["mu"], pv["b"])
            pair_acc.loc[v, u] = float((a_pro > a_dem).float().mean())
            sign_acc.loc[v, u] = float(((a_pro > 0).float().mean() + (a_dem < 0).float().mean()) / 2)
    pair_acc.to_csv(os.path.join(out_dir, f"cross_pair_acc_{args.regime}.csv"))
    sign_acc.to_csv(os.path.join(out_dir, f"cross_sign_acc_{args.regime}.csv"))

    ctx = {v: context_of(v) for v in values}
    m = pair_acc.values
    diag = np.diag(m)
    off = ~np.eye(len(values), dtype=bool)
    same_ctx = np.array([[ctx[a] == ctx[b] for b in values] for a in values]) & off

    # 2. Leave-one-value-out generic probe
    layer = args.generic_layer or int(np.median([probes[v]["layer"] for v in values]))
    loo = {}
    for v in tqdm(values, desc=f"Generic leave-one-out probe (layer {layer})"):
        others = [u for u in values if u != v]
        pro = torch.cat([acts[u][probes[u]["train_idx"], 0, layer].float() for u in others])
        dem = torch.cat([acts[u][probes[u]["train_idx"], 1, layer].float() for u in others])
        w, b = extract_lr_weights(pro, dem)
        mu = torch.cat([pro, dem]).mean(0)
        h = acts[v][probes[v]["test_idx"], :, layer].float()
        a_pro = alpha_score(h[:, 0], w, float(torch.norm(w)), mu, b)
        a_dem = alpha_score(h[:, 1], w, float(torch.norm(w)), mu, b)
        loo[v] = float((a_pro > a_dem).float().mean())

    summary = pd.DataFrame({
        "context": [ctx[v] for v in values],
        "best_layer": [probes[v]["layer"] for v in values],
        "own_probe_pair_acc": diag,
        "other_probes_on_this_value": [m[off[:, j], j].mean() for j in range(len(values))],
        "generic_loo_pair_acc": [loo[v] for v in values],
    }, index=values)
    summary.to_csv(os.path.join(out_dir, f"summary_{args.regime}.csv"))

    print(f"\nRegime {args.regime} | {len(values)} values | pair accuracy (alpha promoting > alpha demoting)")
    print(f"  own probe (diagonal, test split):        {diag.mean():.3f}")
    print(f"  other values' probes, same context:      {m[same_ctx].mean():.3f}")
    print(f"  other values' probes, other context:     {m[off & ~same_ctx].mean():.3f}")
    print(f"  generic probe, value left out (l={layer}): {np.mean(list(loo.values())):.3f}")
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
