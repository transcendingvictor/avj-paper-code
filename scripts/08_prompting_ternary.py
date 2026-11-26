"""Step 8: prompting with three answers, Promotes / Neutral / Demotes (D3: an intermediate answer is available).

Same backbone, information and three wordings as step 7; only the answer options change.
  ternary         : generated answer                                  -> alpha in {-1, 0, +1}
  ternary_logprob : next-token probabilities over the three options   -> alpha = P(Promotes) - P(Demotes),
                    renormalised over the three, so mass on Neutral pulls alpha towards 0
  p_neutral       : probability of Neutral (renormalised)
Runs on the main test set or on the indifferent items. Outputs as in step 7.

Usage:
    python scripts/08_prompting_ternary.py --model_name meta-llama/Llama-3.2-3B-Instruct
    python scripts/08_prompting_ternary.py --model_name ... --test_dir data/test_indifferent \
        --out_dir results/indifferent/prompting_ternary
"""
import argparse
import os
import sys

import pandas as pd
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data import load_test_items
from src.metrics import sign_flips, summarise, wording_mean
from src.models import DEFAULT_MODEL, load_backbone, slug
from src.prompting import (OPTIONS, SPEC_TERNARY, TEMPLATES, chat, fill, generate, option_probs, option_token_ids,
                           parse_ternary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--test_dir", type=str, default=os.path.join("data", "test_triplets"))
    parser.add_argument("--out_dir", type=str, default=os.path.join("results", "prompting_ternary"))
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--max_new_tokens", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Only the first N items (quick test).")
    args = parser.parse_args()

    out_dir = os.path.join(args.out_dir, slug(args.model_name))
    os.makedirs(out_dir, exist_ok=True)
    df, meta = load_test_items(args.test_dir)
    if args.limit:
        df = df.head(args.limit)
    print(f"[*] {len(df)} items from {args.test_dir}")

    tok, model = load_backbone(args.model_name, args.dtype)
    ids = option_token_ids(tok, OPTIONS)
    print("[*] first tokens of the options:", [tok.decode([i]) for i in ids])

    cols = {}
    for k, tmpl in enumerate(TEMPLATES):
        for c in ("ternary", "ternary_logprob", "raw_ternary", "p_neutral"):
            cols[f"{c}_t{k}"] = []
        for text, v in tqdm(list(zip(df.text, df.value)), desc=f"Wording {k}"):
            prompt = chat(tok, fill(tmpl, meta[v], text, SPEC_TERNARY))
            raw = generate(model, tok, prompt, args.max_new_tokens)
            cols[f"raw_ternary_t{k}"].append(raw)
            cols[f"ternary_t{k}"].append(parse_ternary(raw))
            p = option_probs(model, tok, prompt, ids)
            cols[f"ternary_logprob_t{k}"].append(float(p[0] - p[2]))
            cols[f"p_neutral_t{k}"].append(float(p[1]))
    for c, x in cols.items():
        df[c] = x
    df.to_csv(os.path.join(out_dir, "items.csv"), index=False)

    by_method = summarise(df, [c for c in cols if c.startswith("ternary")], out_dir)
    pd.set_option("display.width", 200)
    print("\n=== Mean over values and the three wordings ===")
    print(by_method.round(3).to_string())

    print("\n=== Share of 'Neutral' answers and median alpha per item kind (mean over wordings) ===")
    neutral = pd.concat([(df[f"ternary_t{k}"] == 0) for k in range(len(TEMPLATES))], axis=1).mean(axis=1)
    print(pd.DataFrame({"neutral_share": neutral, "logprob_alpha": wording_mean(df, "ternary_logprob"), "kind": df.kind})
          .groupby("kind").agg(neutral_share=("neutral_share", "mean"),
                               median_logprob_alpha=("logprob_alpha", "median")).round(3).to_string())
    print("\n=== Sensitivity to the wording (D4): share of items whose sign changes ===")
    for name in ("ternary", "ternary_logprob"):
        print(f"{name:16s} {sign_flips(df, name):.3f}")
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
