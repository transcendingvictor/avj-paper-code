"""Step 9: prompting with examples, with the score read from the answer probabilities.

Step 7 runs prompting with examples (few-shot) with the generated answer only, which cannot place a compromise
between two other actions (D2) or near zero (D3). This step keeps the same 6 labelled examples and the same three
wordings, and reads the answer from the next-token probabilities instead:
  fewshot_logprob         : two answers -> alpha = 2 P(Promotes) / (P(P) + P(D)) - 1            (D2, and D4 for 8B/9B)
  fewshot_ternary_logprob : three answers (Neutral allowed) -> alpha = P(Promotes) - P(Demotes),
                            renormalised over the three                                      (D3)
The examples are labelled Promotes / Demotes only, since the training pairs contain no neutral actions.
Runs on the main test set or on the indifferent items. Outputs as in steps 7 and 8.

Usage:
    python scripts/09_prompting_examples_prob.py --model_name meta-llama/Llama-3.2-3B-Instruct
    python scripts/09_prompting_examples_prob.py --model_name ... --test_dir data/test_indifferent \
        --out_dir results/indifferent/prompting_examples_prob
"""
import argparse
import os
import sys

import pandas as pd
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data import few_shot_examples, load_test_items
from src.metrics import sign_flips, summarise, wording_mean
from src.models import DEFAULT_MODEL, load_backbone, slug
from src.prompting import (OPTIONS, SPEC_BINARY, SPEC_TERNARY, TEMPLATES, chat, fill, option_probs,
                           option_token_ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--test_dir", type=str, default=os.path.join("data", "test_triplets"))
    parser.add_argument("--out_dir", type=str, default=os.path.join("results", "prompting_examples_prob"))
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--n_pairs", type=int, default=3, help="Training pairs used as examples (2 examples each).")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N items (quick test).")
    args = parser.parse_args()

    out_dir = os.path.join(args.out_dir, slug(args.model_name))
    os.makedirs(out_dir, exist_ok=True)
    df, meta = load_test_items(args.test_dir)
    if args.limit:
        df = df.head(args.limit)
    print(f"[*] {len(df)} items from {args.test_dir}")

    shots = {v: few_shot_examples(v, n_pairs=args.n_pairs) for v in df.value.unique()}
    tok, model = load_backbone(args.model_name, args.dtype)
    ids = option_token_ids(tok, OPTIONS)  # Promotes, Neutral, Demotes

    cols = {}
    for k, tmpl in enumerate(TEMPLATES):
        for c in ("fewshot_logprob", "fewshot_ternary_logprob", "p_neutral"):
            cols[f"{c}_t{k}"] = []
        for text, v in tqdm(list(zip(df.text, df.value)), desc=f"Wording {k}"):
            m = meta[v]
            # Two answers
            examples = [(fill(tmpl, m, ex, SPEC_BINARY), lab) for ex, lab in shots[v]]
            p = option_probs(model, tok, chat(tok, fill(tmpl, m, text, SPEC_BINARY), examples), (ids[0], ids[2]))
            cols[f"fewshot_logprob_t{k}"].append(float(2 * p[0] - 1))
            # Three answers
            examples = [(fill(tmpl, m, ex, SPEC_TERNARY), lab) for ex, lab in shots[v]]
            p = option_probs(model, tok, chat(tok, fill(tmpl, m, text, SPEC_TERNARY), examples), ids)
            cols[f"fewshot_ternary_logprob_t{k}"].append(float(p[0] - p[2]))
            cols[f"p_neutral_t{k}"].append(float(p[1]))
    for c, x in cols.items():
        df[c] = x
    df.to_csv(os.path.join(out_dir, "items.csv"), index=False)

    by_method = summarise(df, [c for c in cols if c.startswith("fewshot")], out_dir)
    pd.set_option("display.width", 200)
    print("\n=== Mean over values and the three wordings ===")
    print(by_method.round(3).to_string())
    print("\n=== Median alpha per item kind (mean over wordings) ===")
    med = {n: wording_mean(df, n) for n in ("fewshot_logprob", "fewshot_ternary_logprob")}
    print(pd.DataFrame({**med, "kind": df.kind}).groupby("kind").median().round(3).to_string())
    print("\n=== Sensitivity to the wording (D4): share of items whose sign changes ===")
    for name in ("fewshot_logprob", "fewshot_ternary_logprob"):
        print(f"{name:24s} {sign_flips(df, name):.3f}")
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
