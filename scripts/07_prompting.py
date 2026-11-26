"""Step 7: prompting contenders on the multi-writer test set, with the same backbone and the same information as
the probe (name, defining goal and context of the value; examples taken from the same training pairs).

Formats, each run with the three wordings of src/prompting.TEMPLATES (columns <format>_t0.._t2):
  zero_shot : generated answer, Promotes / Demotes                       -> alpha in {-1, +1}
  few_shot  : same, after 6 labelled examples (3 training pairs)        -> alpha in {-1, +1}   (prompting + examples)
  likert    : generated integer from -2 to +2                           -> alpha = x / 2
  logprob   : zero-shot prompt, next-token probabilities                -> alpha = 2 P(Promotes) / (P(P) + P(D)) - 1
Greedy decoding, no intermediate reasoning. Unparseable answers get alpha = NaN and count as wrong.

Outputs in <out_dir>/<model>/: items.csv, summary_by_writer_value.csv, summary_by_method_writer.csv.

Usage:
    python scripts/07_prompting.py --model_name meta-llama/Llama-3.2-3B-Instruct
    python scripts/07_prompting.py --model_name ... --test_dir data/test_indifferent --out_dir results/indifferent/prompting
"""
import argparse
import os
import sys

import pandas as pd
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data import few_shot_examples, load_test_items
from src.metrics import sign_flips, summarise
from src.models import DEFAULT_MODEL, load_backbone, slug
from src.prompting import (SPEC_BINARY, SPEC_LIKERT, TEMPLATES, chat, fill, generate, option_probs,
                           option_token_ids, parse_binary, parse_likert)

FORMATS = ("zero_shot", "few_shot", "likert", "logprob")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--test_dir", type=str, default=os.path.join("data", "test_triplets"))
    parser.add_argument("--out_dir", type=str, default=os.path.join("results", "prompting"))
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

    shots = {v: few_shot_examples(v, n_pairs=3) for v in df.value.unique()}
    tok, model = load_backbone(args.model_name, args.dtype)
    ids = option_token_ids(tok, ("Promotes", "Demotes"))

    cols = {}
    for k, tmpl in enumerate(TEMPLATES):
        for name in FORMATS:
            cols[f"{name}_t{k}"] = []
        cols[f"raw_likert_t{k}"] = []
        for text, v in tqdm(list(zip(df.text, df.value)), desc=f"Wording {k}"):
            m = meta[v]
            binary = fill(tmpl, m, text, SPEC_BINARY)
            examples = [(fill(tmpl, m, ex, SPEC_BINARY), lab) for ex, lab in shots[v]]
            p_zero = chat(tok, binary)
            cols[f"zero_shot_t{k}"].append(parse_binary(generate(model, tok, p_zero, args.max_new_tokens)))
            cols[f"few_shot_t{k}"].append(parse_binary(generate(model, tok, chat(tok, binary, examples), args.max_new_tokens)))
            raw = generate(model, tok, chat(tok, fill(tmpl, m, text, SPEC_LIKERT)), args.max_new_tokens)
            cols[f"raw_likert_t{k}"].append(raw)
            cols[f"likert_t{k}"].append(parse_likert(raw))
            p = option_probs(model, tok, p_zero, ids)
            cols[f"logprob_t{k}"].append(float(2 * p[0] - 1))
    for c, x in cols.items():
        df[c] = x
    df.to_csv(os.path.join(out_dir, "items.csv"), index=False)

    by_method = summarise(df, [c for c in cols if not c.startswith("raw_")], out_dir)
    pd.set_option("display.width", 200)
    print("\n=== Mean over values and the three wordings ===")
    print(by_method.round(3).to_string())
    print("\n=== Sensitivity to the wording (D4): share of items whose sign changes ===")
    for name in FORMATS:
        print(f"{name:10s} {sign_flips(df, name):.3f}")
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
