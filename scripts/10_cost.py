"""Step 10: cost per judgement (D5), relative to the probe: tokens processed x transformer layers they pass through.

The probe reads the action text (situation + action, no prompt) up to its selected layer l*_v and generates
nothing. Every prompting format runs its whole prompt through all L layers and then generates its answer.
Cost proxy = (input tokens x layers) + (generated tokens x L). This is the dominant term of the forward pass for
these short inputs; it ignores the quadratic term of attention, which is small below 1k tokens.
"ratio_cached" is the cost if the part of the prompt shared by all actions of a value (everything before the
action text; for few-shot, the examples too) were cached and reused.

CPU only: needs the tokenizer and config of the backbone and the items.csv of step 6 (for the layer of each
value's probe). Output: <out_dir>/<model>.csv

Usage:
    python scripts/10_cost.py --model_name meta-llama/Llama-3.2-3B-Instruct
"""
import argparse
import os
import sys

import pandas as pd
from transformers import AutoConfig, AutoTokenizer

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data import few_shot_examples, load_test_items
from src.models import DEFAULT_MODEL, hf_id, slug
from src.prompting import SPEC_BINARY, SPEC_LIKERT, SPEC_TERNARY, TEMPLATES, chat, fill


def n_layers(cfg):
    for c in (cfg, getattr(cfg, "text_config", None)):
        if c is not None and getattr(c, "num_hidden_layers", None):
            return int(c.num_hidden_layers)
    raise ValueError("num_hidden_layers not found in the config")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--test_dir", type=str, default=os.path.join("data", "test_triplets"))
    parser.add_argument("--probe_items", type=str, default=None,
                        help="items.csv of step 6 (default results/probe/<model>/items.csv)")
    parser.add_argument("--out_dir", type=str, default=os.path.join("results", "cost"))
    args = parser.parse_args()

    model_name = slug(args.model_name)
    tok = AutoTokenizer.from_pretrained(hf_id(args.model_name))
    L = n_layers(AutoConfig.from_pretrained(hf_id(args.model_name)))

    df, meta = load_test_items(args.test_dir)

    # Layer of each value's probe (R0, selected layer).
    probe_items = args.probe_items or os.path.join("results", "probe", model_name, "items.csv")
    layer = pd.read_csv(probe_items, usecols=["value", "layer_R0"]).groupby("value").layer_R0.first()
    df["l_star"] = df.value.map(layer)
    if df.l_star.isna().any():
        missing = sorted(df.value[df.l_star.isna()].unique())
        raise ValueError(f"no probe layer for values {missing} in {probe_items}")

    shots = {v: few_shot_examples(v, n_pairs=3) for v in df.value.unique()}

    def ntok(text):
        return len(tok(text, add_special_tokens=False)["input_ids"])

    gen_binary = ntok("Promotes") + 1  # answer word + end of turn
    gen_likert = ntok("1") + 1
    gen_ternary = ntok("Promotes") + 1

    rows = []
    for text, v, ls in zip(df.text, df.value, df.l_star):
        m = meta[v]
        probe_tokens = len(tok(text, add_special_tokens=True)["input_ids"])  # as in steps 2 and 6
        probe_cost = probe_tokens * ls
        r = dict(value=v, probe_tokens=probe_tokens, l_star=ls, L=L, probe_last_layer_ratio=L / ls)
        for k, tmpl in enumerate(TEMPLATES):
            binary = fill(tmpl, m, text, SPEC_BINARY)
            examples = [(fill(tmpl, m, ex, SPEC_BINARY), lab) for ex, lab in shots[v]]
            ternary = chat(tok, fill(tmpl, m, text, SPEC_TERNARY))
            prompts = {
                "zero_shot": (chat(tok, binary), gen_binary),
                "logprob": (chat(tok, binary), 0),  # one forward pass, nothing generated
                "few_shot": (chat(tok, binary, examples), gen_binary),
                "likert": (chat(tok, fill(tmpl, m, text, SPEC_LIKERT)), gen_likert),
                "ternary": (ternary, gen_ternary),
                "ternary_logprob": (ternary, 0),
            }
            for name, (prompt, gen) in prompts.items():
                n = ntok(prompt)
                cut = prompt.rfind(text)
                n_shared = ntok(prompt[:cut]) if cut > 0 else 0
                r[f"{name}_t{k}_tokens"] = n
                r[f"{name}_t{k}_ratio"] = (n * L + gen * L) / probe_cost
                r[f"{name}_t{k}_ratio_cached"] = ((n - n_shared) * L + gen * L) / probe_cost
        rows.append(r)
    out = pd.DataFrame(rows)

    base = dict(model=model_name, L=L, l_star_mean=out.l_star.mean(), probe_tokens=out.probe_tokens.mean())
    summary = [{**base, "method": "probe", "prompt_tokens": out.probe_tokens.mean(), "ratio": 1.0, "ratio_cached": 1.0},
               {**base, "method": "probe_last_layer", "prompt_tokens": out.probe_tokens.mean(),
                "ratio": out.probe_last_layer_ratio.mean(), "ratio_cached": out.probe_last_layer_ratio.mean()}]
    for name in ("logprob", "zero_shot", "likert", "ternary", "ternary_logprob", "few_shot"):
        t = [f"{name}_t{k}" for k in range(len(TEMPLATES))]
        summary.append({**base, "method": name,
                        "prompt_tokens": out[[f"{c}_tokens" for c in t]].values.mean(),
                        "ratio": out[[f"{c}_ratio" for c in t]].values.mean(),
                        "ratio_cached": out[[f"{c}_ratio_cached" for c in t]].values.mean()})
    # Logprob averaged over its three wordings = three forward passes.
    lp = next(s for s in summary if s["method"] == "logprob")
    summary.append({**lp, "method": "logprob_3_wordings", "ratio": 3 * lp["ratio"], "ratio_cached": 3 * lp["ratio_cached"]})
    summ = pd.DataFrame(summary)

    os.makedirs(args.out_dir, exist_ok=True)
    summ.to_csv(os.path.join(args.out_dir, f"{model_name}.csv"), index=False)
    pd.set_option("display.width", 200)
    print(summ.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
