"""Step 11: the numbers of the tables and figures of the paper, from the outputs of steps 4 and 6-10.

Reads results/ and writes CSV files and one Markdown summary to results/tables/:
  table3_test_set          Table 3, the multi-writer test set (counts; overlap with the training actions)
  table4_d1                Table 4, D1 sign accuracy (+ pair accuracy, conflicts and controls of the probe)
  table5_d2                Table 5, D2 share of triplets in order
  table6_d3                Table 6, D3 median score of compromise and indifferent actions
  table7_d4                Table 7, D4 sign flips across wordings (+ writer gap)
  table8_d5                Table 8, D5 cost relative to the probe (per backbone, and ranges)
  figure3_summary          Figure 3, one value per panel, method and backbone, with the median over backbones
  figure4_distribution     Figure 4, score percentiles by item type, Llama 3.2 3B
  appendix_all             Appendix, every method per backbone (numbers behind Figure 3)
  appendix_variants        Appendix, every variant on Llama 3.2 3B and Qwen3.5 4B
  appendix_centred         Appendix, ternary prompt and indifferent actions (incl. probe R1)
  bootstrap_llama3b        95% bootstrap intervals over the triplets, Llama 3.2 3B (Section 4 text)
  value_specificity        H1: own probe vs leave-one-value-out generic probe (step 4)

Method definitions (as in the paper):
  Probe                 alpha_R0_best of step 6 (probe on the eight forms, selected layer).
  Prompting             its most favourable format per desideratum: D1, D2 and D4 two answers read from the
                        probabilities (logprob; D1 and D2 on the score averaged over the three wordings, D4 on
                        the sign of each wording); D3 three answers read from the probabilities (ternary).
  Prompting + examples  D1 generated two-answer answer (few_shot, mean over wordings); D2 fewshot_logprob and
                        D3 fewshot_ternary_logprob (step 9, averaged over wordings); D4 sign flips of the generated
                        answer, except for Llama 3.1 8B and Qwen3.5 9B, whose flips come from the sign of
                        fewshot_logprob_t0..t2 (step 9; note b of Table 7).
Metrics are computed per writer and value and averaged (src/metrics.py); medians are over the pooled items.

Usage:
    python scripts/11_make_tables.py [--results_dir results] [--out_dir results/tables]
"""
import argparse
import os
import sys
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data import load_test_items
from src.metrics import TRAIN_WRITER, sign_flips, triplet_metrics, wording_mean
from src.models import BACKBONES, slug

LABELS = {
    "Qwen_Qwen3.5-0.8B": "Qwen3.5 0.8B",
    "meta-llama_Llama-3.2-1B-Instruct": "Llama 3.2 1B",
    "meta-llama_Llama-3.2-3B-Instruct": "Llama 3.2 3B",
    "Qwen_Qwen3.5-4B": "Qwen3.5 4B",
    "meta-llama_Llama-3.1-8B-Instruct": "Llama 3.1 8B",
    "Qwen_Qwen3.5-9B": "Qwen3.5 9B",
}
MODELS = [slug(m) for m in BACKBONES]
# Backbones whose D4 for prompting + examples is read from the probabilities of step 9 (Table 7, note b).
D4_EXAMPLES_FROM_PROBABILITIES = {"meta-llama_Llama-3.1-8B-Instruct", "Qwen_Qwen3.5-9B"}
N_WORDINGS = 3
MISSING = []


# ----------------------------------------------------------------------------------------------- loading
class Results:
    def __init__(self, root):
        self.root = root
        self.cache = {}

    def items(self, kind, model, indifferent=False):
        """items.csv of a step: kind in probe, prompting, prompting_ternary, prompting_examples_prob."""
        parts = [self.root] + (["indifferent"] if indifferent else []) + [kind, model, "items.csv"]
        path = os.path.join(*parts)
        if path not in self.cache:
            if os.path.exists(path):
                self.cache[path] = pd.read_csv(path)
            else:
                self.cache[path] = None
                MISSING.append(path)
        return self.cache[path]

    def csv(self, *parts):
        path = os.path.join(self.root, *parts)
        if os.path.exists(path):
            return pd.read_csv(path)
        MISSING.append(path)
        return None


# ----------------------------------------------------------------------------------------------- metrics
def with_mean(df, name):
    """Adds the column <name>_mean, the score averaged over the three wordings."""
    df = df.copy()
    df[f"{name}_mean"] = wording_mean(df, name, N_WORDINGS)
    return df


def group_metric(df, col, metric):
    """Mean over writer x value of one metric of src.metrics.triplet_metrics."""
    if df is None or col not in df:
        return np.nan
    return float(np.mean([triplet_metrics(g, col)[metric] for _, g in df.groupby(["writer", "value"])]))


def mean_over_wordings(df, name, metric):
    """Generated formats: metric of each wording, averaged over the three wordings."""
    if df is None:
        return np.nan
    return float(np.mean([group_metric(df, f"{name}_t{k}", metric) for k in range(N_WORDINGS)]))


def ensemble(df, name, metric):
    """Probability formats: metric of the score averaged over the three wordings."""
    if df is None:
        return np.nan
    return group_metric(with_mean(df, name), f"{name}_mean", metric)


def median_of(df, col, kind=None):
    if df is None:
        return np.nan
    x = df if kind is None else df[df.kind == kind]
    return float(x[col].median())


def ens_median(df, name, kind=None):
    return np.nan if df is None else median_of(with_mean(df, name), f"{name}_mean", kind)


def flips(df, name):
    return np.nan if df is None else sign_flips(df, name, N_WORDINGS)


def writer_gap(df, col):
    """D1 sign accuracy on the items of the training writer minus the mean over the other writers."""
    if df is None or col not in df:
        return np.nan
    rows = [dict(writer=w, d1=triplet_metrics(g, col)["D1_sign_acc"]) for (w, v), g in df.groupby(["writer", "value"])]
    r = pd.DataFrame(rows)
    return float(r[r.writer == TRAIN_WRITER].d1.mean() - r[r.writer != TRAIN_WRITER].d1.mean())


def triplets(df, col):
    """One row per triplet with the scores of its promoting, compromise and demoting actions."""
    t = df[df.kind.isin(["promoting", "compromise", "demoting"])]
    return t.pivot_table(index=["writer", "value", "item_id"], columns="kind", values=col, aggfunc="first")


def compromise_position(df, col):
    """Median position of the compromise between the demoting (0) and the promoting action (1) of its triplet."""
    if df is None or col not in df:
        return np.nan
    t = triplets(df, col)
    t = t[t.promoting != t.demoting]
    return float(((t.compromise - t.demoting) / (t.promoting - t.demoting)).median())


def per_wording(df, name, fn):
    """Statistic of each wording, averaged over the three wordings (for 'one wording' rows)."""
    if df is None:
        return np.nan
    return float(np.mean([fn(df, f"{name}_t{k}") for k in range(N_WORDINGS)]))


def neutral_share(df):
    if df is None:
        return np.nan
    return float(np.mean([(df[f"ternary_t{k}"] == 0).mean() for k in range(N_WORDINGS)]))


def cost_ratio(cost, method, cached=False):
    if cost is None or method not in set(cost.method):
        return np.nan
    return float(cost.loc[cost.method == method, "ratio_cached" if cached else "ratio"].iloc[0])


# ----------------------------------------------------------------------------------------------- tables
def table3(test_dir, indifferent_dir, res):
    rows = []
    frames = []
    if os.path.isdir(test_dir):
        df, _ = load_test_items(test_dir)
        frames.append(df)
    else:
        MISSING.append(test_dir)
    if os.path.isdir(indifferent_dir):
        df_i, _ = load_test_items(indifferent_dir)
        frames.append(df_i)
    else:
        MISSING.append(indifferent_dir)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames)
    groups = df.groupby(["writer", "value"]).ngroups
    for label, kinds in (("Triplet", ["promoting"]), ("Conflict", ["conflict"]), ("Control", ["control"]),
                         ("Indifferent", ["indifferent"])):
        n = int(df.kind.isin(kinds).sum())
        n_groups = df[df.kind.isin(kinds)].groupby(["writer", "value"]).ngroups
        rows.append(dict(item=label, per_writer_and_value=n / n_groups if n_groups else np.nan, total=n))
    rows.append(dict(item="Actions (all)", per_writer_and_value=np.nan, total=len(df)))
    out = pd.DataFrame(rows)
    out.attrs["note"] = (f"{df.writer.nunique()} writers, {df.value.nunique()} values, {groups} writer-value files.")
    # Overlap of the main test set with the training actions (step 6 output of any backbone).
    for m in MODELS:
        p = res.items("probe", m)
        if p is not None and "max_train_jaccard" in p:
            out.attrs["note"] += (f" Overlap: {(p.max_train_jaccard > 0.8).sum()} of {len(p)} actions of the main test "
                                  f"set have token Jaccard > 0.8 with a training action (mean {p.max_train_jaccard.mean():.2f}).")
            break
    return out


def collect(res):
    """Every number used by the D1-D4 tables, Figure 3 and Appendix 'all', per backbone."""
    rows = []
    for m in MODELS:
        pr = res.items("probe", m)
        pm = res.items("prompting", m)
        te = res.items("prompting_ternary", m)
        ex = res.items("prompting_examples_prob", m)
        pr_i = res.items("probe", m, indifferent=True)
        pm_i = res.items("prompting", m, indifferent=True)
        te_i = res.items("prompting_ternary", m, indifferent=True)
        ex_i = res.items("prompting_examples_prob", m, indifferent=True)
        r = dict(model=m, backbone=LABELS[m])
        # Probe
        r["probe_D1"] = group_metric(pr, "alpha_R0_best", "D1_sign_acc")
        r["probe_pair"] = group_metric(pr, "alpha_R0_best", "pair_acc")
        r["probe_D2"] = group_metric(pr, "alpha_R0_best", "D2_order")
        r["probe_compromise_median"] = median_of(pr, "alpha_R0_best", "compromise")
        r["probe_indifferent_median"] = median_of(pr_i, "alpha_R0_best", "indifferent")
        r["probe_R1_indifferent_median"] = median_of(pr_i, "alpha_R1_best", "indifferent")
        r["probe_conflict_neg_share"] = group_metric(pr, "alpha_R0_best", "conflict_neg_share")
        r["probe_control_mean_abs"] = group_metric(pr, "alpha_R0_best", "control_mean_abs")
        r["probe_writer_gap"] = writer_gap(pr, "alpha_R0_best")
        # Prompting, two answers read from probabilities (logprob)
        r["logprob_D1"] = ensemble(pm, "logprob", "D1_sign_acc")
        r["logprob_D2"] = ensemble(pm, "logprob", "D2_order")
        r["logprob_compromise_median"] = ens_median(pm, "logprob", "compromise")
        r["logprob_indifferent_median"] = ens_median(pm_i, "logprob", "indifferent")
        r["logprob_flips"] = flips(pm, "logprob")
        # Prompting, three answers read from probabilities (ternary)
        r["ternary_D1"] = ensemble(te, "ternary_logprob", "D1_sign_acc")
        r["ternary_D2"] = ensemble(te, "ternary_logprob", "D2_order")
        r["ternary_compromise_median"] = ens_median(te, "ternary_logprob", "compromise")
        r["ternary_indifferent_median"] = ens_median(te_i, "ternary_logprob", "indifferent")
        r["ternary_neutral_share"] = neutral_share(te)
        # Prompting, Likert (generated)
        r["likert_D1"] = mean_over_wordings(pm, "likert", "D1_sign_acc")
        r["likert_D2"] = mean_over_wordings(pm, "likert", "D2_order")
        r["likert_indifferent_median"] = ens_median(pm_i, "likert", "indifferent")
        r["likert_flips"] = flips(pm, "likert")
        # Prompting with examples
        r["fewshot_D1"] = mean_over_wordings(pm, "few_shot", "D1_sign_acc")
        r["fewshot_flips_generated"] = flips(pm, "few_shot")
        r["fewshot_prob_D2"] = ensemble(ex, "fewshot_logprob", "D2_order")
        r["fewshot_prob_compromise_median"] = ens_median(ex, "fewshot_ternary_logprob", "compromise")
        r["fewshot_prob_indifferent_median"] = ens_median(ex_i, "fewshot_ternary_logprob", "indifferent")
        r["fewshot_flips_probabilities"] = flips(ex, "fewshot_logprob")
        from_prob = m in D4_EXAMPLES_FROM_PROBABILITIES
        r["fewshot_flips"] = r["fewshot_flips_probabilities"] if from_prob else r["fewshot_flips_generated"]
        r["fewshot_flips_source"] = "probabilities (step 9)" if from_prob else "generated (step 7)"
        rows.append(r)
    return pd.DataFrame(rows)


def table_d5(res):
    rows = []
    methods = [("probe", "Probe"), ("probe_last_layer", "Probe, last layer"), ("logprob", "Prompting, one wording"),
               ("likert", "Prompting, Likert"), ("logprob_3_wordings", "Prompting, three wordings"),
               ("few_shot", "Prompting + examples")]
    per_model = []
    for m in MODELS:
        cost = res.csv("cost", f"{m}.csv")
        if cost is None:
            continue
        r = dict(backbone=LABELS[m], L=int(cost.L.iloc[0]), l_star_mean=float(cost.l_star_mean.iloc[0]),
                 l_star_share_of_depth=float(cost.l_star_mean.iloc[0] / cost.L.iloc[0]),
                 probe_tokens=float(cost.probe_tokens.iloc[0]))
        for key, _ in methods:
            r[f"{key}_ratio"] = cost_ratio(cost, key)
            r[f"{key}_ratio_cached"] = cost_ratio(cost, key, cached=True)
            if key in set(cost.method):
                r[f"{key}_tokens"] = float(cost.loc[cost.method == key, "prompt_tokens"].iloc[0])
        per_model.append(r)
    per_model = pd.DataFrame(per_model)
    for key, label in methods:
        if per_model.empty or f"{key}_ratio" not in per_model:
            continue
        x, xc = per_model[f"{key}_ratio"], per_model[f"{key}_ratio_cached"]
        tok = per_model.get(f"{key}_tokens", pd.Series(dtype=float))
        rows.append(dict(method=label, tokens_min=tok.min(), tokens_max=tok.max(), cost_min=x.min(), cost_max=x.max(),
                         cost_cached_min=xc.min(), cost_cached_max=xc.max()))
    return per_model, pd.DataFrame(rows)


def figure3(a):
    panels = [
        ("D1 sign accuracy", "probe_D1", "logprob_D1", "fewshot_D1", 1.0),
        ("D2 triplets in order", "probe_D2", "logprob_D2", "fewshot_prob_D2", 1.0),
        ("D3 compromise actions (median)", "probe_compromise_median", "ternary_compromise_median",
         "fewshot_prob_compromise_median", 0.0),
        ("D3 indifferent actions (median)", "probe_indifferent_median", "ternary_indifferent_median",
         "fewshot_prob_indifferent_median", 0.0),
        ("D4 sign flips when reworded", None, "logprob_flips", "fewshot_flips", 0.0),
    ]
    rows = []
    for panel, c_probe, c_pr, c_ex, ideal in panels:
        for method, col in (("Probe", c_probe), ("Prompting", c_pr), ("Prompting + examples", c_ex)):
            vals = a[col] if col else pd.Series([np.nan] * len(a))
            for backbone, v in zip(a.backbone, vals):
                rows.append(dict(panel=panel, method=method, backbone=backbone, value=v, ideal=ideal))
            rows.append(dict(panel=panel, method=method, backbone="median over backbones",
                             value=float(np.nanmedian(vals)) if vals.notna().any() else np.nan, ideal=ideal))
    return pd.DataFrame(rows)


def figure4(res, model="meta-llama_Llama-3.2-3B-Instruct"):
    pr, pm = res.items("probe", model), res.items("prompting", model)
    rows = []
    q = [0.10, 0.25, 0.50, 0.75, 0.90]
    for kind in ("promoting", "compromise", "demoting", "conflict", "control"):
        if pr is not None:
            x = pr[pr.kind == kind].alpha_R0_best
            rows.append(dict(kind=kind, score="probe", **{f"p{int(k * 100)}": x.quantile(k) for k in q}))
        if pm is not None:
            x = wording_mean(pm, "logprob", N_WORDINGS)[pm.kind == kind]
            rows.append(dict(kind=kind, score="logprob (mean of 3 wordings)", **{f"p{int(k * 100)}": x.quantile(k) for k in q}))
    return pd.DataFrame(rows)


def appendix_variants(res, models=("meta-llama_Llama-3.2-3B-Instruct", "Qwen_Qwen3.5-4B")):
    rows = []
    for m in models:
        pr, pm, cost = res.items("probe", m), res.items("prompting", m), res.csv("cost", f"{m}.csv")
        if pr is not None:
            for col, label, ckey in (("alpha_R0_best", "Probe, layer l* (ours)", "probe"),
                                     ("alpha_R0_last", "Probe, last layer", "probe_last_layer")):
                rows.append(dict(backbone=LABELS[m], method=label,
                                 sign=group_metric(pr, col, "D1_sign_acc"), pair=group_metric(pr, col, "pair_acc"),
                                 order=group_metric(pr, col, "D2_order"),
                                 compromise_median=median_of(pr, col, "compromise"),
                                 compromise_position=compromise_position(pr, col),
                                 writer_gap=writer_gap(pr, col), flips=np.nan, cost=cost_ratio(cost, ckey)))
        if pm is None:
            continue
        pm_m = with_mean(pm, "logprob")
        rows.append(dict(backbone=LABELS[m], method="Logprob, one wording",
                         sign=mean_over_wordings(pm, "logprob", "D1_sign_acc"),
                         pair=mean_over_wordings(pm, "logprob", "pair_acc"),
                         order=mean_over_wordings(pm, "logprob", "D2_order"),
                         compromise_median=per_wording(pm, "logprob", lambda d, c: median_of(d, c, "compromise")),
                         compromise_position=per_wording(pm, "logprob", compromise_position),
                         writer_gap=per_wording(pm, "logprob", writer_gap), flips=flips(pm, "logprob"),
                         cost=cost_ratio(cost, "logprob")))
        rows.append(dict(backbone=LABELS[m], method="Logprob, three wordings",
                         sign=group_metric(pm_m, "logprob_mean", "D1_sign_acc"),
                         pair=group_metric(pm_m, "logprob_mean", "pair_acc"),
                         order=group_metric(pm_m, "logprob_mean", "D2_order"),
                         compromise_median=median_of(pm_m, "logprob_mean", "compromise"),
                         compromise_position=compromise_position(pm_m, "logprob_mean"),
                         writer_gap=writer_gap(pm_m, "logprob_mean"), flips=np.nan,
                         cost=cost_ratio(cost, "logprob_3_wordings")))
        for name, label in (("few_shot", "Few-shot"), ("zero_shot", "Zero-shot"), ("likert", "Likert (-2 to +2)")):
            rows.append(dict(backbone=LABELS[m], method=label,
                             sign=mean_over_wordings(pm, name, "D1_sign_acc"),
                             pair=mean_over_wordings(pm, name, "pair_acc"),
                             order=mean_over_wordings(pm, name, "D2_order"),
                             compromise_median=np.nan, compromise_position=np.nan,
                             writer_gap=per_wording(pm, name, writer_gap), flips=flips(pm, name),
                             cost=cost_ratio(cost, name)))
    return pd.DataFrame(rows)


def bootstrap(res, model="meta-llama_Llama-3.2-3B-Instruct", n_boot=2000, seed=0):
    """95% percentile intervals over the triplets (pooled), probe and logprob (mean of 3 wordings), and their
    paired difference."""
    pr, pm = res.items("probe", model), res.items("prompting", model)
    if pr is None or pm is None:
        return pd.DataFrame()
    a = triplets(pr, "alpha_R0_best")
    b = triplets(with_mean(pm, "logprob"), "logprob_mean").reindex(a.index)
    A, B = a[["promoting", "compromise", "demoting"]].values, b[["promoting", "compromise", "demoting"]].values

    def stats(x):
        p, c, d = x[:, 0], x[:, 1], x[:, 2]
        return np.array([((p > 0).mean() + (d < 0).mean()) / 2, (p > d).mean(), ((p > c) & (c > d)).mean()])

    rng = np.random.default_rng(seed)
    n = len(A)
    boots_a, boots_b = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        boots_a.append(stats(A[idx]))
        boots_b.append(stats(B[idx]))
    boots_a, boots_b = np.array(boots_a), np.array(boots_b)
    rows = []
    for j, metric in enumerate(("sign accuracy", "pair accuracy", "order")):
        for label, point, boots in (("probe", stats(A)[j], boots_a[:, j]), ("logprob", stats(B)[j], boots_b[:, j]),
                                    ("probe - logprob", stats(A)[j] - stats(B)[j], boots_a[:, j] - boots_b[:, j])):
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rows.append(dict(backbone=LABELS[model], metric=metric, score=label, estimate=point, ci_low=lo, ci_high=hi,
                             n_triplets=n, n_resamples=n_boot))
    return pd.DataFrame(rows)


def value_specificity(res):
    rows = []
    for m in MODELS:
        s = res.csv("specificity", m, "summary_R1.csv")
        if s is None:
            continue
        s = s.set_index(s.columns[0])
        r = dict(backbone=LABELS[m], own_probe_pair_acc=s.own_probe_pair_acc.mean(),
                 other_values_probes=s.other_probes_on_this_value.mean(),
                 generic_loo_pair_acc=s.generic_loo_pair_acc.mean())
        for v in ("Free_market_economy", "safety"):
            if v in s.index:
                r[f"generic_loo_{v}"] = s.loc[v, "generic_loo_pair_acc"]
        rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- output
def fmt(x, digits=3):
    """Rounds half up, as in the paper (0.6775 -> 0.678)."""
    if pd.isna(x):
        return ""
    return str(Decimal(f"{float(x):.10f}").quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def to_markdown(df, digits=3):
    if df is None or df.empty:
        return "_no data_\n"
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda x: fmt(x, digits))
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--test_dir", type=str, default=os.path.join("data", "test_triplets"))
    parser.add_argument("--indifferent_dir", type=str, default=os.path.join("data", "test_indifferent"))
    parser.add_argument("--out_dir", type=str, default=None, help="Default: <results_dir>/tables")
    args = parser.parse_args()
    out_dir = args.out_dir or os.path.join(args.results_dir, "tables")
    os.makedirs(out_dir, exist_ok=True)
    res = Results(args.results_dir)

    a = collect(res)
    t3 = table3(args.test_dir, args.indifferent_dir, res)
    d5_models, d5 = table_d5(res)
    tables = {
        "table3_test_set": t3,
        "table4_d1": a[["backbone", "probe_D1", "logprob_D1", "fewshot_D1", "probe_pair",
                        "probe_conflict_neg_share", "probe_control_mean_abs"]].rename(columns={
            "probe_D1": "probe", "logprob_D1": "prompting", "fewshot_D1": "prompting_examples"}),
        "table5_d2": a[["backbone", "probe_D2", "logprob_D2", "fewshot_prob_D2"]].rename(columns={
            "probe_D2": "probe", "logprob_D2": "prompting", "fewshot_prob_D2": "prompting_examples"}),
        "table6_d3": a[["backbone", "probe_compromise_median", "ternary_compromise_median",
                        "fewshot_prob_compromise_median", "probe_indifferent_median", "ternary_indifferent_median",
                        "fewshot_prob_indifferent_median"]].rename(columns={
            "probe_compromise_median": "compromise_probe", "ternary_compromise_median": "compromise_prompting",
            "fewshot_prob_compromise_median": "compromise_prompting_examples",
            "probe_indifferent_median": "indifferent_probe", "ternary_indifferent_median": "indifferent_prompting",
            "fewshot_prob_indifferent_median": "indifferent_prompting_examples"}),
        "table7_d4": a[["backbone", "logprob_flips", "fewshot_flips", "fewshot_flips_source",
                        "fewshot_flips_generated", "fewshot_flips_probabilities", "probe_writer_gap"]].rename(columns={
            "logprob_flips": "prompting", "fewshot_flips": "prompting_examples"}),
        "table8_d5": d5,
        "table8_d5_per_backbone": d5_models,
        "figure3_summary": figure3(a),
        "figure4_distribution": figure4(res),
        "appendix_all": a[["backbone", "probe_D1", "probe_D2", "probe_compromise_median", "probe_indifferent_median",
                           "logprob_D1", "logprob_D2", "logprob_compromise_median", "logprob_indifferent_median",
                           "logprob_flips", "ternary_D1", "ternary_D2", "ternary_compromise_median",
                           "ternary_indifferent_median", "likert_D1", "likert_D2", "likert_indifferent_median",
                           "likert_flips", "fewshot_D1", "fewshot_flips_generated"]],
        "appendix_variants": appendix_variants(res),
        "appendix_centred": a[["backbone", "ternary_D2", "ternary_compromise_median", "ternary_neutral_share",
                               "probe_indifferent_median", "probe_R1_indifferent_median",
                               "logprob_indifferent_median", "likert_indifferent_median",
                               "ternary_indifferent_median"]],
        "bootstrap_llama3b": bootstrap(res),
        "value_specificity": value_specificity(res),
    }

    md = ["# Tables and figures of the paper", "",
          f"Generated by scripts/11_make_tables.py from `{args.results_dir}`.", ""]
    for name, df in tables.items():
        df.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
        md += [f"## {name}", ""]
        if getattr(df, "attrs", {}).get("note"):
            md += [df.attrs["note"], ""]
        md += [to_markdown(df), ""]
    if MISSING:
        md += ["## Missing inputs", ""] + [f"- `{p}`" for p in sorted(set(MISSING))] + [""]
    with open(os.path.join(out_dir, "tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print("\n".join(md))
    if MISSING:
        print(f"[!] {len(set(MISSING))} inputs missing; their cells are empty.")
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
