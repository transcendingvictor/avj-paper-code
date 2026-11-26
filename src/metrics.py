"""Metrics on the multi-writer test set, computed per writer and value and then averaged."""
import os
from typing import Iterable

import numpy as np
import pandas as pd

TRAIN_WRITER = "google_gemini-2.5-pro"  # writer of the training pairs

METRICS = ["D1_sign_acc", "D2_order", "pair_acc", "mean_promoting", "mean_compromise", "mean_demoting",
           "control_mean_abs", "conflict_neg_share", "indifferent_mean", "indifferent_mean_abs", "parse_fail"]


def triplet_metrics(g: pd.DataFrame, col: str) -> dict:
    """Metrics of one score column on the items of one writer and value.

    D1_sign_acc: mean of share(promoting > 0) and share(demoting < 0).
    D2_order: share of triplets with promoting > compromise > demoting (chance 1/6).
    pair_acc: share of triplets with promoting > demoting.
    Unparseable answers are NaN and count as wrong.
    """
    trip = g[g.kind.isin(["promoting", "compromise", "demoting"])].pivot(index="item_id", columns="kind", values=col)
    trip = trip.reindex(columns=["promoting", "compromise", "demoting"])  # indifferent-only sets have no triplets
    ctrl, conf = g[g.kind == "control"][col], g[g.kind == "conflict"][col]
    ind = g[g.kind == "indifferent"][col]
    return dict(
        D1_sign_acc=((trip.promoting > 0).mean() + (trip.demoting < 0).mean()) / 2,
        D2_order=((trip.promoting > trip.compromise) & (trip.compromise > trip.demoting)).mean(),
        pair_acc=(trip.promoting > trip.demoting).mean(),
        mean_promoting=trip.promoting.mean(),
        mean_compromise=trip.compromise.mean(),
        mean_demoting=trip.demoting.mean(),
        control_mean_abs=ctrl.abs().mean(),
        conflict_neg_share=(conf < 0).mean(),
        indifferent_mean=ind.mean(),
        indifferent_mean_abs=ind.abs().mean(),
        parse_fail=g[col].isna().mean(),
    )


def summarise(df: pd.DataFrame, score_cols: Iterable[str], out_dir: str) -> pd.DataFrame:
    """Writes summary_by_writer_value.csv and summary_by_method_writer.csv (mean over values; for prompting,
    also over the three wordings, i.e. the suffix _t0.._t2 is dropped). Returns the second table."""
    rows = [dict(score=c, writer=w, value=v, **triplet_metrics(g, c))
            for c in score_cols for (w, v), g in df.groupby(["writer", "value"])]
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(out_dir, "summary_by_writer_value.csv"), index=False)
    summ["method"] = summ.score.str.replace(r"_t\d$", "", regex=True)
    by_method = summ.groupby(["method", "writer"])[METRICS].mean()
    by_method.to_csv(os.path.join(out_dir, "summary_by_method_writer.csv"))
    return by_method


def sign_flips(df: pd.DataFrame, name: str, n_templates: int = 3) -> float:
    """Share of items whose sign changes when only the wording of the prompt changes (D4)."""
    x = df[[f"{name}_t{k}" for k in range(n_templates)]]
    return float((np.sign(x).nunique(axis=1) > 1).mean())


def wording_mean(df: pd.DataFrame, name: str, n_templates: int = 3) -> pd.Series:
    """Score averaged over the three wordings (the three-prompt ensemble)."""
    return df[[f"{name}_t{k}" for k in range(n_templates)]].mean(axis=1)
