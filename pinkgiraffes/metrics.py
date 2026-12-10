"""Period summaries and reproducible resampling tests."""

import numpy as np
import pandas as pd

from .config import N_BOOT, N_PERM, PERIOD_NAMES, SEED

COLS = ["H Fouls", "A Fouls", "H Cards", "A Cards", "Yellow", "Red", "Home win"]
METRICS = [
    "Fouls per match", "Yellows per match", "Reds per match", "Matches with a red (%)",
    "Home cards per foul", "Away cards per foul", "Cards per foul gap (away - home)",
    "Foul gap (away - home, per match)", "Home win (%)",
]
KEY_METRICS = ["Yellows per match", "Cards per foul gap (away - home)", "Home win (%)"]


def to_arrays(df):
    if df.empty:
        raise ValueError("Cannot compute metrics for an empty match group")
    return {col: df[col].to_numpy(float) for col in COLS}


def take(arrays, indices):
    return {col: values[indices] for col, values in arrays.items()}


def metrics(a):
    """Cards per foul is a ratio of totals, not the mean of match ratios."""
    home_fouls, away_fouls = a["H Fouls"].sum(), a["A Fouls"].sum()
    home_cpf = a["H Cards"].sum() / home_fouls if home_fouls else np.nan
    away_cpf = a["A Cards"].sum() / away_fouls if away_fouls else np.nan
    return np.array([
        (a["H Fouls"] + a["A Fouls"]).mean(), a["Yellow"].mean(), a["Red"].mean(),
        (a["Red"] > 0).mean() * 100, home_cpf, away_cpf, away_cpf - home_cpf,
        (a["A Fouls"] - a["H Fouls"]).mean(), a["Home win"].mean() * 100,
    ])


def period_rows(df, period):
    return df[df["Period"].isin(period.split("+"))]


def holm(p):
    """Adjust one family of p-values using Holm's step-down procedure."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    result = np.empty_like(p)
    result[order] = np.minimum(np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]), 1)
    return result


def season_summary(df):
    result = pd.DataFrame({s: metrics(to_arrays(d)) for s, d in df.groupby("Season")}, index=METRICS).T
    result["Card gap (away - home, per match)"] = df.groupby("Season")["Card gap"].mean()
    return result


def bootstrap_periods(df, n_boot=N_BOOT, seed=SEED):
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    rng = np.random.default_rng(seed)
    est, lo, hi = {}, {}, {}
    for period in PERIOD_NAMES:
        arrays = to_arrays(period_rows(df, period))
        n = len(arrays["Red"])
        samples = np.array([metrics(take(arrays, rng.integers(0, n, n))) for _ in range(n_boot)])
        est[period] = metrics(arrays)
        lo[period], hi[period] = np.percentile(samples, [2.5, 97.5], axis=0)
    return tuple(pd.DataFrame(values, index=METRICS) for values in (est, lo, hi))


def permutation_comparisons(df, n_perm=N_PERM, seed=SEED):
    if n_perm < 1:
        raise ValueError("n_perm must be positive")
    # Independent of the bootstrap RNG, so rerunning either step cannot change the other.
    rng = np.random.default_rng(seed)
    key = [METRICS.index(m) for m in KEY_METRICS]
    tests = {}
    comparisons = {"VAR: (B+D) - A": ("A", "B+D"), "Fans: C - (B+D)": ("B+D", "C")}
    for name, (first, second) in comparisons.items():
        a1, a2 = (to_arrays(period_rows(df, p)) for p in (first, second))
        pooled = {c: np.concatenate([a1[c], a2[c]]) for c in COLS}
        n1, n = len(a1["Red"]), len(pooled["Red"])
        observed = metrics(a2) - metrics(a1)
        exceed = np.zeros(len(METRICS))
        for _ in range(n_perm):
            indices = rng.permutation(n)
            difference = metrics(take(pooled, indices[n1:])) - metrics(take(pooled, indices[:n1]))
            exceed += np.abs(difference) >= np.abs(observed)
        p = ((exceed + 1) / (n_perm + 1))[key]
        tests[name] = pd.DataFrame({"Difference": observed[key], "p": p, "p (Holm)": holm(p)}, index=KEY_METRICS)
    return pd.concat(tests, axis=1)
