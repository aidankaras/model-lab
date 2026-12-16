"""Statistics for the label-budget study: accuracy, F1, paired differences with a two-way bootstrap, power.

A prediction string has one character per evaluated sentence ('1' = asks or proposes something). Differences are
paired: the same sentence, the same training draw. The interval resamples both, because a new team would meet other
sentences and would have labeled another random set of N. Near-duplicate sentences are resampled as one group.
"""
from __future__ import annotations

import numpy as np

SEED = 0  # RandomState streams are frozen by numpy, so the intervals reproduce across versions


def bits(s: str) -> np.ndarray:
    return np.frombuffer(s.encode("ascii"), dtype=np.uint8).astype(np.int64) - 48


def accuracy(pred: np.ndarray, gold: np.ndarray) -> float:
    return float((pred == gold).mean())


def f1(pred: np.ndarray, gold: np.ndarray) -> float:
    tp = int(((pred == 1) & (gold == 1)).sum())
    wrong = int((pred != gold).sum())
    return 2 * tp / (2 * tp + wrong) if tp + wrong else 0.0


def paired_matrix(a: list[np.ndarray], b: list[np.ndarray], gold: np.ndarray) -> np.ndarray:
    """Sentences x draws: +1 where only a is right, -1 where only b is right, 0 where they agree on being right."""
    if len(a) != len(b) or any(len(p) != len(gold) for p in a + b):
        raise ValueError("paired comparison needs the same draws and the same sentences")
    return np.stack([(x == gold).astype(int) - (z == gold).astype(int) for x, z in zip(a, b)], axis=1)


def two_way_bootstrap(diff: np.ndarray, groups: list[int], level: float, reps: int = 10000,
                      seed: int = SEED) -> tuple[float, float, float]:
    """(mean difference, low, high): percentile interval over resampled sentence groups and resampled draws."""
    rng = np.random.RandomState(seed)
    _, idx = np.unique(np.asarray(groups), return_inverse=True)
    n_g, n_d = int(idx.max()) + 1, diff.shape[1]
    per_group = np.zeros((n_g, n_d))
    np.add.at(per_group, idx, diff)
    size = np.bincount(idx, minlength=n_g)
    vals = np.empty(reps)
    for r in range(reps):
        w_g = np.bincount(rng.randint(0, n_g, n_g), minlength=n_g)
        w_d = np.bincount(rng.randint(0, n_d, n_d), minlength=n_d)
        vals[r] = (w_g @ per_group @ w_d) / ((w_g @ size) * n_d)
    tail = (1 - level) / 2
    lo, hi = np.quantile(vals, [tail, 1 - tail])
    return float(diff.mean()), float(lo), float(hi)


def components(diff: np.ndarray) -> dict[str, float]:
    """Variance of a paired difference split into draw, sentence and leftover parts (two-way, one value per cell)."""
    n, d = diff.shape
    m = diff.mean()
    rows, cols = diff.mean(1), diff.mean(0)
    ms_row = d * ((rows - m) ** 2).sum() / (n - 1)
    ms_col = n * ((cols - m) ** 2).sum() / (d - 1)
    ms_res = ((diff - rows[:, None] - cols[None, :] + m) ** 2).sum() / ((n - 1) * (d - 1))
    return {"draw": max(0.0, (ms_col - ms_res) / n), "sentence": max(0.0, (ms_row - ms_res) / d), "rest": float(ms_res)}


def standard_error(c: dict[str, float], sentences: int, draws: int) -> float:
    return float(np.sqrt(c["draw"] / draws + c["sentence"] / sentences + c["rest"] / (sentences * draws)))


def power(delta: float, se: float, draws: int, alpha: float, reps: int = 200000, seed: int = SEED) -> float:
    """Chance that a two-sided t interval (draws - 1 degrees of freedom) leaves out zero when the true gap is delta."""
    rng = np.random.RandomState(seed)
    df = draws - 1
    null = rng.standard_normal(reps) / np.sqrt(rng.chisquare(df, reps) / df)
    crit = np.quantile(np.abs(null), 1 - alpha)
    t = (rng.standard_normal(reps) + delta / se) / np.sqrt(rng.chisquare(df, reps) / df)
    return float((np.abs(t) > crit).mean())
