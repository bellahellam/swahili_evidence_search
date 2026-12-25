"""Ranking metrics and paired bootstrap. Scores: higher = more relevant."""
import numpy as np
def order(scores, seed=0):  # random tie-breaking: ties must not follow file order, which may follow the label
    s = np.asarray(scores, float); return np.lexsort((np.random.default_rng(seed).random(len(s)), -s))
def recall_at(y, scores, frac, seed=0):
    y = np.asarray(y); k = int(np.ceil(frac * len(y))); return y[order(scores, seed)][:k].sum() / y.sum()
def wss(y, scores, target=.95, seed=0):
    y = np.asarray(y)[order(scores, seed)]; need = int(np.ceil(target * y.sum()))
    k = np.searchsorted(np.cumsum(y), need) + 1; return (len(y) - k) / len(y) - (1 - target)
def paired_bootstrap(a, b, n=10000, seed=0):
    """Mean difference a-b over reviews with a 95% interval; reviews are the resampling unit."""
    d = np.asarray(a, float) - np.asarray(b, float); r = np.random.default_rng(seed)
    m = d[r.integers(0, len(d), (n, len(d)))].mean(1); return d.mean(), *np.quantile(m, [.025, .975])
