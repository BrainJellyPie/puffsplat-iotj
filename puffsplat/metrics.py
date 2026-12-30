"""Scores of Section V-D and of Tables S-XVII to S-XIX."""
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def average_precision(Q, p, ok):
    """Average precision over all combinations of window and source. Q is the metered rate, p the detection score."""
    return average_precision_score((Q[ok] > 0).ravel(), p[ok].ravel())


def scores(Q, q, p, ok):
    """Scores of the rates q (kg/h) and detection scores p in the windows ok."""
    Q, q, p = Q[ok], q[ok], p[ok]
    z = (Q > 0).ravel().astype(int)
    s = p.ravel()
    thresholds = np.unique(np.quantile(p, np.linspace(0.02, 0.98, 60)))
    mae = np.abs(q - Q).mean()
    return dict(AP=average_precision_score(z, s), AUROC=roc_auc_score(z, s), F1=max(f1_score(z, s > h) for h in thresholds),
                MAE=mae, rate_error=mae / Q.mean())


def share_right_source(p, j):
    """Mean share of rows in which source j has the largest score. Equal scores count by the inverse of their number."""
    largest = p == p.max(1, keepdims=True)
    return np.mean(largest[np.arange(len(j)), j] / largest.sum(1))


def auroc(s, y):
    """Area under the receiver operating characteristic with mean ranks for equal scores."""
    _, inverse, count = np.unique(s, return_inverse=True, return_counts=True)
    rank = (np.cumsum(count) - (count - 1) / 2)[inverse]
    n = y.sum()
    return (rank[y].sum() - n * (n + 1) / 2) / (n * (~y).sum())


def ordered_pairs(p, active):
    """Pairs of an active and an inactive source of one window in the right order, and number of pairs."""
    d = p[active][:, None] - p[~active][None]
    return (d > 0).sum() + 0.5 * (d == 0).sum(), d.size
