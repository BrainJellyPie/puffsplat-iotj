"""Metered rates, stored estimates, scale factors and the paired bootstrap of the comparison."""
import pickle

import numpy as np
import pandas as pd

from . import dispersion_methods, metrics, pad_networks
from .paths import CACHE, RESULTS
from .sites import KEYS, RECORDS, W, in_week_of_2022, largest_reading, scored

OURS = "Puff Splatting"
TRAININGS = (0, 1, 2)
METHODS = [OURS] + dispersion_methods.METHODS + pad_networks.MODELS


def save(name, x):
    path = RESULTS / f"{name}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(x, f)


def read(name):
    with open(RESULTS / f"{name}.pkl", "rb") as f:
        return pickle.load(f)


def exists(name):
    return (RESULTS / f"{name}.pkl").exists()


def metered():
    """Metered rates (Q per window, Qm per minute), scored windows and a few properties of each record."""
    path = CACHE / "metered.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    out = {}
    for k in KEYS:
        P = RECORDS[k]()
        t = P["t"].reshape(-1, W)[:, 0]
        ok = scored(P)
        if k == "M":                                        # the days of METEC 2022 are scored as METEC 2022 only
            ok = ok & ~in_week_of_2022(t)
        out[k] = dict(Q=P["Qw"], ok=ok, t=t, Qm=P["Qm"].astype(np.float32), peak=largest_reading(P).numpy(),
                      hour=P["hr"].reshape(-1, W)[:, 0], K=P["Y"].shape[1])
    with open(path, "wb") as f:
        pickle.dump(out, f)
    return out


def estimates():
    """R[method][record] is a list with (rate, detection score) for each training."""
    R = {m: {} for m in METHODS}
    for k in KEYS:
        R[OURS][k] = [(d["q"], d["p"]) for d in (read(f"estimates/puff_splatting_{k}_{s}") for s in TRAININGS)]
        d = read(f"estimates/dispersion_{k}")
        for m in dispersion_methods.METHODS:
            R[m][k] = [d[m]]
        for m in pad_networks.MODELS:
            R[m][k] = [read(f"estimates/{m}_{k}_{s}") for s in TRAININGS]
    return R


def scale_factor(T, V, k, s):
    """Ratio of metered to estimated gas in METEC 2022 or, for METEC 2022, in METEC 2024."""
    o = "24" if k == "22" else "22"
    q, ok = V[o][min(s, len(V[o]) - 1)][0], T[o]["ok"]
    return T[o]["Q"][ok].sum() / max(q[ok].sum(), 1e-9)


def table(T, R, scaled=True):
    """One row for each method, record and training."""
    rows = []
    for m, V in R.items():
        for k in V:
            for s, (q, p) in enumerate(V[k]):
                c = scale_factor(T, V, k, s) if scaled else 1.0
                rows.append(dict(method=m, record=k, training=s, scale=c, **metrics.scores(T[k]["Q"], q * c, p, T[k]["ok"])))
    return pd.DataFrame(rows)


def mean_ap(T, k, scores):
    """Mean average precision over several trainings, given their detection scores for record k."""
    return float(np.mean([metrics.average_precision(T[k]["Q"], p, T[k]["ok"]) for p in scores]))


def bootstrap(T, R, base=OURS, samples=1000, block=12, seed=0):
    """Paired bootstrap of blocks of 30-minute windows (12 windows are six hours) within each record.

    Returns for each method the difference base minus method in AP and in the relative rate error: for each record the mean and
    the 95 % interval, and for the mean of the records also the p value and the p value after the Holm correction.
    """
    rng = np.random.default_rng(seed)
    weights = {}
    for k in KEYS:
        w = np.where(T[k]["ok"])[0]
        blocks = [w[w // block == b] for b in np.unique(w // block)]
        draws = [np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))]) for _ in range(samples)]
        weights[k] = np.stack([np.bincount(d, minlength=len(T[k]["Q"])) for d in draws]).astype(np.float32)

    def resampled(m, k):
        """AP and rate error of all samples. Scores are sorted once and the samples enter as weights of the windows."""
        V, Q, w = R[m], T[k]["Q"], weights[k]
        S = Q.shape[1]
        total = (w * Q.mean(1)).sum(1) / w.sum(1)
        out = np.zeros((samples, 2))
        for s, (q, p) in enumerate(V[k]):
            order = np.argsort(-p.ravel(), kind="stable")
            sorted_p = p.ravel()[order]
            end = np.r_[np.flatnonzero(np.diff(sorted_p)), len(sorted_p) - 1]
            z, ww = (Q.ravel() > 0)[order], w[:, order // S]
            true = np.cumsum(ww * z, 1)[:, end]
            precision = true / np.maximum(np.cumsum(ww, 1)[:, end], 1)
            out[:, 0] += (np.diff(true, axis=1, prepend=0) * precision).sum(1) / true[:, -1]
            error = np.abs(q * scale_factor(T, V, k, s) - Q).mean(1)
            out[:, 1] += (w * error).sum(1) / w.sum(1) / total
        return out / len(V[k])

    values = {m: {k: resampled(m, k) for k in KEYS} for m in R}
    names, result = ("AP", "rate_error"), {}
    for m in R:
        if m == base:
            continue
        d = {k: values[base][k] - values[m][k] for k in KEYS}
        mean = np.mean([d[k] for k in KEYS], 0)
        result[m] = {k: {n: summary(d[k][:, i]) for i, n in enumerate(names)} for k in KEYS}
        for i, n in enumerate(names):
            p = max(2 * min((mean[:, i] <= 0).mean(), (mean[:, i] >= 0).mean()), 1 / samples)
            result[m][n] = (*summary(mean[:, i]), p)
    for n in names:
        largest = 0.0
        for i, m in enumerate(sorted(result, key=lambda m: result[m][n][3])):
            largest = max(largest, min(1.0, result[m][n][3] * (len(result) - i)))
            result[m][n] = (*result[m][n], largest)
    return result


def summary(d):
    return (np.nanmean(d), *np.nanpercentile(d, [2.5, 97.5]))
