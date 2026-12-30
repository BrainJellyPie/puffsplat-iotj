"""Python port of the sampler of MDLQ (https://github.com/wsdaniels/MDLQ, code/HELPER_MCMC.R).

The original program is distributed under the MIT License, see third_party/MDLQ_LICENSE. Rates have a spike-and-slab prior and
the errors are autoregressive. The truncated normal distribution of the rates is drawn with a Gibbs sweep instead of the R
package TruncatedNormal.
"""
import math

import numba as nb
import numpy as np

from .sites import W


@nb.njit(cache=True)
def _truncated_normal(mu, sd):
    """Normal distribution restricted to nonnegative values."""
    a = -mu / sd
    if a < 4.0:
        while True:
            x = np.random.normal()
            if x >= a:
                return mu + sd * x
            if a > 0.5:
                break
    rate = (a + math.sqrt(a * a + 4)) / 2
    while True:
        x = a + np.random.exponential(1 / rate)
        if np.random.random() <= math.exp(-0.5 * (x - rate) ** 2):
            return mu + sd * x


@nb.njit(cache=True)
def _inverse_correlation(v, r):
    """Inverse correlation matrix of a first-order autoregressive series times the vector v."""
    n = len(v)
    o = np.empty(n)
    c = 1 / (1 - r * r)
    for i in range(n):
        d = 1.0 if (i == 0 or i == n - 1) else 1 + r * r
        s = d * v[i]
        if i > 0:
            s -= r * v[i - 1]
        if i < n - 1:
            s -= r * v[i + 1]
        o[i] = c * s
    return o


@nb.njit(cache=True)
def _log_density(v, s2):
    """Logarithm of the conditional density of the degrees of freedom."""
    return ((v / 2) * math.log(v / 2) - math.lgamma(v / 2) + (-(v / 2) - 1) * math.log(s2) - 2 * math.log(v)
            - (v / 2) / s2 - 1.0 / v)


@nb.njit(cache=True)
def _sampler(y, X, samples, burn_in, seed):
    np.random.seed(seed)
    n, p = X.shape
    XtX = X.T @ X + 1e-9 * np.eye(p)
    m = np.linalg.solve(XtX, X.T @ y)
    s2 = np.var(X @ m - y) + 1e-9
    beta = np.where(m > 0, m, 0.25)
    beta = np.where(beta < 100, beta, 10.0)
    z, r, nu = np.zeros(p), 0.0, 2.0
    B, Z = np.zeros((samples - burn_in, p)), np.zeros((samples - burn_in, p))
    RX = np.empty((n, p))
    for it in range(1, samples):
        theta = np.empty(p)
        for j in range(p):
            theta[j] = np.random.beta(1.0 + z[j], 2.0 - z[j])
        # variance and its degrees of freedom
        error = y - X @ (beta * 1.0)
        s2 = 1.0 / np.random.gamma(n / 2 + nu / 2, 1.0 / ((error @ _inverse_correlation(error, r)) / 2 + nu / 2))
        while True:
            proposal = nu + 10 * np.random.normal()
            if proposal > 0:
                break
        if math.log(np.random.random()) <= _log_density(proposal, s2) - _log_density(nu, s2):
            nu = proposal
        # correlation of neighboring minutes
        while True:
            rn = r + 0.2 * np.random.normal()
            if 0 < rn <= 0.97:
                break
        g1 = -(n - 1) / 2 * math.log(1 - rn * rn) - (error @ _inverse_correlation(error, rn)) / (2 * s2)
        g0 = -(n - 1) / 2 * math.log(1 - r * r) - (error @ _inverse_correlation(error, r)) / (2 * s2)
        if math.log(np.random.random()) <= g1 - g0:
            r = rn
        tau2 = np.empty(p)
        for j in range(p):
            tau2[j] = 1.0 / np.random.gamma(1.0 + z[j], 1.0 / (1.0 + beta[j]))
        for j in range(p):
            RX[:, j] = _inverse_correlation(X[:, j], r)
        # rates, where the slope of the exponential prior enters one coordinate at a time as in the original program
        h = RX.T @ y
        precision = X.T @ RX / s2 + 1e-9 * np.eye(p)
        new = beta.copy()
        for j in range(p):
            b = (h / s2).copy()
            b[j] -= 1.0 / tau2[j]
            x = beta.copy()
            for _ in range(12):
                for k in range(p):
                    v = 1.0 / precision[k, k]
                    x[k] = _truncated_normal(v * (b[k] - precision[k] @ x + precision[k, k] * x[k]), math.sqrt(v))
            new[j] = x[j]
        beta = new
        # indicators of a release
        for j in range(p):
            other = beta * z
            other[j] = 0.0
            w = y - X @ other
            sx, swx = X[:, j] @ RX[:, j], w @ RX[:, j]
            l0 = math.log(max(1 - theta[j], 1e-300))
            l1 = (math.log(max(theta[j], 1e-300) / (2 * tau2[j])) + (2 * swx - 2 * s2 / tau2[j]) ** 2 / (4 * s2 * sx)
                  + 0.5 * math.log(2 * math.pi * s2 / sx))
            z[j] = 1.0 if np.random.random() < 1.0 / (1.0 + math.exp(min(l0 - l1, 700.0))) else 0.0
        if it >= burn_in:
            B[it - burn_in], Z[it - burn_in] = beta * z, z
    return B, Z


def mdlq(Y, A, samples=1750, burn_in=250, seed=0):
    """Rate (kg/h) and probability of a release for each window and source.

    Y: readings above the background, minutes x instruments, NaN if missing. A: responses, minutes x sources x instruments.
    """
    Y, A = np.asarray(Y, np.float64), np.asarray(A, np.float64)
    n, S = len(Y) // W, A.shape[1]
    q = np.zeros((n, S))
    p = q.copy()
    unseen = np.zeros((n, S), bool)
    for i in range(n):
        s = slice(i * W, (i + 1) * W)
        y = Y[s].T.ravel()
        X = A[s].transpose(2, 0, 1).reshape(-1, S)
        m = np.isfinite(y)
        y, X = y[m], X[m]
        informative = (X > 0.25).sum(0) > 4
        unseen[i] = ~informative
        if len(y) == 0:
            unseen[i] = True
            continue
        if (y > 0).sum() < 5 and (y < 1).all() or not informative.any():
            continue
        b, z = _sampler(y, np.ascontiguousarray(X[:, informative]), samples, burn_in, seed * 10007 + i)
        q[i, informative], p[i, informative] = b.mean(0) * 3.6, z.mean(0)
    mean_q = np.array([q[~unseen[:, j], j].mean() for j in range(S)])
    mean_p = np.array([p[~unseen[:, j], j].mean() for j in range(S)])
    return np.where(unseen, mean_q, q), np.where(unseen, mean_p, p)
