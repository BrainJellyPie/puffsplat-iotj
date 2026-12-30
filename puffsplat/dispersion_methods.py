"""Compared methods that use a dispersion model (Section S-VI-A). Each returns the rate (kg/h) and the detection score."""
import math

import numpy as np
import torch
from scipy.optimize import nnls

from .mdlq import mdlq
from .paths import CACHE
from .renderer import KGH, PPM, SPREAD0, observe, render_record
from .sites import W

METHODS = ["Plume + NNLS", "Puff + NNLS", "Puff + Lasso", "Puff + Kalman", "Back trajectory", "DLQ", "Plume + MCMC", "MDLQ"]


def windows(P, A):
    """For each window: index, responses (minutes and instruments x sources) and readings, valid values only."""
    Y, M = P["Y"].numpy(), P["M"].numpy() > 0
    A = A.numpy() if torch.is_tensor(A) else A
    for i in range(P["n"]):
        s = slice(i * W, (i + 1) * W)
        m = M[s].ravel()
        yield i, A[s].transpose(0, 2, 1).reshape(-1, A.shape[1])[m], Y[s].ravel()[m]


def fill(q, informative):
    """A source that no instrument could see in a window receives its mean over the other windows, as in MDLQ."""
    unseen = informative <= 4
    mean = np.array([q[~unseen[:, j], j].mean() if (~unseen[:, j]).any() else 0.0 for j in range(q.shape[1])])
    return np.where(unseen, mean, q)


def window_by_window(P, A, solver):
    q = np.zeros((P["n"], A.shape[1]))
    informative = q.copy()
    for i, a, y in windows(P, A):
        if len(y):
            q[i] = solver(a, y)
            informative[i] = (a > 0.25).sum(0)
    return fill(q, informative)


def solve_nnls(a, y):
    return nnls(a, y)[0] * KGH


def solve_lasso(a, y, penalty=0.02):
    """Nonnegative Lasso by coordinate descent."""
    x = np.zeros(a.shape[1])
    G, c = a.T @ a / len(y), a.T @ y / len(y)
    for _ in range(100):
        for j in range(len(x)):
            r = c[j] - G[j] @ x + G[j, j] * x[j]
            x[j] = max(r - penalty, 0) / (G[j, j] + 1e-9)
    return x * KGH


def correlation(a, y):
    return np.nan_to_num([np.corrcoef(a[:, j], y)[0, 1] if a[:, j].std() > 1e-3 and y.std() > 1e-6 else 0
                          for j in range(a.shape[1])])


def back_trajectory(P, A):
    q = np.zeros((P["n"], A.shape[1]))
    for i, a, y in windows(P, A):
        w = a > 0.25
        q[i] = (np.log1p(y)[:, None] * w).sum(0) / (w.sum(0) + 5)
    return q


def kalman(P, A, step=0.25, noise=0.3, relative_noise=0.5):
    """Random walk of the rates with a Kalman filter and a backward smoother."""
    n, S = P["n"], A.shape[1]
    m, V = np.zeros((n, S)), np.zeros((n, S, S))
    m_pred, V_pred = m.copy(), V.copy()
    x, C = np.zeros(S), np.eye(S) * 0.25
    for i, a, y in windows(P, A):
        C = C + np.eye(S) * step ** 2
        m_pred[i], V_pred[i] = x, C
        if len(y):
            weight = 1 / (noise ** 2 + (relative_noise * y) ** 2) / 10
            I = np.linalg.inv(C)
            C = np.linalg.inv(I + (a * weight[:, None]).T @ a)
            x = np.clip(C @ (I @ x + (a * weight[:, None]).T @ y), 0, None)
        m[i], V[i] = x, C
    for i in range(n - 2, -1, -1):
        G = V[i] @ np.linalg.inv(V_pred[i + 1])
        m[i] = np.clip(m[i] + G @ (m[i + 1] - m_pred[i + 1]), 0, None)
    return m * KGH


def dlq(P, A, threshold=1.0, samples=200, seed=0):
    """DLQ for fixed intervals: the source with the largest correlation, scaled on the minutes with both signals above 1 ppm."""
    rng = np.random.default_rng(seed)
    q = np.zeros((P["n"], A.shape[1]))
    p = q.copy()
    for i, a, y in windows(P, A):
        if len(y) == 0 or y.max() < 0.1:
            continue
        informative = (a > 0.25).sum(0) > 4
        c = np.where(informative, correlation(a, y), -1.0)
        j = c.argmax()
        if c[j] <= 0:
            continue
        p[i, j] = c[j]
        m = (a[:, j] > threshold) & (y > threshold)
        if m.sum() > 4:
            u, v = a[m, j], y[m]
            s = rng.integers(0, len(u), (samples, max(len(u) // 2, 1)))
            q[i, j] = np.mean((u[s] * v[s]).sum(1) / (u[s] ** 2).sum(1)) * KGH
    return q, p


def plume_responses(P, average=5):
    """Unit responses of a steady Gaussian plume with the mean wind of five minutes."""
    uv = P["UV"].reshape(-1, average, 2).mean(1)
    speed = uv.norm(dim=1).clamp(min=0.3)
    e = uv / uv.norm(dim=1, keepdim=True).clamp(min=1e-6)
    K, points = P["R"].shape[:2]
    R = P["R"].reshape(-1, 3)
    d = R[None, None, :, :2] - P["S"][None, :, None, :2]
    x = (d * e[:, None, None]).sum(-1)
    across2 = (d ** 2).sum(-1) - x ** 2
    cy, cz = (P[c].reshape(-1, average).mean(1)[:, None, None] for c in ("cy", "cz"))
    distance = x.clamp(min=1.0)
    sy, sz = cy * distance + SPREAD0[0], cz * distance + SPREAD0[1]
    h, z = P["S"][:, 2][None, :, None], R[:, 2][None, None]
    C = PPM / (2 * math.pi * speed[:, None, None] * sy * sz) * torch.exp(-0.5 * across2 / sy ** 2)
    C = C * (torch.exp(-0.5 * (z - h) ** 2 / sz ** 2) + torch.exp(-0.5 * (z + h) ** 2 / sz ** 2)) * (x > 0)
    return C.reshape(len(C), len(P["S"]), K, points).mean(-1).repeat_interleave(average, 0)


def linear_responses(P, C, iterations=5):
    """Responses of what the record reports. If only the maximum is reported, each minute is assigned to the instrument
    with the largest rendered value for the current rates."""
    if P["op"] != "max":
        return observe(C, P)
    t = torch.arange(len(C))
    k = C.sum(1).argmax(1)
    for _ in range(iterations):
        q = window_by_window(P, C[t, :, k][..., None], solve_nnls) / KGH
        r = torch.tensor(q, dtype=torch.float32).clamp(min=0.01).repeat_interleave(W, 0)
        k = (C * r[:, :, None]).sum(1).argmax(1)
    return C[t, :, k][..., None]


def readings(P):
    return np.where(P["M"].numpy() > 0, P["Y"].numpy(), np.nan)


def puff_lasso(P, wind):
    return window_by_window(P, linear_responses(P, render_record(P, wind=wind)), solve_lasso)


def run_all(P, key=None, wind=None):
    """All methods. With a key ('24' or '22'), MDLQ receives the readings and responses of the published programs."""
    A = linear_responses(P, render_record(P, wind=wind))
    B = linear_responses(P, plume_responses(P if wind is None else {**P, "UV": wind}))
    R = {"Plume + NNLS": window_by_window(P, B, solve_nnls), "Puff + NNLS": window_by_window(P, A, solve_nnls),
         "Puff + Lasso": window_by_window(P, A, solve_lasso), "Back trajectory": back_trajectory(P, A), "Puff + Kalman": kalman(P, A)}
    R = {m: (q, q) for m, q in R.items()}
    R["DLQ"] = dlq(P, A)
    if key in ("24", "22"):
        z = np.load(CACHE / "mdlq_inputs.npz")
        R["MDLQ"] = mdlq(z["Y" + key][:P["T"]], z["S" + key][:P["T"]])
    else:
        R["MDLQ"] = mdlq(readings(P), A.numpy())
    R["Plume + MCMC"] = mdlq(readings(P), B.numpy())
    return R
