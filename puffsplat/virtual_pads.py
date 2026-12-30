"""Virtual well pads of Section IV-D: random layouts, measured wind of another season, and transport errors of realistic size."""
import math

import numpy as np
import pandas as pd
import torch
from scipy.signal import lfilter

from .paths import DATA
from .renderer import KGH, render
from .sites import W, dispersion, tensor
from .wind_search import apply_pose

# Standard deviations of the errors (Table S-XI). They were matched to METEC 2022 without its release labels.
ERRORS = dict(slow=0.45, fast=0.45, width=0.30, hour=0.25, gain=0.15, fluctuation=0.60, noise=0.06, heading=6.0)
_wind = None


def wind_bank():
    """METEC wind from January 28 to April 15, 2022, one value per minute, with the local standard hour."""
    global _wind
    if _wind is None:
        d = pd.read_csv(DATA / "FastGaussianPuff/tests/regression/in/wind_median.csv")
        ts = pd.to_datetime(d.timestamp, utc=True)
        m = ts < pd.Timestamp("2022-04-16", tz="UTC")
        angle, speed = np.radians(d.wind_dir.values[m]), d.wind_speed.values[m]
        uv = pd.DataFrame(np.stack([-speed * np.sin(angle), -speed * np.cos(angle)], 1)).interpolate().values
        per_second = 10 ** {"ns": 9, "us": 6, "ms": 3, "s": 0}[ts.dt.unit]
        _wind = uv, ((ts[m].astype("int64") // per_second).values / 3600.0 - 7) % 24
    return _wind


def set_wind_bank(uv, hour):
    """Use another wind record, such as the wind of a test pad (Section S-VII-G)."""
    global _wind
    _wind = uv, hour


def autoregressive(rng, T, tau, d=2):
    """First-order autoregressive series with unit variance and a correlation time of tau minutes."""
    a = math.exp(-1 / tau)
    e = rng.standard_normal((T, d)) * math.sqrt(1 - a * a)
    e[0] = rng.standard_normal(d)
    return lfilter([1.0], [1.0, -a], e, axis=0)


def layout(rng, S, K):
    """Random positions of S sources and K instruments."""
    L = rng.uniform(25, 65)
    ratio = rng.uniform(0.6, 1.6, 1)[0]
    src = np.zeros((S, 3))
    k = 0
    while k < S:
        c = rng.uniform(-0.65, 0.65, 2) * [L, L * ratio]
        if k == 0 or np.min(np.hypot(*(src[:k, :2] - c).T)) > 9:
            src[k, :2] = c
            k += 1
    src[:, 2] = rng.choice([0.3, 1.0, 2.0, 2.0, 4.5], S)
    angle = 2 * np.pi * (np.arange(K) + rng.uniform(-0.35, 0.35, K)) / K + rng.uniform(0, 2 * np.pi)
    radius = rng.uniform(0.85, 1.3, K)
    height = np.full(K, rng.uniform(1.5, 3.0))
    return src, np.stack([radius * L * np.cos(angle), radius * L * ratio * np.sin(angle), height], 1)


def schedule(rng, T, S, p_on=None):
    """Releases with random start, duration and lognormal rate (kg/h)."""
    Q = np.zeros((T, S))
    p = p_on or rng.uniform(0.08, 0.4)
    for j in range(S):
        t = -rng.integers(0, 120)
        while t < T:
            length = int(rng.uniform(20, 300))
            a, b = max(t, 0), min(t + length, T)
            if rng.random() < p and b > a:
                Q[a:b, j] += float(np.clip(rng.lognormal(math.log(1.1) - 0.25, 1.0), 0.03, 9.0))
            t += length
    return Q


def virtual_record(rng, T, src, sen, errors=ERRORS, rotate=True, p_on=None):
    """One virtual record: signals rendered with errors, together with the wind that the wind sensor reports."""
    bank, hours = wind_bank()
    i0 = int(rng.integers(0, len(bank) - T - 1))
    uv, hr = bank[i0:i0 + T].copy(), hours[i0:i0 + T]
    if rotate:
        a = rng.uniform(0, 2 * np.pi)
        c, s = np.cos(a), np.sin(a)
        uv = uv @ np.array([[c, s], [-s, c]])
    b = math.radians(errors.get("heading", 0.0) * rng.standard_normal())
    turn = np.array([[math.cos(b), math.sin(b)], [-math.sin(b), math.cos(b)]])
    S, K = len(src), len(sen)
    true = uv @ turn + errors["slow"] * autoregressive(rng, T, 12.0)
    true = true + errors["fast"] * autoregressive(rng, T, 1.5) * np.minimum(np.hypot(*uv.T) / 2, 1)[:, None]
    cy, cz = dispersion(np.hypot(*uv.T), hr)
    lw = tensor(rng.standard_normal(2) * errors["width"] + errors["hour"] * autoregressive(rng, T, 60.0))
    Q = schedule(rng, T, S, p_on)
    P = dict(T=T, n=T // W, UV=tensor(uv), cy=tensor(cy), cz=tensor(cz), S=tensor(src), R=tensor(sen)[:, None], hr=hr, op="each")
    with torch.no_grad():
        C = render(P, torch.arange(T), ly=lw[:, :1], lz=lw[:, 1:], rate=tensor(Q) / KGH, wind=tensor(true)).numpy()
    factor = np.exp(errors["gain"] * rng.standard_normal(K)[None] + errors["fluctuation"] * autoregressive(rng, T, 2.5, K))
    rise = np.zeros((T, 1))
    if rng.random() < 0.15:                                 # common rise of the background
        t0 = rng.integers(0, T)
        rise[:, 0] = rng.uniform(0.1, 0.8) * np.exp(-0.5 * ((np.arange(T) - t0) / rng.uniform(5, 25)) ** 2)
    y = C * factor + np.abs(errors["noise"] * rng.uniform(0.3, 1.7) * autoregressive(rng, T, 4.0, K))
    y = y + rise * rng.uniform(0.3, 1.0, K)[None]
    P["Y"], P["M"] = tensor(np.clip(y, 0, None)), torch.ones(T, K)
    P["Qm"], P["Qw"] = Q.T, Q[: P["n"] * W].reshape(P["n"], W, S).mean(1)
    return P


def long_records(n, T, first_seed, heading_error=None):
    """Long virtual records for the test of Section S-II-B and the last column of Table S-XXVII."""
    out = []
    for i in range(n):
        rng = np.random.default_rng(first_seed + i)
        S, K = int(rng.integers(4, 7)), int(rng.integers(6, 12))
        src, sen = layout(rng, S, K)
        P = virtual_record(rng, T, src, sen, {**ERRORS, "heading": 0.0}, p_on=0.25)
        a = rng.normal(0, 8) if heading_error is None else heading_error * rng.choice([-1, 1])
        P["UV"], P["heading_error"] = apply_pose(P["UV"], math.radians(a)), a
        out.append(P)
    return out
