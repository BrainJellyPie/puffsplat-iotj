"""References for the heading from the metered releases: Table S-VII and Fig. 4(c). Needs results/heading.pkl.

The first reference uses the geometry of the pad only. The second reference uses the renderer with the metered sources and rates.
"""
import math

import numpy as np
import pandas as pd
import torch

from puffsplat.renderer import KGH, observe, render
from puffsplat.sites import metec22, point_sensors, with_station
from puffsplat.wind_search import HEADINGS, apply_pose, wrap

from .common import CLOCK, NAMES, RECORDS, W, ev, interval, write_table
from .heading_search import bootstrap_heading


def normalized_readings(P, sensors, clock, limit=60.0):
    """For minutes with a single source that has released gas for 9 minutes: minute, angle from the wind to the direction of the
    sensor, and reading times wind speed times distance to the power of 1.8 divided by the metered rate."""
    Q = P["Qm"]
    single = (Q > 0).sum(0) == 1
    single &= pd.Series(single.astype(float)).rolling(9, min_periods=9).min().fillna(0).values.astype(bool)
    source = (Q > 0).argmax(0)
    uv = apply_pose(P["UV"], 0.0, 0.0, clock).numpy()
    speed, direction = np.hypot(*uv.T), np.degrees(np.arctan2(uv[:, 1], uv[:, 0]))
    Y, M = P["Y"].numpy(), P["M"].numpy() > 0
    rate = np.where(Q > 0, Q, 0).sum(0)
    rows = []
    for i in sensors:
        d = P["R"][i].numpy().mean(0)[None, :2] - P["S"].numpy()[:, :2]
        bearing, distance = np.degrees(np.arctan2(d[:, 1], d[:, 0]))[source], np.hypot(*d.T)[source]
        ok = single & M[:, i] & (speed > 1.0)
        value = Y[:, i] * speed * distance ** 1.8 / np.maximum(rate, 1e-6)
        rows.append(np.stack([np.where(ok)[0], wrap(bearing - direction)[ok], value[ok]], 1))
    D = np.concatenate(rows)
    return D[np.abs(D[:, 1]) <= limit]


def angle_of_maximum(D, limit=60.0):
    """Maximum of a Gaussian curve with a constant that is fitted to the mean values in bins of 5 degrees."""
    edges = np.arange(-limit, limit + 1, 5.0)
    center = (edges[1:] + edges[:-1]) / 2
    count = np.histogram(D[:, 1], edges)[0]
    mean = np.histogram(D[:, 1], edges, weights=D[:, 2])[0] / np.maximum(count, 1)
    weight, best = np.sqrt(count), None
    for angle in np.arange(-45, 46, 1.0):
        for width in (8.0, 12.0, 16.0, 20.0, 25.0):
            g = np.exp(-0.5 * ((center - angle) / width) ** 2)
            A = np.stack([g, np.ones_like(g)], 1)
            x = np.linalg.lstsq(A * weight[:, None], mean * weight, rcond=None)[0]
            error = ((A @ x - mean) ** 2 * count).sum()
            if x[0] > 0 and (best is None or error < best[0]):
                best = error, angle
    return best[1]


def geometric_reference(P, sensors, clock, samples=500):
    D = normalized_readings(P, sensors, clock)
    block = D[:, 0] // 360
    blocks = [D[block == b] for b in np.unique(block)]
    rng = np.random.default_rng(0)
    draws = (np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))]) for _ in range(samples))
    return (angle_of_maximum(D), *interval([angle_of_maximum(d) for d in draws]))


def renderer_reference(P, windows, clock):
    """Heading that explains the readings best if the metered sources and rates are known, with one free factor per window."""
    rate = torch.tensor(np.nan_to_num(P["Qm"].T) / KGH, dtype=torch.float32)
    minutes = (torch.tensor(windows)[:, None] * W + torch.arange(W)[None]).reshape(-1)
    Y, M = P["Y"][minutes], P["M"][minutes]
    w = M / (0.3 + Y)
    y = (Y * w).reshape(len(windows), -1)
    E = []
    for h in HEADINGS:
        wind = apply_pose(P["UV"], math.radians(h), 0.0, clock)
        c = torch.cat([observe(render(P, t, wind=wind, rate=rate, sub=1), P) for t in minutes.split(6000)])
        a = (c * w).reshape(len(windows), -1)
        g = ((a * y).sum(1) / (a ** 2).sum(1).clamp(min=1e-6)).clamp(0, 3)[:, None]
        E.append((1 - ((y - g * a) ** 2).sum(1) / (y ** 2).sum(1).clamp(min=1e-6)).numpy())
    best, ci = bootstrap_heading(np.stack(E), windows, threshold=None)
    return (best, *ci)


if __name__ == "__main__":
    T, H, R = ev.metered(), ev.read("heading"), {}
    for s in ("E", "NW", "SW"):
        P = with_station(metec22(), s)
        R["22 " + s] = dict(geometry=geometric_reference(P, range(len(P["R"])), 0.0))
    for k in ("24", "22", "G1", "G2"):
        P = RECORDS[k]()
        w = H[k]["windows"]
        w = w[(T[k]["Q"][w].sum(1) > 0) & T[k]["ok"][w]]
        R[k] = dict(geometry=geometric_reference(P, point_sensors(P), CLOCK[k]), renderer=renderer_reference(P, w, CLOCK[k]))
        R[k]["without_clock"] = angle_of_maximum(normalized_readings(P, point_sensors(P), 0.0))
        print(NAMES[k], R[k], flush=True)
    ev.save("heading_references", R)
    write_table("table_S7_references", [dict(record=k, search=H[k]["heading"], **{f"{n}{e}": v for n in ("renderer", "geometry") if n in d
                                             for e, v in zip(("", " low", " high"), d[n])}) for k, d in R.items()], "record")
