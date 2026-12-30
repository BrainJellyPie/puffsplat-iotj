"""Wind pose from the gas (Section IV-B and Section S-II)."""
import math

import numpy as np
import torch

from .renderer import observe, render
from .sites import W, largest_reading

HEADINGS = np.arange(-180, 180, 5.0)            # headings of the analyses that use all clear windows
COARSE = np.arange(0, 72, 3)                    # every third of them, i.e., steps of 15 degrees
THRESHOLD = 2.5                                 # of the test for large corrections


def wrap(a):
    return (a + 180) % 360 - 180


def rotation(a):
    a = torch.as_tensor(a, dtype=torch.float32)
    c, s = torch.cos(a), torch.sin(a)
    return torch.stack([torch.stack([c, s]), torch.stack([-s, c])])


def apply_pose(uv, heading=0.0, log_gain=0.0, clock=0.0):
    """Equation (1): rotate the wind by heading (radians), scale it, and read the record clock minutes later."""
    T, w = len(uv), uv
    if torch.is_tensor(clock) or clock != 0:
        x = (torch.arange(T) + clock).clamp(0, T - 1.02)
        i = x.detach().long()
        f = (x - i)[:, None]
        w = uv[i] * (1 - f) + uv[i + 1] * f
    return (w @ rotation(heading)) * torch.exp(torch.as_tensor(log_gain, dtype=torch.float32))


def explained_share(P, wind, windows, iterations=60, sub=1):
    """Equation (5) for the given windows. The rates are found by projected gradient steps between 0 and 6 g/s.
    With sub=1, the plumes are rendered once per minute, at 30 s."""
    minutes = (windows[:, None] * W + torch.arange(W)[None]).reshape(-1)
    n = len(windows)
    with torch.no_grad():
        A = observe(render(P, minutes, wind=wind, sub=sub), P)
        S, K = A.shape[1], A.shape[2]
        Y, w = P["Y"][minutes], P["M"][minutes] / (0.3 + P["Y"][minutes])
        a = (A * w[:, None]).reshape(n, W, S, K).permute(0, 1, 3, 2).reshape(n, -1, S)
        y = (Y * w).reshape(n, -1)
        G = a.transpose(1, 2) @ a
        b = (a * y[..., None]).sum(1)
        step = G.diagonal(dim1=1, dim2=2).sum(1).clamp(min=1e-6)[:, None]
        q = torch.zeros(n, S)
        for _ in range(iterations):
            q = (q + (b - (G @ q[..., None])[..., 0]) / step).clamp(0, 6)
        residual = ((y - (a @ q[..., None])[..., 0]) ** 2).sum(1)
        return (1 - residual / (y ** 2).sum(1).clamp(min=1e-6)).numpy()


def shares_by_heading(P, windows, clock=0.0, headings=HEADINGS, chunk=100):
    """Explained share of each window (columns) for each heading (rows)."""
    parts = torch.as_tensor(windows).split(chunk)
    return np.stack([np.concatenate([explained_share(P, apply_pose(P["UV"], math.radians(h), 0.0, clock), w) for w in parts])
                     for h in headings])


def test_large_correction(E, headings, windows, near=45.0, block=12):
    """Best heading near the recorded one, best heading of all, and the test value v of Section S-II-B (blocks of six hours)."""
    m = E.mean(1)
    headings = wrap(np.asarray(headings))
    close = np.abs(headings) <= near
    i = int(np.where(close)[0][m[close].argmax()])
    j = int(m.argmax())
    d = E[j] - E[i]
    u, k = np.unique(np.asarray(windows) // block, return_inverse=True)
    if len(u) < 3:
        return i, j, 0.0
    total, count = np.bincount(k, d), np.bincount(k)
    v = d.mean() * len(d) / max(np.sqrt(((total - count * d.mean()) ** 2).sum()), 1e-9)
    return i, j, float(v)


def vertex(below, middle, above, step=5.0):
    """Offset of the vertex of the parabola through three values at a distance of step."""
    curvature = below - 2 * middle + above
    return 0.0 if curvature >= 0 else float(np.clip(step * (below - above) / (2 * curvature), -step, step))


def heading_from_shares(E, windows, threshold=THRESHOLD):
    """Heading (degrees) from the shares of HEADINGS: steps of 15 degrees, then steps of 5 degrees and the vertex of a parabola.
    With threshold None, the test for large corrections is omitted."""
    i, j, v = test_large_correction(E[COARSE], HEADINGS[COARSE], windows)
    c = COARSE[j if threshold is None or v > threshold else i]
    m = E.mean(1)
    near = m[[(c + d) % 72 for d in (-2, -1, 0, 1, 2)]]
    b = int(np.clip(near.argmax(), 1, 3))
    return wrap(HEADINGS[c] + 5 * (b - 2) + vertex(*near[b - 1:b + 2]))


def clear_windows(P, limit=1.0, least=12):
    """Windows with a largest reading above 1 ppm, or the 12 windows with the largest readings if there are fewer."""
    peak = largest_reading(P)
    clear = (peak > limit).nonzero()[:, 0]
    return clear if len(clear) >= least else peak.topk(min(least, P["n"])).indices


def search_wind_pose(P, seed=0, threshold=THRESHOLD, version=2):
    """Heading (radians) and clock offset (minutes) that maximize the mean explained share of random clear windows.

    version 1 is the first version of Section S-II-C: at most 100 windows, clock steps of 5 minutes, no second heading search
    and no test for large corrections. threshold None omits the test in version 2.
    """
    headings = np.arange(-180, 180, 15.0)
    clocks = np.arange(-40, 41, 5.0)
    limit = 100 if version == 1 else max(100, 800 // P["Y"].shape[1])
    clear = clear_windows(P)
    chosen = clear[torch.randperm(len(clear), generator=torch.Generator().manual_seed(seed))[:limit]]
    uv = P["UV"]

    def search_heading(clock):
        E = np.stack([explained_share(P, apply_pose(uv, math.radians(a), 0.0, clock), chosen) for a in headings])
        i, j, v = test_large_correction(E, headings, chosen.numpy())
        return headings[j if version == 1 or threshold is None or v > threshold else i]

    def mean_share(heading, clock):
        return torch.from_numpy(explained_share(P, apply_pose(uv, math.radians(heading), 0.0, clock), chosen)).mean().item()

    a = search_heading(0.0)
    clock = clocks[np.argmax([mean_share(a, c) for c in clocks])]
    if version == 2:
        if clock != 0:                                      # a wrong clock also distorts the heading
            a = search_heading(clock)
        fine = clock + np.arange(-2.0, 3.0)
        clock = fine[np.argmax([mean_share(a, c) for c in fine])]
    fine = a + np.array([-10.0, -5.0, 0.0, 5.0, 10.0])
    share = np.array([mean_share(b, clock) for b in fine])
    i = int(np.clip(share.argmax(), 1, 3))
    a = fine[i] + vertex(*share[i - 1:i + 2])
    return dict(heading=math.radians(wrap(a)), clock=float(clock))


def calibrate(P, pose):
    """Calibrated wind of a record."""
    return apply_pose(P["UV"], pose["heading"], 0.0, pose["clock"])
