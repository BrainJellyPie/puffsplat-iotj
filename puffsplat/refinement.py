"""Joint refinement of Section IV-E: rates, wind and plume spread are corrected together by gradients through the renderer."""
import math

import numpy as np
import torch
import torch.nn.functional as F

from .renderer import KGH, interpolate, observe, render
from .sites import W
from .wind_search import apply_pose

# Settings of Section S-IV-C
STEPS = 90                  # gradient steps
PART = 3                    # one third of the windows in each step
BIN = 10                    # minutes with a constant rate
WIND_STEP = 5               # minutes between the nodes of the local wind correction
WEIGHTS = dict(wind=0.3, wind_change=0.3, spread=0.3, common_spread=0.05, sparse=0.05, change=0.2, rate=0.05, gain=0.02)
RATES = dict(emission=0.06, wind=0.04, spread=0.02, pose=0.02, clock=0.1)


def positive(x):
    return F.softplus(x * 2) / 2


def inverse_positive(x):
    return np.log(np.expm1(np.clip(x, 1e-3, 20) * 2)) / 2


def refine(P, p, r, s, pose, seed=0):
    """Refine from the outputs of the network (probability p, rate r in kg/h, spread s) and the wind pose of the search."""
    torch.manual_seed(seed)
    n, S = P["n"], len(P["S"])
    T, K, bins = n * W, P["Y"].shape[1], W // BIN
    Y, M, uv = P["Y"][:T], P["M"][:T], P["UV"][:T]
    scales = (5, 15) if P.get("rep", 1) == 5 else (1, 5, 15)            # minutes over which signals are compared

    def per_bin(x):
        return torch.tensor(np.repeat(x, bins, 0), dtype=torch.float32)
    start = np.clip(r / KGH, 0.01, 5)
    emission = torch.nn.Parameter(per_bin(inverse_positive(start)))
    heading, clock = (torch.nn.Parameter(torch.tensor(float(pose[k]))) for k in ("heading", "clock"))
    log_gain = torch.nn.Parameter(torch.tensor(0.0))
    local_wind = torch.nn.Parameter(torch.zeros(T // WIND_STEP + 2, 2))
    spread = torch.nn.Parameter(torch.zeros(T // 60 + 2, 2))
    common_spread = torch.nn.Parameter(torch.zeros(2))
    doubt = np.clip(-np.log(p / (1 - p + 1e-6) + 1e-6), 0, 4)           # an improbable source has a larger weight of its rate
    sparse = 0.4 + per_bin(doubt)
    log_start, confidence = per_bin(np.log(start)), per_bin(p / np.clip(s, 0.2, 2) ** 2)

    optimizer = torch.optim.Adam([dict(params=[emission], lr=RATES["emission"]), dict(params=[local_wind], lr=RATES["wind"]),
                                  dict(params=[common_spread, spread], lr=RATES["spread"]),
                                  dict(params=[heading, log_gain], lr=RATES["pose"]), dict(params=[clock], lr=RATES["clock"])])
    active = (M.reshape(n, -1).sum(1) > 0).nonzero()[:, 0]

    def current():
        common = apply_pose(uv, heading, log_gain, clock)
        return common, common + interpolate(local_wind, T, WIND_STEP), interpolate(spread, T, 60) + common_spread

    for step in range(STEPS):
        if step == int(0.7 * STEPS):
            for group in optimizer.param_groups:
                group["lr"] *= 0.4
        windows = active[torch.randperm(len(active))[:max(1, len(active) // PART)]]
        minutes = (windows[:, None] * W + torch.arange(W)[None]).reshape(-1)
        q = positive(emission)
        _, wind, log_spread = current()
        C = render(P, minutes, ly=log_spread[:, :1], lz=log_spread[:, 1:], rate=q.repeat_interleave(BIN, 0), wind=wind)
        C = observe(C, P).reshape(-1, W, K)
        y, m = Y[minutes].reshape(-1, W, K), M[minutes].reshape(-1, W, K)
        data = 0.0
        for k in scales:
            mask = m.reshape(-1, W // k, k, K)
            count = mask.sum(2)
            valid = (count > 0).float()
            rendered = (C.reshape(-1, W // k, k, K) * mask).sum(2) / count.clamp(min=1)
            measured = (y.reshape(-1, W // k, k, K) * mask).sum(2) / count.clamp(min=1)
            d = torch.asinh(rendered / 0.5) - torch.asinh(measured / 0.5)
            data = data + ((torch.sqrt(d ** 2 + 0.05) - 0.2236) * valid).sum() / valid.sum().clamp(min=1) * k ** 0.5
        w = WEIGHTS
        prior = (w["wind"] * (local_wind ** 2).mean() + w["wind_change"] * ((local_wind[1:] - local_wind[:-1]) ** 2).mean()
                 + w["gain"] * (log_gain / 0.2) ** 2)
        prior_spread = (w["spread"] * (spread ** 2).mean() + ((spread[1:] - spread[:-1]) ** 2).mean()
                        + w["common_spread"] * (common_spread ** 2).mean())
        loss = (data + prior + prior_spread + w["sparse"] * (torch.sqrt(q + 1e-3) * sparse).mean()
                + w["change"] * torch.sqrt((q[1:] - q[:-1]) ** 2 + 1e-4).mean()
                + w["rate"] * (confidence * (torch.log(q + 1e-4) - log_start) ** 2).mean())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        common, wind, log_spread = current()
        per_ten_minutes = positive(emission).numpy() * KGH
    return dict(rate=per_ten_minutes.reshape(n, bins, S).mean(1), rate_bins=per_ten_minutes, wind=wind, wind_common=common,
                ly=log_spread[:, :1], lz=log_spread[:, 1:], heading=math.degrees(heading.item()), gain=math.exp(log_gain.item()),
                clock=clock.item())
