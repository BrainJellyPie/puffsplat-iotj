"""Differentiable renderer of Section IV-A: elongated Gaussian puffs along the path of the wind, read at the instruments."""
import math

import torch

AGE = torch.tensor([2, 5, 8, 12, 16, 21, 27, 34, 42, 52, 64, 78, 95, 115, 140, 170, 210, 260, 330, 420.0])   # seconds
EDGE = torch.cat([torch.zeros(1), (AGE[1:] + AGE[:-1]) / 2, torch.tensor([480.0])])
DT = EDGE[1:] - EDGE[:-1]
PPM = 1524.0             # ppm per g/m^3 of methane near the ground
KGH = 3.6                # kg/h per g/s
SPREAD0 = (1.5, 1.2)     # initial horizontal and vertical spread (m)


def interpolate(nodes, T, step):
    """Linear interpolation between nodes at a distance of step minutes."""
    k = torch.arange(T) / step
    i = k.long()
    f = (k - i).unsqueeze(-1)
    return nodes[i] * (1 - f) + nodes[i + 1] * f


def render(P, minutes, ly=None, lz=None, rate=None, R=None, sub=2, wind=None, spread=None):
    """Concentrations at the instruments of record P.

    Without rate, the result is the unit response in ppm per g/s, minutes x sources x instruments. With rate (T x sources, g/s),
    it is the concentration of all sources, minutes x instruments, where each puff carries the rate at the time of its release.
    ly and lz are the logarithmic corrections of the horizontal and vertical spread, sub is the number of times per minute.
    """
    S = P["S"]
    R = P["R"] if R is None else R
    wind = P["UV"] if wind is None else wind
    CY, CZ = (P["cy"], P["cz"]) if spread is None else spread
    T = len(wind)
    path = torch.cat([torch.zeros(1, 2), torch.cumsum(wind * 60, 0)])
    K, points = R.shape[:2]
    reduced = "RR" in P and R is P["R"]
    X = P["RR"] if reduced else R.reshape(-1, 3)
    height = S[:, 2][None, None, :, None]
    z = X[:, 2][None, None, None]

    def position(x):
        x = x.clamp(0, T - 0.02)
        i = x.long()
        return path[i] + (path[i + 1] - path[i]) * (x - i.float())[..., None]

    out = 0.0
    for b in range(sub):
        now = minutes.float() + (b + 0.5) / sub
        displacement = position(now)[:, None] - position(now[:, None] - EDGE[None] / 60)
        center = 0.5 * (displacement[:, 1:] + displacement[:, :-1])
        side = displacement[:, 1:] - displacement[:, :-1]
        length = side.norm(dim=-1) + 1e-6
        distance = torch.cumsum(length, 1) - 0.5 * length + 1e-3
        fy = 1.0 if ly is None else torch.exp(ly[minutes])
        fz = 1.0 if lz is None else torch.exp(lz[minutes])
        sh = CY[minutes][:, None] * distance * fy + SPREAD0[0]
        sv = CZ[minutes][:, None] * distance * fz + SPREAD0[1]
        axis = side / length[..., None]
        va = sh ** 2 + length ** 2 / 12                                             # variance along the path
        d = X[None, None, None, :, :2] - S[None, None, :, None, :2] - center[:, :, None, None]
        along = d[..., 0] * axis[:, :, None, None, 0] + d[..., 1] * axis[:, :, None, None, 1]
        across2 = d[..., 0] ** 2 + d[..., 1] ** 2 - along ** 2
        iz = (0.5 / sv ** 2)[..., None, None]
        g = torch.exp(-0.5 * along ** 2 / va[..., None, None] - 0.5 * across2 / (sh ** 2)[..., None, None])
        g = g * (torch.exp(-(z - height) ** 2 * iz) + torch.exp(-(z + height) ** 2 * iz))
        g = g * (DT[None] / ((2 * math.pi) ** 1.5 * va.sqrt() * sh * sv) * PPM / sub)[..., None, None]
        if rate is None:
            out = out + g.sum(1)
        else:
            released = rate[(now[:, None] - AGE[None] / 60).clamp(0, T - 1).long()]
            out = out + (g * released[..., None]).sum((1, 2))
    if reduced:                                                                     # beams: mean of their points
        return torch.zeros(*out.shape[:-1], K).index_add(-1, P["ri"], out * P["rw"])
    return out.reshape(*out.shape[:-1], K, points).mean(-1) if points > 1 else out


def observe(C, P):
    """What the record reports: means of five minutes, or the maximum of all instruments."""
    k = P.get("rep", 1)
    if k > 1:
        C = C.reshape(-1, k, *C.shape[1:]).mean(1).repeat_interleave(k, 0)
    return C.amax(-1, keepdim=True) if P["op"] == "max" else C


def on_reporting_windows(f, P, chunk=1500, W=30):
    """Evaluate f for the minutes of all windows with a reading and leave zeros elsewhere."""
    active = P["M"].reshape(-1, W, P["M"].shape[1]).sum((1, 2)) > 0
    t = active.repeat_interleave(W).nonzero()[:, 0]
    with torch.no_grad():
        x = torch.cat([f(i) for i in t.split(chunk)])
    if len(t) == P["T"]:
        return x
    o = torch.zeros(P["T"], *x.shape[1:])
    o[t] = x
    return o


def render_record(P, **k):
    return on_reporting_windows(lambda i: render(P, i, **k), P)


def concentration_map(P, minute, xy, z, rate, ly=None, lz=None, wind=None, sub=4):
    """Concentration (ppm) in one minute at the points xy (N x 2) and height z."""
    R = torch.cat([xy, torch.full((len(xy), 1), float(z))], 1)[:, None]
    with torch.no_grad():
        return render(P, torch.tensor([minute]), ly=ly, lz=lz, rate=rate, R=R, sub=sub, wind=wind)[0]
