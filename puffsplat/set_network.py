"""Set network of Section IV-C and its training on virtual pads (Section IV-D and Sections S-III and S-IV)."""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import virtual_pads as vp
from .paths import CACHE
from .renderer import observe, on_reporting_windows, render
from .sites import W
from .wind_search import rotation

ANGLES = (-30.0, -15.0, 0.0, 15.0, 30.0)     # rotations of the wind in the input (degrees)
CONTEXT = 12                                 # windows that the network reads together (six hours)


def responses(P, minutes, wind=None, angles=ANGLES):
    """Unit responses under rotated winds: minutes x sources x instruments x angles."""
    wind = P["UV"] if wind is None else wind
    with torch.no_grad():
        return torch.stack([observe(render(P, minutes, wind=wind @ rotation(math.radians(a))), P) for a in angles], -1)


def inputs(P, A):
    """Input of the network from the responses A of a record: signals (windows x sources x instruments x channels x minutes)
    and statistics (windows x sources x instruments x values)."""
    T, S, K, H = A.shape
    n = T // W
    y, m = P["Y"][:T], P["M"][:T]
    response, signal = torch.asinh(A / 0.5), torch.asinh(y / 0.3)
    middle = A[..., H // 2]
    share = middle / (middle.sum(1, keepdim=True) + 0.1)

    def per_minute(x):
        return x[:, None, None, None].expand(T, S, K, 1)
    X = torch.cat([signal[:, None, :, None].expand(T, S, K, 1), response, share[..., None], m[:, None, :, None].expand(T, S, K, 1),
                   per_minute(P["UV"][:T].norm(dim=1) / 3), per_minute(P["cz"][:T] * 5)], -1)
    X = X.reshape(n, W, S, K, -1).permute(0, 2, 3, 4, 1)

    a = A.reshape(n, W, S, K, H)
    a_log = response.reshape(n, W, S, K, H)
    y_masked = (y * m).reshape(n, W, 1, K, 1)
    y_log = (signal * m).reshape(n, W, 1, K, 1)
    mask = m.reshape(n, W, 1, K, 1)
    count = mask.sum(1).clamp(min=1)
    a_mean = (a_log * mask).sum(1) / count
    y_mean = y_log.sum(1) / count
    da = (a_log - a_mean[:, None]) * mask
    dy = (y_log - y_mean[:, None]) * mask
    correlation = (da * dy).sum(1) / (da.pow(2).sum(1) * dy.pow(2).sum(1) + 1e-3).sqrt()
    slope = torch.log((a * y_masked).sum(1).clamp(min=0) / ((a * mask).pow(2).sum(1) + 1.0) + 0.01)
    valid = mask.sum(1) / W
    Z = torch.cat([correlation, slope, a_mean, y_mean.expand(n, S, K, 1), valid.expand(n, S, K, 1)], -1)
    return X, Z


class SetNetwork(nn.Module):
    """Probability, logarithm of the rate and its spread for each window and source, for any number of sources and instruments.

    used_angles, recurrent and layers define the variants of Table S-XXVII: (2,) reads the wind without rotations only,
    recurrent=False omits the recurrent layer, and layers=0 omits the exchange between sources and instruments.
    """

    def __init__(self, angles=len(ANGLES), width=64, layers=3, recurrent=True, used_angles=None):
        super().__init__()
        D = width
        self.used_angles, self.angles, self.recurrent = used_angles, angles, recurrent
        H = angles if used_angles is None else len(used_angles)
        self.signal = nn.Sequential(nn.Conv1d(H + 5, 48, 5, 3, 2), nn.GELU(), nn.Conv1d(48, D, 3, 2, 1), nn.GELU())
        self.pair = nn.Sequential(nn.Linear(3 * H + 2 + 2 * D, D), nn.GELU(), nn.Linear(D, D))
        self.exchange = nn.ModuleList([nn.Sequential(nn.LayerNorm(6 * D), nn.Linear(6 * D, 2 * D), nn.GELU(), nn.Linear(2 * D, D))
                                       for _ in range(layers)])
        self.attention = nn.Linear(D, 4)
        self.source = nn.Sequential(nn.LayerNorm(5 * D), nn.Linear(5 * D, D), nn.GELU())
        self.time = nn.GRU(D, D // 2, batch_first=True, bidirectional=True)
        self.output = nn.Sequential(nn.LayerNorm(3 * D), nn.Linear(3 * D, D), nn.GELU(), nn.Linear(D, 3))

    def forward(self, X, Z):
        """X: batch x windows x S x K x channels x minutes, Z: batch x windows x S x K x values."""
        if self.used_angles is not None:
            h, used = self.angles, list(self.used_angles)
            X = X[:, :, :, :, [0] + [1 + i for i in used] + list(range(1 + h, h + 5))]
            Z = Z[..., [i + b * h for b in range(3) for i in used] + [3 * h, 3 * h + 1]]
        B, n, S, K, C, w = X.shape
        h = self.signal(X.reshape(-1, C, w))
        e = self.pair(torch.cat([h.mean(-1), h.amax(-1), Z.reshape(-1, Z.shape[-1])], -1)).reshape(B, n, S, K, -1)
        for layer in self.exchange:
            pooled = [e.mean(3, keepdim=True), e.amax(3, keepdim=True), e.mean(2, keepdim=True), e.amax(2, keepdim=True),
                      e.mean((2, 3), keepdim=True)]
            e = e + layer(torch.cat([e] + [x.expand_as(e) for x in pooled], -1))
        a = torch.softmax(self.attention(e), 3)
        u = self.source(torch.cat([(a[..., i:i + 1] * e).sum(3) for i in range(4)] + [e.amax(3)], -1))
        g = self.time(u.transpose(1, 2).reshape(B * S, n, -1))[0].reshape(B, S, n, -1).transpose(1, 2) if self.recurrent else u
        o = self.output(torch.cat([u, g, g.mean(2, keepdim=True).expand_as(g)], -1))
        return o[..., 0], o[..., 1], o[..., 2].clamp(-3, 1.5)


def loss_function(o, q):
    """Cross entropy of the release and Laplace likelihood of the logarithm of the rate."""
    active = (q > 0).float()
    cross_entropy = F.binary_cross_entropy_with_logits(o[0], active)
    error = torch.log(q.clamp(min=0.02)) - o[1]
    return cross_entropy + ((((error * torch.exp(-o[2])).abs() + o[2]) * active).sum() / active.sum().clamp(min=1)) * 0.3


def sample(P):
    X, Z = inputs(P, responses(P, torch.arange(P["T"])))
    return X, Z, torch.tensor(P["Qw"], dtype=torch.float32)


def stack(samples):
    X, Z, q = zip(*samples)
    return torch.stack(X).half(), torch.stack(Z).half(), torch.stack(q)


def make_file(path, seed, batches=60, size=8, windows=6, small_errors=False):
    """Virtual records of three hours, each on a pad of its own. Records of a batch share the number of sources and instruments."""
    rng = np.random.default_rng(seed)
    T = windows * W
    out = []
    for _ in range(batches):
        S, K = int(rng.integers(3, 8)), int(rng.integers(5, 14))
        kind = rng.choice(["each", "mean", "max"], p=[0.6, 0.25, 0.15])
        K = K + 4 if kind == "mean" else K
        samples = []
        for _ in range(size):
            src, sen = vp.layout(rng, S, K)
            level = 0.1 if small_errors else rng.uniform(0.6, 1.5)
            P = vp.virtual_record(rng, T, src, sen, {k: v * level for k, v in vp.ERRORS.items()})
            if kind == "mean":                              # means of five minutes, instruments with gaps
                P["rep"] = 5
                P["Y"] = P["Y"].reshape(-1, 5, K).mean(1).repeat_interleave(5, 0)
                gaps = (rng.random((T // 30, K)) < rng.uniform(0.4, 1.0)).repeat(30, 0)
                gaps = gaps & (rng.random((T // 5, K)) < 0.8).repeat(5, 0)
                P["M"] = torch.tensor(gaps, dtype=torch.float32)
                P["Y"] = P["Y"] * P["M"]
            elif kind == "max":                             # maximum of all instruments
                P["op"], P["Y"], P["M"] = "max", P["Y"].amax(1, keepdim=True), P["M"][:, :1]
            elif rng.random() < 0.3:                        # one instrument without data
                P["M"][:, rng.integers(0, K)] = 0
            samples.append(sample(P))
        out.append(stack(samples))
    torch.save(out, path)


def train(files, epochs, seed=0, name="set", rate=2e-3, monitor=None, **options):
    """Train on the files of virtual records and store the weights. monitor(network) returns a text that is printed only."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = SetNetwork(**options)
    steps = len(torch.load(files[0])) * len(files) * epochs
    optimizer = torch.optim.AdamW(net.parameters(), rate, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, total_steps=steps + 5, pct_start=0.1)
    start, losses = time.time(), []
    for epoch in range(epochs):
        for f in np.random.permutation(files):
            data = torch.load(f)
            for i in np.random.permutation(len(data)):
                X, Z, q = data[i]
                loss = loss_function(net(X.float(), Z.float()), q)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
                schedule.step()
                losses.append(loss.item())
        text = monitor(net) if monitor and (epoch % max(1, epochs // 5) == 0 or epoch == epochs - 1) else ""
        print(f"{name} {seed} epoch {epoch + 1}/{epochs} loss {np.mean(losses[-400:]):.4f} {text} {time.time() - start:.0f} s", flush=True)
    torch.save(dict(weights=net.state_dict(), options=options), CACHE / f"{name}_{seed}.pt")
    return net


def load(name="set", seed=0):
    d = torch.load(CACHE / f"{name}_{seed}.pt")
    net = SetNetwork(**d["options"])
    net.load_state_dict(d["weights"])
    return net.eval()


def apply(net, X, Z, context=CONTEXT):
    """Outputs for a record: overlapping sequences of 12 windows, averaged where they overlap."""
    n = len(X)
    out, count = torch.zeros(3, n, X.shape[1]), torch.zeros(n)
    with torch.no_grad():
        for s in range(0, n, context // 2):
            e = min(s + context, n)
            b = max(0, e - context)
            out[:, b:e] += torch.stack(net(X[None, b:e], Z[None, b:e]))[:, 0]
            count[b:e] += 1
    o = out / count[None, :, None]
    return torch.sigmoid(o[0]).numpy(), torch.exp(o[1]).numpy(), torch.exp(o[2]).numpy()


def record_inputs(P, wind=None):
    return inputs(P, on_reporting_windows(lambda i: responses(P, i, wind), P))


def estimate(nets, P, wind=None):
    """Probability, rate if active (kg/h) and spread for each of the networks."""
    X, Z = record_inputs(P, wind)
    return [apply(net, X, Z) for net in nets]
