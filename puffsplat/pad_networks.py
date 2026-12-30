"""Compared networks that are trained for one pad (Section S-VI-C): 90 minutes of signals in, rates of the middle window out."""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .renderer import KGH, render
from .sites import W, tensor
from .virtual_pads import ERRORS, autoregressive, schedule

MODELS = ["MLP", "TCN", "LSTM", "FNO", "PatchTST", "iTransformer", "Transformer", "NPE", "FMPE"]
INPUT = 3 * W


def channels(P, Y, M, s=slice(None)):
    """Input channels for each minute: readings, valid readings, wind vector and vertical spread."""
    return torch.cat([torch.asinh(Y / 0.5) * M, M, P["UV"][s] / 3, P["cy"][s][:, None] * 5], 1)


def training_records(P, count, seed=1, length=INPUT, sub=2):
    """Virtual records with the layout, the wind and the missing readings of pad P."""
    rng = np.random.default_rng(seed)
    S, K, rep = len(P["S"]), P["Y"].shape[1], P.get("rep", 1)
    X, Q = [], []
    for _ in range(count):
        a = int(rng.integers(0, P["T"] - length - 1))
        s = slice(a, a + length)
        level = rng.uniform(0.6, 1.5)
        e = {k: v * level for k, v in ERRORS.items()}
        uv = P["UV"][s].numpy()
        b = math.radians(e["heading"] * rng.standard_normal())
        true = uv @ np.array([[math.cos(b), math.sin(b)], [-math.sin(b), math.cos(b)]]) + e["slow"] * autoregressive(rng, length, 12.0)
        true = true + e["fast"] * autoregressive(rng, length, 1.5) * np.minimum(np.hypot(*uv.T) / 2, 1)[:, None]
        lw = tensor(rng.standard_normal(2) * e["width"] + e["hour"] * autoregressive(rng, length, 60.0))
        q = schedule(rng, length, S)
        with torch.no_grad():
            C = render(P, torch.arange(length), ly=lw[:, :1], lz=lw[:, 1:], rate=tensor(q) / KGH, wind=tensor(true),
                       spread=(P["cy"][s], P["cz"][s]), sub=sub).numpy()
        k = C.shape[1]
        C = C * np.exp(e["gain"] * rng.standard_normal(k)[None] + e["fluctuation"] * autoregressive(rng, length, 2.5, k))
        C = C + np.abs(e["noise"] * rng.uniform(0.3, 1.7) * autoregressive(rng, length, 4.0, k))
        if P["op"] == "max":
            C = C.max(1, keepdims=True)
        if rep > 1:
            C = np.repeat(C.reshape(-1, rep, K).mean(1), rep, 0)
        X.append(channels(P, tensor(np.clip(C, 0, None)), P["M"][s], s))
        Q.append(q.reshape(length // W, W, S).mean(1))
    return torch.stack(X), tensor(np.array(Q))


def field_inputs(P):
    """The same input for each window of the measured record. The record is mirrored at its ends."""
    X = channels(P, P["Y"], P["M"])
    X = torch.cat([X[:W].flip(0), X, X[-W:].flip(0)])
    return torch.stack([X[i * W:i * W + INPUT] for i in range(P["n"])])


class SpectralLayer(nn.Module):
    def __init__(self, D, modes):
        super().__init__()
        self.modes = modes
        self.w = nn.Parameter(torch.randn(D, D, modes, 2) / D)

    def forward(self, x):
        f = torch.fft.rfft(x)
        o = torch.zeros_like(f)
        o[..., :self.modes] = torch.einsum("bdm,dem->bem", f[..., :self.modes], torch.view_as_complex(self.w))
        return torch.fft.irfft(o, n=x.shape[-1])


def transformer(D, layers=2):
    layer = nn.TransformerEncoderLayer(D, 4, 2 * D, 0.1, batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class Encoder(nn.Module):
    """Encoders of the compared networks. Each returns one vector for the middle window."""

    def __init__(self, model, C, D=64):
        super().__init__()
        self.model, T = model, INPUT
        if model == "MLP":
            self.body = nn.Sequential(nn.Flatten(), nn.Linear(C * T // 3, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, D), nn.GELU())
        elif model == "TCN":
            self.first = nn.Conv1d(C, D, 1)
            self.body = nn.ModuleList([nn.Conv1d(D, D, 3, padding=2 ** i, dilation=2 ** i) for i in range(5)])
        elif model == "LSTM":
            self.body = nn.LSTM(C, D // 2, batch_first=True, num_layers=2, bidirectional=True)
        elif model in ("Transformer", "NPE", "FMPE"):
            self.first = nn.Conv1d(C, D, 3, 3)
            self.position = nn.Parameter(torch.randn(T // 3, D) * 0.02)
            self.body = transformer(D)
        elif model == "iTransformer":
            self.first = nn.Linear(T, D)
            self.position = nn.Parameter(torch.randn(C, D) * 0.02)
            self.body = transformer(D)
        elif model == "PatchTST":
            self.first = nn.Linear(10, D)
            self.position = nn.Parameter(torch.randn(T // 10, D) * 0.02)
            self.body = transformer(D)
            self.last = nn.Linear(C * D, D)
        elif model == "FNO":
            self.first = nn.Conv1d(C, D, 1)
            self.body = nn.ModuleList([SpectralLayer(D, 12) for _ in range(3)])
            self.skip = nn.ModuleList([nn.Conv1d(D, D, 1) for _ in range(3)])

    def forward(self, x):
        B, T, C = x.shape
        c = x.transpose(1, 2)
        if self.model == "MLP":
            return self.body(F.avg_pool1d(c, 3))
        if self.model == "LSTM":
            return self.body(x)[0][:, W:2 * W].mean(1)
        if self.model in ("Transformer", "NPE", "FMPE"):
            return self.body(self.first(c).transpose(1, 2) + self.position)[:, 10:20].mean(1)
        if self.model == "iTransformer":
            return self.body(self.first(c) + self.position).mean(1)
        if self.model == "PatchTST":
            z = self.first(c.reshape(B * C, T // 10, 10)) + self.position
            return self.last(self.body(z).mean(1).reshape(B, -1))
        z = self.first(c)
        if self.model == "TCN":
            for layer in self.body:
                z = z + F.gelu(layer(z))
        else:
            for a, b in zip(self.body, self.skip):
                z = z + F.gelu(a(z) + b(z))
        return z[..., W:2 * W].mean(-1)


def dense(sizes):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.GELU()]
    return nn.Sequential(*layers[:-1])


class PadNetwork(nn.Module):
    """Point estimates (probability and rate), or samples of the rates from NPE (coupling flow) and FMPE (flow matching)."""

    def __init__(self, model, C, S, D=64):
        super().__init__()
        self.model, self.S = model, S
        self.encoder = Encoder(model, C, D)
        if model == "NPE":
            self.flow = nn.ModuleList([dense([S + D, 96, 96, 2 * S]) for _ in range(6)])
            g = torch.Generator().manual_seed(1)
            self.register_buffer("masks", torch.stack([(torch.randperm(S, generator=g) < (S + i % 2) // 2).float() for i in range(6)]))
        elif model == "FMPE":
            self.field = dense([S + D + 8, 160, 160, S])
        else:
            self.head = nn.Linear(D, 2 * S)

    @staticmethod
    def latent(q):
        """Logarithm of the rate for active sources, a separate mode for inactive sources."""
        return torch.where(q > 0, torch.log(q.clamp(min=0.03)) + 1.5, -5.0 + 0.5 * torch.randn_like(q)) / 2.5

    @staticmethod
    def time_features(t):
        k = (1, 2, 4, 8)
        return torch.cat([torch.sin(t * math.pi * i) for i in k] + [torch.cos(t * math.pi * i) for i in k], -1)

    def coupling(self, f, m, z, h):
        a, b = f(torch.cat([z * m, h], -1)).chunk(2, -1)
        return 2 * torch.tanh(a / 2) * (1 - m), b * (1 - m)

    def loss(self, x, q):
        h = self.encoder(x)
        if self.model == "NPE":
            z, log_determinant = self.latent(q), 0.0
            for f, m in zip(self.flow, self.masks):
                a, b = self.coupling(f, m, z, h)
                z = z * torch.exp(a) + b
                log_determinant = log_determinant + a.sum(-1)
            return (0.5 * (z ** 2).sum(-1) - log_determinant).mean()
        if self.model == "FMPE":
            z1 = self.latent(q)
            z0 = torch.randn_like(z1)
            t = torch.rand(len(q), 1)
            zt = (1 - t) * z0 + t * z1
            return ((self.field(torch.cat([zt, h, self.time_features(t)], -1)) - (z1 - z0)) ** 2).mean()
        return point_loss(self.head(h), q)

    @torch.no_grad()
    def predict(self, x, samples=200):
        """Rate (kg/h) and probability of a release."""
        h = self.encoder(x)
        if self.model not in ("NPE", "FMPE"):
            o = self.head(h)
            p = torch.sigmoid(o[:, :self.S])
            return (p * torch.exp(o[:, self.S:].clamp(-4, 3))).numpy(), p.numpy()
        h = h[:, None].expand(-1, samples, -1)
        z = torch.randn(len(x), samples, self.S)
        if self.model == "NPE":
            for f, m in zip(reversed(self.flow), reversed(self.masks)):
                a, b = self.coupling(f, m, z, h)
                z = (z - b) * torch.exp(-a)
        else:
            for i in range(20):
                t = torch.full((len(x), samples, 1), (i + 0.5) / 20)
                z = z + self.field(torch.cat([z, h, self.time_features(t)], -1)) / 20
        v = z * 2.5
        active = (v > -2.6).float()
        return (torch.exp((v - 1.5).clamp(-4, 3)) * active).mean(1).numpy(), active.mean(1).numpy()


def point_loss(o, q):
    """Cross entropy of the release and smooth absolute error of the logarithm of the rate for active sources."""
    S = q.shape[-1]
    active = (q > 0).float()
    error = F.smooth_l1_loss(o[..., S:], torch.log(q.clamp(min=0.03)), reduction="none")
    return F.binary_cross_entropy_with_logits(o[..., :S], active) + (error * active).sum() / active.sum().clamp(min=1)


def fit(model, X, Q, seed=0):
    """Train one network. X and Q come from training_records, Q for the middle window."""
    steps, batch = (2000, 24) if model == "PatchTST" else (3000, 64)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = PadNetwork(model, X.shape[-1], Q.shape[1])
    optimizer = torch.optim.AdamW(net.parameters(), 1.5e-3, weight_decay=1e-3)
    schedule_ = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1.5e-3, total_steps=steps, pct_start=0.1)
    for _ in range(steps):
        i = torch.tensor(rng.integers(0, len(X), batch))
        loss = net.loss(X[i], Q[i])
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        schedule_.step()
    return net.eval()


class LongTransformer(nn.Module):
    """Transformer for six hours of signals with the rates of all twelve windows as output (Section S-VII-F)."""

    def __init__(self, C, S, windows=12, D=64):
        super().__init__()
        self.windows = windows
        self.first = nn.Conv1d(C, D, 3, 3)
        self.position = nn.Parameter(torch.randn(windows * W // 3, D) * 0.02)
        self.body = transformer(D)
        self.head = nn.Linear(D, 2 * S)

    def forward(self, x):
        z = self.body(self.first(x.transpose(1, 2)).transpose(1, 2) + self.position)
        return self.head(z.reshape(len(z), self.windows, W // 3, -1).mean(2))
