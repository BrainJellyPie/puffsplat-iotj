"""Transformer for one pad with six hours of signals and the rates of all twelve windows as output: Table S-XXV."""
import sys

import numpy as np
import torch
from torch import nn

from puffsplat.pad_networks import LongTransformer, channels, point_loss, training_records

from .common import KEYS, RECORDS, W, ev, write_table

WINDOWS, STEPS = 12, 3000


def train(X, Q, seed=0):
    torch.manual_seed(seed)
    net = LongTransformer(X.shape[2], Q.shape[2], WINDOWS)
    optimizer = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1.5e-3, total_steps=STEPS + 2, pct_start=0.1)
    for _ in range(STEPS):
        i = torch.randint(0, len(X), (32,))
        loss = point_loss(net(X[i].float()), Q[i])
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        schedule.step()
    return net.eval()


def predict(net, P):
    """Overlapping sequences of twelve windows, averaged where they overlap."""
    X, n = channels(P, P["Y"], P["M"]), P["n"]
    out, count = torch.zeros(n, 2 * len(P["S"])), torch.zeros(n)
    with torch.no_grad():
        for s in range(0, n, WINDOWS // 2):
            e = min(s + WINDOWS, n)
            b = max(0, e - WINDOWS)
            out[b:e] += net(X[b * W:e * W][None])[0]
            count[b:e] += 1
    return torch.sigmoid((out / count[:, None])[:, :len(P["S"])]).numpy()


if __name__ == "__main__":
    T, r = ev.metered(), {}
    for k in sys.argv[1].split(",") if len(sys.argv) > 1 else KEYS:
        P = RECORDS[k]()
        X, Q = training_records(P, 2560 if k[0] == "G" else 7680, length=WINDOWS * W, sub=1)
        r[k] = ev.mean_ap(T, k, [predict(train(X.half(), Q), P)])
        print(k, round(r[k], 3), flush=True)
    write_table("table_S25_transformer_six_hours", [dict(**r, mean=np.mean(list(r.values())))])
