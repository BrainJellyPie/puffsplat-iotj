"""Present and earlier data only: Table S-XXXIII and the last row of Table IV.

Usage: python -m experiments.growing_record [keys of the records, separated by commas]
The set network reads the present window and the eleven windows before it.
"""
import math
import sys

import numpy as np
import torch

from puffsplat.set_network import CONTEXT, inputs, record_inputs, responses
from puffsplat.sites import largest_reading

from .common import DAY, KEYS, RECORDS, W, calibrate, ev, networks, search_wind_pose, section, write_table

ENOUGH = {"each": 25, "max": 200}                           # clear windows before the calibrated wind is used


def earlier_windows(nets, X, Z, windows, first=0):
    """Probabilities for the given windows. X and Z begin with window first."""
    p = np.zeros((len(nets), len(windows), X.shape[1]))
    with torch.no_grad():
        for row, i in enumerate(windows):
            s = slice(max(first, i - CONTEXT + 1) - first, i + 1 - first)
            for m, net in enumerate(nets):
                p[m, row] = torch.sigmoid(net(X[None, s], Z[None, s])[0][0, -1]).numpy()
    return p


def heading_from_earlier_days(P, nets):
    """The wind of each day is calibrated with the ten preceding days. The first day uses the recorded wind."""
    n = P["n"]
    p = np.zeros((len(nets), n, len(P["S"])))
    for d in range(0, n, DAY):
        wind = P["UV"]
        if d > 0:
            pose = search_wind_pose(section(P, max(0, d - 10 * DAY) * W, d * W))
            wind = calibrate(P, pose)
            print(f"day {d // DAY + 1}: heading {math.degrees(pose['heading']):.0f}, clock {pose['clock']:.0f}", flush=True)
        first, last = max(0, d - CONTEXT + 1), min(n, d + DAY)
        part = section(P, first * W, last * W)
        if part["M"].sum() == 0:
            continue
        A = torch.cat([responses(P, t, wind) for t in torch.arange(first * W, last * W).split(1500)])
        p[:, d:last] = earlier_windows(nets, *inputs(part, A), range(d, last), first)
    return p


if __name__ == "__main__":
    T, nets, rows = ev.metered(), networks(), []
    for k in sys.argv[1].split(",") if len(sys.argv) > 1 else KEYS:
        P = RECORDS[k]()
        n = P["n"]
        p = {"recorded": earlier_windows(nets, *record_inputs(P), range(n)),
             "whole record": earlier_windows(nets, *record_inputs(P, calibrate(P, search_wind_pose(P))), range(n)),
             "earlier days": heading_from_earlier_days(P, nets)}
        clear = (largest_reading(P) > 1.0).nonzero()[:, 0].numpy()
        p["after enough windows"] = p["recorded"].copy()
        for d in range(0, n, DAY):
            if (clear < d).sum() >= ENOUGH[P["op"]]:
                p["after enough windows"][:, d:d + DAY] = p["earlier days"][:, d:d + DAY]
        rows.append(dict(record=k, **{name: ev.mean_ap(T, k, v) for name, v in p.items()}))
        print(rows[-1], flush=True)
    ev.save("growing_record", rows)
    write_table("table_S33_growing_record", rows, "record")
