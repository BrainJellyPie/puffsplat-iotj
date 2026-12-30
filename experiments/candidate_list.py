"""Arrangement, number and completeness of the candidate sources: Tables S-XX, S-XXXIV and S-XXXV.

Usage: python -m experiments.candidate_list [arrangement] [number] [missing]
"""
import math
import sys

import numpy as np
import pandas as pd
import torch

from puffsplat import dispersion_methods as dm
from puffsplat import metrics
from puffsplat.renderer import observe, render_record
from puffsplat.sites import largest_reading
from puffsplat.wind_search import explained_share

from .common import RECORDS, calibrate, ev, networks, search_wind_pose, sn, write_table


def arrangement(T, nets):
    """The release point of Ginninderra as the middle candidate and as each of the four outer candidates."""
    rows = []
    for k in ("G1", "G2"):
        P0, Q, ok = RECORDS[k](), T[k]["Q"], T[k]["ok"]
        S0 = P0["S"]
        offset = S0[1:] - S0[:1]
        for name, c in (("Middle", None), ("NE", 0), ("NW", 1), ("SW", 2), ("SE", 3)):
            S = S0.clone()
            if c is not None:                               # the added positions are moved, not the release point
                S[1] = S0[0] - offset[c]
                S[2:] = S[1] + offset[[j for j in range(4) if j != c]]
            P = {**P0, "S": S}
            A = observe(render_record(P), P)
            p = {"Puff Splatting": [x[0] for x in sn.estimate(nets, P, calibrate(P, search_wind_pose(P)))],
                 "DLQ": [dm.dlq(P, A)[1]], "Puff + Lasso": [dm.window_by_window(P, A, dm.solve_lasso)],
                 "Back trajectory": [dm.back_trajectory(P, A)], "Puff + NNLS": [dm.window_by_window(P, A, dm.solve_nnls)],
                 "Puff + Kalman": [dm.kalman(P, A)]}
            constant = np.zeros_like(Q)
            constant[:, 0 if c is None else 1] = 1
            p["Constant, middle"] = [constant]
            rows += [dict(record=k, method=m, place=name, AP=np.mean([metrics.average_precision(Q, x, ok) for x in v])) for m, v in p.items()]
            print(rows[-len(p):], flush=True)
    d = pd.DataFrame(rows).pivot_table(index=["record", "method"], columns="place", values="AP", sort=False)
    d["Mean"] = d.mean(1)
    write_table("table_S20_arrangement", d)


def number(T, nets):
    """Additional positions without equipment, and two omitted positions at Ginninderra."""
    rows = []
    for k in ("24", "22", "G1", "G2"):
        P0, Q0, ok = RECORDS[k](), T[k]["Q"], T[k]["ok"]
        S0 = P0["S"].numpy()
        wind = calibrate(P0, search_wind_pose(P0))
        for count in (3, 5, 8, 11) if k[0] == "G" else (5, 8, 11):
            ap = []
            for seed in range(1 if count == 5 else 3):
                rng, S, Q = np.random.default_rng(seed), S0, Q0
                if count == 3:
                    omitted = rng.choice(np.arange(1, 5), 2, replace=False)
                    keep = [j for j in range(5) if j not in omitted]
                    S, Q = S0[keep], Q0[:, keep]
                low, high = S0[:, :2].min(0) - 10, S0[:, :2].max(0) + 10
                while len(S) < count:
                    x = rng.uniform(low, high)
                    if np.min(np.hypot(*(S[:, :2] - x).T)) > 10:
                        S, Q = np.r_[S, [[*x, S0[:, 2].mean()]]], np.c_[Q, np.zeros(len(Q))]
                P = {**P0, "S": torch.tensor(S, dtype=torch.float32)}
                ap += [metrics.average_precision(Q, p, ok) for p, _, _ in sn.estimate(nets, P, wind)]
            rows.append(dict(record=k, candidates=count, AP=np.mean(ap)))
            print(rows[-1], flush=True)
    write_table("table_S34_number_of_candidates", pd.DataFrame(rows).pivot(index="record", columns="candidates", values="AP"))


def without(P, j):
    return {**P, "S": P["S"][[i for i in range(len(P["S"])) if i != j]]}


def missing(T):
    """A source that is missing from the list: heading of the record, and explained share of windows with one active source."""
    rows = []
    for k in ("24", "22", "G1"):
        P, Q, r = RECORDS[k](), T[k]["Q"], {}
        pose = search_wind_pose(P)
        if k != "G1":
            headings = [math.degrees(search_wind_pose(without(P, j))["heading"]) for j in range(5)]
            r = dict(heading=math.degrees(pose["heading"]), most_negative=min(headings), least_negative=max(headings))
        wind = calibrate(P, pose)
        for limit in (1.0,) if k != "G1" else (0.3, 1.0):
            single = (largest_reading(P).numpy() > limit) & T[k]["ok"] & ((Q > 0).sum(1) == 1)
            w = torch.tensor(np.where(single)[0])
            source = (Q[w] > 0).argmax(1)
            omitted = np.stack([explained_share(without(P, j), wind, w) for j in range(5)])
            rows.append(dict(record=k, limit=limit, **r, share=np.median(explained_share(P, wind, w)),
                             share_without_active=np.median(omitted[source, np.arange(len(w))])))
    write_table("table_S35_missing_source", rows, ["record", "limit"])


if __name__ == "__main__":
    parts, T = sys.argv[1:] or ["arrangement", "number", "missing"], ev.metered()
    if "arrangement" in parts:
        arrangement(T, networks())
    if "number" in parts:
        number(T, networks())
    if "missing" in parts:
        missing(T)
