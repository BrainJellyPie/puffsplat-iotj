"""Wrong headings, wrong clocks and lost sensors in the two METEC weeks: Table S-XXVIII and Fig. 4(e) to (g).

Usage: python -m experiments.wind_faults [keys of the records, separated by commas]
Puff Splatting is evaluated without joint refinement. The compared methods use the renderer, also MDLQ.
"""
import sys

import numpy as np
import torch

from puffsplat import dispersion_methods as dm
from puffsplat import pad_networks as pn
from puffsplat.mdlq import mdlq
from puffsplat.paths import CACHE
from puffsplat.renderer import render_record

from .common import RECORDS, calibrate, ev, search_wind_pose, sn, turned, write_table

HEADING = (0, 10, 20, 30, 45, 60, 90, 135, 180)
CLOCK_ERROR = (2, 5, 10, 20, 30)
SENSORS = (8, 6, 5, 4, 3, 2)
NETWORKS = ("Transformer", "TCN", "FMPE")


def cases(P, repetition):
    """Condition, changed record and remaining sensors. The sign of the error alternates between the repetitions."""
    rng = np.random.default_rng(100 + repetition)
    sign, K = 1 if repetition % 2 == 0 else -1, len(P["R"])
    for a in HEADING:
        yield ("heading", a), turned(P, degrees=sign * a), None
    for c in CLOCK_ERROR:
        yield ("clock", c), turned(P, minutes=sign * c), None
    for n in (n for n in SENSORS if n < K):
        left = np.sort(rng.choice(K, n, replace=False))
        yield ("sensors", n), {**P, "Y": P["Y"][:, left], "M": P["M"][:, left], "R": P["R"][left]}, left


def set_network(P, net, repetition):
    """Uncalibrated and calibrated set network."""
    pose = search_wind_pose(P, seed=repetition)
    return {"Puff Splatting": sn.estimate([net], P, calibrate(P, pose))[0][0], "Uncalibrated": sn.estimate([net], P)[0][0]}


def dispersion(P, repetition):
    A = render_record(P)
    return {"Puff + Lasso": dm.window_by_window(P, A, dm.solve_lasso), "MDLQ": mdlq(dm.readings(P), A.numpy(), seed=repetition)[1]}


def pad_networks(P, base, left, nets):
    if left is not None:                                    # the networks receive lost sensors as missing readings
        mask = torch.zeros(len(base["R"]))
        mask[left] = 1
        P = {**base, "M": base["M"] * mask}
    out = {}
    for m, net in nets.items():
        torch.manual_seed(0)
        out[m] = net.predict(pn.field_inputs(P))[1]
    return out


def load_pad_networks(P, k, s):
    nets = {}
    for m in NETWORKS:
        net = pn.PadNetwork(m, pn.field_inputs(P).shape[-1], len(P["S"]))
        net.load_state_dict(torch.load(CACHE / f"{m}_{k}_{s}.pt"))
        nets[m] = net.eval()
    return nets


if __name__ == "__main__":
    T = ev.metered()
    for k in sys.argv[1].split(",") if len(sys.argv) > 1 else ("24", "22"):
        P, R = RECORDS[k](), {}

        def add(condition, scores):
            for m, p in scores.items():
                R.setdefault(condition, {}).setdefault(m, []).append(ev.mean_ap(T, k, [p]))

        for r in ev.TRAININGS:                              # Puff Splatting: one repetition for each training
            net = sn.load("set", r)
            for condition, Q, _ in cases(P, r):
                add(condition, set_network(Q, net, r))
                print(k, "Puff Splatting", r + 1, condition, {m: round(v[-1], 3) for m, v in R[condition].items()}, flush=True)
        for r in (0, 1):
            for condition, Q, _ in cases(P, r):
                add(condition, dispersion(Q, r))
        for r in (1, 2):
            nets = load_pad_networks(P, k, r)
            for condition, Q, left in cases(P, r):
                add(condition, pad_networks(Q, P, left, nets))
        for sign in (1, -1):                                # Puff + Lasso with the calibrated wind
            for kind, sizes in (("heading", HEADING), ("clock", CLOCK_ERROR)):
                for a in sizes:
                    if a or sign == 1:
                        Q = turned(P, **{"degrees" if kind == "heading" else "minutes": sign * a})
                        add((kind, a), {"Calibrated Puff + Lasso": dm.puff_lasso(Q, calibrate(Q, search_wind_pose(Q)))})
        ev.save(f"wind_faults_{k}", R)
        write_table(f"table_S28_wind_faults_{k}", [dict(condition=c, value=v, **{m: np.mean(x) for m, x in d.items()})
                                                   for (c, v), d in R.items()], ["condition", "value"])
