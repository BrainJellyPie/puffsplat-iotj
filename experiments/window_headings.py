"""One heading for each window instead of one for the record: Table S-XXIV. Needs results/heading.pkl.

At Ginninderra, the windows with a largest reading above 0.3 ppm are used, and the limit of 1 ppm is tested in addition.
"""
import math

import numpy as np
import torch

from puffsplat.dispersion_methods import puff_lasso
from puffsplat.sites import largest_reading
from puffsplat.wind_search import HEADINGS, apply_pose, shares_by_heading

from .common import CLOCK, KEYS, RECORDS, W, ev, network_ap, networks, write_table

NEAR = HEADINGS[np.abs(HEADINGS) <= 45]


def rotate_windows(wind, degrees):
    a = torch.tensor(np.repeat(np.radians(degrees), W), dtype=torch.float32)
    c, s = torch.cos(a), torch.sin(a)
    return torch.stack([wind[:, 0] * c - wind[:, 1] * s, wind[:, 0] * s + wind[:, 1] * c], 1)


if __name__ == "__main__":
    T, nets, H, rows = ev.metered(), networks(), ev.read("heading"), []
    for k in KEYS:
        P = RECORDS[k]()
        heading = H["M without week" if k == "M" else k]["heading"]
        winds = {"recorded": P["UV"], "record": apply_pose(P["UV"], math.radians(heading), 0.0, CLOCK[k])}
        for limit in (0.3, 1.0) if k[0] == "G" else (1.0,):
            w = (largest_reading(P) > limit).nonzero()[:, 0].numpy()
            own = np.zeros(P["n"])
            own[w] = NEAR[shares_by_heading(P, w, CLOCK[k], NEAR).argmax(0)]
            winds[f"window, {limit} ppm"] = rotate_windows(apply_pose(P["UV"], 0.0, 0.0, CLOCK[k]), own)
            print(k, limit, f"standard deviation of the headings {own[w].std():.0f} degrees", flush=True)
        for name, wind in winds.items():
            rows.append(dict(record=k, heading=name, set_network=network_ap(T, k, P, nets, wind), puff_lasso=ev.mean_ap(T, k, [puff_lasso(P, wind)])))
            print(rows[-1], flush=True)
    write_table("table_S24_window_headings", rows, ["record", "heading"])
