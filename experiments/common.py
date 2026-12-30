"""Functions shared by the experiments. Run each experiment from the root of the repository, e.g., python -m experiments.compare_methods."""
import math

import numpy as np
import pandas as pd
import torch

from puffsplat import evaluation as ev
from puffsplat import set_network as sn
from puffsplat.paths import RESULTS
from puffsplat.sites import KEYS, NAMES, RECORDS, W, section
from puffsplat.wind_search import apply_pose, calibrate, search_wind_pose

torch.set_num_threads(1)
DAY = 48                                                                # windows per day
CLOCK = {"24": -0.5, "22": 0.0, "M": 0.0, "G1": 3.0, "G2": 4.0}         # clock offsets of Section S-II-D (minutes)


def networks(name="set", seeds=ev.TRAININGS):
    return [sn.load(name, s) for s in seeds]


def network_ap(T, k, P, nets, wind=None):
    """Mean average precision of the set networks for record k, without joint refinement."""
    return ev.mean_ap(T, k, [p for p, _, _ in sn.estimate(nets, P, wind)])


def turned(P, degrees=0.0, minutes=0.0):
    """Record with a wrong heading or a wrong clock of the wind sensor."""
    P = dict(P)
    P["UV"] = apply_pose(P["UV"], math.radians(degrees), 0.0, float(minutes))
    return P


def write_table(name, rows, index=None):
    """Print a table and store it as results/tables/<name>.csv."""
    d = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if index is not None:
        d = d.set_index(index)
    path = RESULTS / "tables" / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(path)
    print(f"\n{name}\n{d.round(3).to_string()}", flush=True)


def interval(x):
    return np.percentile(x, [2.5, 97.5])


__all__ = ["CLOCK", "DAY", "KEYS", "NAMES", "RECORDS", "W", "apply_pose", "calibrate", "ev", "interval", "network_ap", "networks",
           "search_wind_pose", "section", "sn", "turned", "write_table"]
