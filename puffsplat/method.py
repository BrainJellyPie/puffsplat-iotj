"""Puff Splatting for a complete record: wind search, set network, joint refinement and the second pass of the network."""
import numpy as np

from .refinement import refine
from .set_network import estimate
from .wind_search import calibrate, search_wind_pose


def puff_splatting(P, net, seed=0, search=2):
    """Probability p and rate q (kg/h, probability times rate) for each window and source, with the results of each step."""
    recorded = estimate([net], P)[0]
    pose = search_wind_pose(P, seed=seed, version=search)
    first = estimate([net], P, calibrate(P, pose))[0]
    fit = refine(P, np.clip(first[0], 1e-3, 1 - 1e-3), *first[1:], pose, seed=seed)
    second = estimate([net], P, fit["wind_common"])[0]
    rate = np.sqrt(np.clip(fit["rate"], 1e-3, None) * second[1])
    return dict(p=second[0], q=second[0] * rate, pose=pose, recorded=recorded, first=first, second=second,
                fit={k: (v.numpy() if hasattr(v, "numpy") else v) for k, v in fit.items()})


def step_results(d):
    """(rate, probability) after each step: network with the recorded wind, with the calibrated wind, and the complete method."""
    return {"recorded": (d["recorded"][0] * d["recorded"][1], d["recorded"][0]),
            "calibrated": (d["first"][0] * d["first"][1], d["first"][0]), "complete": (d["q"], d["p"])}
