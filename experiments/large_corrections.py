"""Test for large corrections of the heading on 30 virtual pads: Table S-III."""
import numpy as np
import torch

from puffsplat.sites import largest_reading
from puffsplat.virtual_pads import long_records
from puffsplat.wind_search import THRESHOLD, shares_by_heading, test_large_correction, wrap

from .common import write_table

HEADINGS = np.arange(-180, 180, 15.0)
TURNS = {"None": [0], "60 to 180 degrees": [60, 75, 90, 120, 150, 180, -60, -90, -120, -150]}


def maximum_only(P):
    return {**P, "op": "max", "Y": (P["Y"] * P["M"]).amax(1, keepdim=True), "M": torch.ones(len(P["Y"]), 1)}


if __name__ == "__main__":
    cases = {"All instruments": [], "Maximum only": []}
    for i in range(30):
        P = long_records(1, 4320, 5000 + i)[0]
        for name, Q in (("All instruments", P), ("Maximum only", maximum_only(P))):
            clear = (largest_reading(Q) > 1.0).nonzero()[:, 0]
            if len(clear) >= 12:
                w = clear[torch.randperm(len(clear), generator=torch.Generator().manual_seed(0))[:100]]
                cases[name].append((P["heading_error"], shares_by_heading(Q, w, headings=HEADINGS), w.numpy()))
        print("pad", i + 1, flush=True)
    rows = []
    for name, pads in cases.items():
        for turn, angles in TURNS.items():
            error = {}
            for threshold in (-np.inf, THRESHOLD):          # a turn of the wind record shifts the curve of the explained share
                error[threshold] = np.array([abs(wrap(HEADINGS[j if v > threshold else i] + e + a)) for e, E, w in pads for a in angles
                                             for i, j, v in [test_large_correction(np.roll(E, -int(round(a / 15)), 0), HEADINGS, w)]])
            without, with_test = error.values()
            rows.append(dict(record=name, turn=turn, cases=len(without), above_30_without=(without > 30).mean(),
                             above_30_with=(with_test > 30).mean(), median_without=np.median(without), median_with=np.median(with_test)))
    write_table("table_S3_large_corrections", rows, "record")
