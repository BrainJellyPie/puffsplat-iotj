"""Compared methods with a dispersion model: main comparison and Table S-XXIII.

Usage: python -m experiments.run_dispersion_methods [keys of the records, separated by commas]
In the main comparison, MDLQ receives the published simulations of the two METEC weeks. For the comparison of the recorded with
the calibrated wind, all methods use the renderer.
"""
import sys

from puffsplat import metrics
from puffsplat.dispersion_methods import run_all
from puffsplat.sites import scored

from .common import KEYS, RECORDS, calibrate, ev, search_wind_pose

if __name__ == "__main__":
    for k in sys.argv[1].split(",") if len(sys.argv) > 1 else KEYS:
        P = RECORDS[k]()
        wind = calibrate(P, search_wind_pose(P))
        for name, options in (("dispersion", dict(key=k)), ("dispersion_recorded", {}), ("dispersion_calibrated", dict(wind=wind))):
            R = run_all(P, **options)
            ev.save(f"estimates/{name}_{k}", R)
            print(k, name, {m: round(float(metrics.average_precision(P["Qw"], p, scored(P))), 3) for m, (_, p) in R.items()}, flush=True)
