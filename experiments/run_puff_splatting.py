"""Puff Splatting on the five field records with both versions of the wind search.

Usage: python -m experiments.run_puff_splatting [keys of the records, separated by commas]
Writes results/estimates/puff_splatting_<record>_<training>.pkl (second version) and puff_splatting_first_<...>.pkl.
"""
import sys

from puffsplat import metrics
from puffsplat.method import puff_splatting, step_results
from puffsplat.sites import scored

from .common import KEYS, RECORDS, ev, networks

if __name__ == "__main__":
    nets = networks()
    for k in sys.argv[1].split(",") if len(sys.argv) > 1 else KEYS:
        P = RECORDS[k]()
        ok = scored(P)
        for name, version in (("puff_splatting", 2), ("puff_splatting_first", 1)):
            for s, net in enumerate(nets):
                d = puff_splatting(P, net, seed=s, search=version)
                ev.save(f"estimates/{name}_{k}_{s}", d)
                ap = {n: round(float(metrics.average_precision(P["Qw"], p, ok)), 3) for n, (_, p) in step_results(d).items()}
                print(k, "version", version, "training", s + 1, ap, flush=True)
