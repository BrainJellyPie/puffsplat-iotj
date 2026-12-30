"""Compared networks, trained separately for each record: main comparison and Table S-XXIII.

Usage: python -m experiments.run_pad_networks [keys of the records, separated by commas]
"""
import sys

import torch

from puffsplat import metrics
from puffsplat.pad_networks import MODELS, field_inputs, fit, training_records
from puffsplat.paths import CACHE
from puffsplat.sites import scored

from .common import KEYS, RECORDS, calibrate, ev, search_wind_pose


def records(k, P):
    path = CACHE / f"pad_records_{k}.pt"
    if not path.exists():
        torch.save(training_records(P, 5000 if k[0] == "G" else 8000), path)
    X, Q = torch.load(path)
    return X, Q[:, 1]                                       # rates of the middle window


if __name__ == "__main__":
    for k in sys.argv[1].split(",") if len(sys.argv) > 1 else KEYS:
        P = RECORDS[k]()
        X, Q = records(k, P)
        calibrated = {**P, "UV": calibrate(P, search_wind_pose(P))}
        for model in MODELS:
            for s in ev.TRAININGS:
                net = fit(model, X, Q, seed=s)
                torch.save(net.state_dict(), CACHE / f"{model}_{k}_{s}.pt")
                for name, record in ((model, P), (f"{model}_calibrated", calibrated)):
                    torch.manual_seed(s)
                    q, p = net.predict(field_inputs(record))
                    ev.save(f"estimates/{name}_{k}_{s}", (q, p))
                    print(k, name, s + 1, f"AP {metrics.average_precision(P['Qw'], p, scored(P)):.3f}", flush=True)
