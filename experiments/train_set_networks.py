"""Training of the set network, of its variants in Table S-XXVII and of the comparison with random pads in Table S-XXVI.

Usage: python -m experiments.train_set_networks [names]
After each epoch, the loss and the average precision for the monitoring files and the average precision for METEC 2022 (the
development record) are printed. They do not influence the training, which always ends after the given number of epochs.
"""
import sys

import numpy as np
import torch

from puffsplat import metrics
from puffsplat.paths import CACHE
from puffsplat.set_network import estimate, loss_function, train
from puffsplat.sites import metec22, scored

FOLDER = CACHE / "virtual"
# name: (files, epochs, trainings, options)
VARIANTS = {
    "set": ("records", range(32), 5, 3, {}),
    "set_one_wind": ("records", range(32), 5, 3, dict(used_angles=(2,))),
    "set_no_recurrence": ("records", range(32), 5, 1, dict(recurrent=False)),
    "set_no_exchange": ("records", range(32), 5, 1, dict(layers=0)),
    "set_small_errors": ("small_errors", range(32), 5, 1, {}),
    "set_random_pads": ("records", [*range(6), *range(10, 16)], 13, 1, {}),
}


def monitor():
    data = [batch for i in (32, 33) for batch in torch.load(FOLDER / f"records_{i}.pt")]
    P = metec22()

    def report(net):
        net.eval()
        with torch.no_grad():
            out = [(net(X.float(), Z.float()), q) for X, Z, q in data]
        loss = np.mean([loss_function(o, q).item() for o, q in out])
        p = np.concatenate([torch.sigmoid(o[0]).numpy().ravel() for o, _ in out])
        z = np.concatenate([q.numpy().ravel() for _, q in out])
        week = metrics.average_precision(P["Qw"], estimate([net], P)[0][0], scored(P))
        net.train()
        return f"virtual loss {loss:.4f} AP {metrics.average_precision(z, p, slice(None)):.3f} | METEC 2022 AP {week:.3f}"
    return report


if __name__ == "__main__":
    torch.set_num_threads(1)
    report = monitor()
    for name in sys.argv[1:] or VARIANTS:
        records, files, epochs, trainings, options = VARIANTS[name]
        for seed in range(trainings):
            if not (CACHE / f"{name}_{seed}.pt").exists():
                train([str(FOLDER / f"{records}_{i:02d}.pt") for i in files], epochs, seed, name, monitor=report, **options)
