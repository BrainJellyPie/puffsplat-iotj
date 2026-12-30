"""Set network after one change: Table S-XXVII, Fig. 5(b) and the first row of Table S-XXV."""
import numpy as np

from puffsplat import metrics
from puffsplat.virtual_pads import long_records

from .common import KEYS, RECORDS, calibrate, ev, network_ap, networks, search_wind_pose, sn, write_table

VARIANTS = {"Complete": ("set", (0, 1, 2)), "One wind": ("set_one_wind", (0, 1, 2)), "No exchange": ("set_no_exchange", (0,)),
            "No recurrence": ("set_no_recurrence", (0,)), "Small errors": ("set_small_errors", (0,))}


def virtual_ap(nets, pads):
    """Average precision for 24 virtual records of one day that do not occur in the training."""
    z = np.concatenate([P["Qw"].ravel() for P in pads])
    return np.mean([metrics.average_precision(z, np.concatenate([sn.estimate([n], P)[0][0].ravel() for P in pads]), slice(None)) for n in nets])


if __name__ == "__main__":
    T = ev.metered()
    P = {k: RECORDS[k]() for k in KEYS}
    wind = {k: calibrate(P[k], search_wind_pose(P[k])) for k in KEYS}
    pads, rows = long_records(24, 1440, 3000, heading_error=0.0), []
    for name, (file, seeds) in VARIANTS.items():
        nets = networks(file, seeds)
        r = {k: network_ap(T, k, P[k], nets, wind[k]) for k in KEYS}
        recorded = [network_ap(T, k, P[k], nets) for k in KEYS]
        rows.append(dict(variant=name, **r, mean=np.mean(list(r.values())), recorded=np.mean(recorded), virtual=virtual_ap(nets, pads)))
        print(rows[-1], flush=True)
    ev.save("network_variants", rows)
    write_table("table_S27_network_variants", rows, "variant")
