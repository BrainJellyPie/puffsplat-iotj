"""Averaged readings and errors of the surveyed positions in the two METEC weeks: Table S-XXXII."""
import numpy as np
import torch

from .common import RECORDS, calibrate, ev, network_ap, networks, search_wind_pose, write_table


def averaged(P, minutes):
    K = P["Y"].shape[1]
    total, count = ((x.reshape(-1, minutes, K)).sum(1) for x in (P["Y"] * P["M"], P["M"]))
    return {**P, "Y": (total / count.clamp(min=1)).repeat_interleave(minutes, 0), "M": (count > 0).float().repeat_interleave(minutes, 0), "rep": minutes}


def displaced(P, error, seed):
    """Normally distributed errors of the horizontal positions of all sensors and sources."""
    rng = np.random.default_rng(seed)
    R, S = P["R"].clone(), P["S"].clone()
    R[:, :, :2] += torch.tensor(rng.normal(0, error, (len(R), 1, 2)), dtype=torch.float32)
    S[:, :2] += torch.tensor(rng.normal(0, error, (len(S), 2)), dtype=torch.float32)
    return {**P, "R": R, "S": S}


if __name__ == "__main__":
    T, nets, r = ev.metered(), networks(), {}
    for k in ("24", "22"):
        P0 = RECORDS[k]()
        for s, net in enumerate(nets):
            cases = {"Minute values": P0, "Means of 5 min": averaged(P0, 5), "Means of 10 min": averaged(P0, 10)}
            cases.update({f"Position error of {e} m": displaced(P0, float(e), 10 * s + e) for e in (1, 2, 5)})
            for name, P in cases.items():
                r.setdefault(name, {}).setdefault(k, []).append(network_ap(T, k, P, [net], calibrate(P, search_wind_pose(P, seed=s))))
                print(k, s + 1, name, round(r[name][k][-1], 3), flush=True)
    write_table("table_S32_averaging_and_positions", [dict(condition=n, **{k: np.mean(v) for k, v in d.items()}) for n, d in r.items()], "condition")
