"""Records without gas and with gas that is moved by half the record against the wind: Table S-XXXI. First training only."""
from puffsplat.metrics import average_precision

from .common import KEYS, RECORDS, W, calibrate, ev, networks, search_wind_pose, sn, write_table

if __name__ == "__main__":
    T, net, rows = ev.metered(), networks(seeds=(0,)), []
    for k in KEYS:
        P, Q, ok = RECORDS[k](), T[k]["Q"], T[k]["ok"]
        wind = calibrate(P, search_wind_pose(P))
        half = P["T"] // 2 // W * W
        moved = {**P, "Y": P["Y"].roll(half, 0), "M": P["M"].roll(half, 0)}
        ok_moved = ok & (moved["M"].reshape(P["n"], -1).sum(1).numpy() > 0)
        p, p_moved, p_empty = (sn.estimate(net, R, wind)[0][0] for R in (P, moved, {**P, "Y": P["Y"] * 0}))
        rows.append(dict(record=k, original=average_precision(Q, p, ok), active=(Q[ok] > 0).mean(),
                         moved=average_precision(Q, p_moved, ok_moved), active_moved=(Q[ok_moved] > 0).mean(),
                         without_gas=p_empty[ok].mean(0).max()))
    write_table("table_S31_negative_controls", rows, "record")
