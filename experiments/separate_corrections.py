"""Only the heading or only the clock calibrated: Table S-XXI. Each wind sensor of METEC 2022 alone: Table S-XXII."""
from puffsplat.dispersion_methods import puff_lasso
from puffsplat.sites import metec22, with_station

from .common import KEYS, RECORDS, apply_pose, calibrate, ev, network_ap, networks, search_wind_pose, write_table

if __name__ == "__main__":
    T, nets, rows = ev.metered(), networks(), []
    for k in KEYS:
        P = RECORDS[k]()
        pose = search_wind_pose(P)
        rows.append(dict(record=k, recorded=network_ap(T, k, P, nets),
                         heading=network_ap(T, k, P, nets, apply_pose(P["UV"], pose["heading"])),
                         clock=network_ap(T, k, P, nets, apply_pose(P["UV"], 0.0, 0.0, pose["clock"])),
                         both=network_ap(T, k, P, nets, calibrate(P, pose))))
        print(rows[-1], flush=True)
    write_table("table_S21_separate_corrections", rows, "record")

    rows = []
    for s in ("E", "NW", "SW"):
        P = with_station(metec22(), s)
        wind = calibrate(P, search_wind_pose(P))
        rows.append(dict(sensor=s, network_recorded=network_ap(T, "22", P, nets), network_calibrated=network_ap(T, "22", P, nets, wind),
                         lasso_recorded=ev.mean_ap(T, "22", [puff_lasso(P, P["UV"])]), lasso_calibrated=ev.mean_ap(T, "22", [puff_lasso(P, wind)])))
    write_table("table_S22_single_wind_sensors", rows, "sensor")
