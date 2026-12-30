"""Constant of the weights (Section S-II-A), port of MDLQ (Section S-VI-A), blocks of one day (Section S-VIII-F) and computing time
(Section S-VIII-G)."""
import time

import numpy as np
import rdata

from puffsplat.paths import DATA
from puffsplat.refinement import refine
from puffsplat.wind_search import HEADINGS, clear_windows, shares_by_heading, vertex

from .common import CLOCK, RECORDS, calibrate, ev, networks, search_wind_pose, sn, write_table

NEAR = HEADINGS[np.abs(HEADINGS) <= 45]
PUBLISHED = "MDLQ/output_data/MDLQ_output_30min_interval_30min_step_SAMPLE.RData"


def published_rates():
    """Rates of the original MDLQ for METEC 2024 (kg/h), NaN where the program did not return a rate."""
    out = rdata.read_rds(DATA / PUBLISHED)["out"]
    return np.array([[np.nan if str(q) in ("no info", "DNC") else float(q) for q in np.asarray(window["q.hat"], object)] for window in out])


if __name__ == "__main__":
    rows = []
    for k in ("24", "22"):                                  # readings times c have the same effect as the constant 0.3 / c
        P = RECORDS[k]()
        w = clear_windows(P)
        for c in (3.0, 1.0, 0.3):
            m = shares_by_heading({**P, "Y": P["Y"] * c}, w, CLOCK[k], NEAR).mean(1)
            i = int(m.argmax())
            rows.append(dict(record=k, constant=0.3 / c, heading=NEAR[i] + vertex(*m[i - 1:i + 2])))
    write_table("section_S2A_constant_of_weights", rows, ["record", "constant"])

    P, net = RECORDS["24"](), networks(seeds=(0,))[0]
    start = time.time()
    pose = search_wind_pose(P)
    first = sn.estimate([net], P, calibrate(P, pose))[0]
    middle = time.time()
    refine(P, np.clip(first[0], 1e-3, 1 - 1e-3), *first[1:], pose)
    print(f"METEC 2024: wind search and one pass {middle - start:.0f} s, joint refinement {time.time() - middle:.0f} s, "
          f"{sum(x.numel() for x in net.parameters())} weights", flush=True)

    if ev.exists("estimates/dispersion_24"):
        published, port = published_rates(), ev.read("estimates/dispersion_24")["MDLQ"][0]
        given = np.isfinite(published)
        print(f"MDLQ for METEC 2024: correlation of the port with the published rates "
              f"{np.corrcoef(published[given], port[given])[0, 1]:.4f}", flush=True)

    if ev.exists("estimates/Transformer_G2_0"):
        T, R = ev.metered(), ev.estimates()
        rows = [dict(block=f"{b // 2} h", method=m, AP=d["AP"][0], low=d["AP"][1], high=d["AP"][2], p_AP=d["AP"][4], p_rate_error=d["rate_error"][4])
                for b in (12, 48) for m, d in ev.bootstrap(T, R, block=b).items()]
        write_table("section_S8F_blocks_of_bootstrap", rows, ["block", "method"])
