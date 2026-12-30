"""Readings and simulations of the published programs DLQ and MDLQ for the two METEC weeks, as input of MDLQ.

Run experiments/prepare_mdlq_inputs.R first. Writes cache/mdlq_inputs.npz.
"""
import numpy as np
import pandas as pd
import rdata

from puffsplat.paths import CACHE, DATA
from puffsplat.sites import W, metec22

SOURCES_24 = ["Wellhead.West", "Separator.West", "Tanks", "Wellhead.East", "Separator.East"]
SOURCES_22 = ["Wellhead.West", "Separator.West", "Tank", "Wellhead.East", "Separator.East"]


def week24():
    d = rdata.read_rds(DATA / "MDLQ/input_data/input_data_SAMPLE.RData")
    simulated = np.stack([np.asarray(d[s]) for s in SOURCES_24], 1)
    readings = pd.read_csv(CACHE / "background_24.csv").values[:, 1:]
    n = len(readings) // W * W
    return readings[:n], simulated[:n]


def week22():
    d = rdata.read_rds(DATA / "DLQ/output_data/simulation_output_SAMPLE.RData")
    P = metec22()
    columns = [str(c) for c in d["obs"].columns]
    order = [columns.index(c) for c in P["names"]]
    simulated = np.stack([np.asarray(d[s])[:, order] for s in SOURCES_22], 1)
    readings = pd.read_csv(CACHE / "background_22.csv")

    def place(t, x):                                        # on the minutes of the complete week
        y = np.full((P["T"],) + x.shape[1:], np.nan)
        i = np.round((t - P["t"][0]) / 60).astype(int)
        inside = (i >= 0) & (i < P["T"])
        y[i[inside]] = x[inside]
        return y
    return (place(readings.t.values, readings[P["names"]].values),
            np.nan_to_num(place(np.asarray(d["times"], float), simulated)))


if __name__ == "__main__":
    Y24, S24 = week24()
    Y22, S22 = week22()
    np.savez(CACHE / "mdlq_inputs.npz", Y24=Y24, S24=S24, Y22=Y22, S22=S22)
