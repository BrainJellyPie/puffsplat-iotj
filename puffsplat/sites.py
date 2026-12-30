"""The five field records in one common structure.

A record is a dictionary with the following entries (T minutes, n windows, K instruments, S sources).

    t       time stamps in seconds                 UV      horizontal wind vector, T x 2 (m/s)
    Y       methane above the background, T x K    M       1 for valid readings, T x K
    R       instrument points, K x points x 3 (m)  S       source positions, S x 3 (m)
    cy, cz  spread coefficients per minute         hr      local standard hour
    Qm      metered rate per minute, S x T (kg/h)  Qw      metered rate per window, n x S (kg/h)
    op      'max' if only the maximum of all instruments is reported, else 'each'
    rep     5 for records that contain means of five minutes
    raw     readings before the background is removed

Keys of the records: '24' METEC 2024, '22' METEC 2022, 'M' month record, 'G1' Ginninderra A, 'G2' Ginninderra B.
"""
import math
import warnings

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter1d, percentile_filter

from .paths import DATA

warnings.filterwarnings("ignore")

W = 30                                                      # minutes per window
LAT0, LON0 = 40.5958, -105.1399                             # origin of the METEC coordinates
MX, MY = 111320 * math.cos(math.radians(LAT0)), 110950.0    # meters per degree
SOURCES = ["Wellhead W", "Separator W", "Tanks", "Wellhead E", "Separator E"]


def tensor(x):
    return torch.tensor(np.asarray(x, np.float32))


def remove_background(y, percentile=10, width=121, smooth=20):
    """Subtract the smoothed 10th percentile of a moving window of 121 minutes from each instrument."""
    y = pd.DataFrame(y).interpolate(limit=10, limit_direction="both").values.astype(float)
    y = np.where(np.isfinite(y), y, np.nanmedian(y, 0))
    base = [gaussian_filter1d(percentile_filter(y[:, j], percentile, size=width), smooth) for j in range(y.shape[1])]
    return np.clip(y - np.stack(base, 1), 0, None)


def dispersion(speed, hour):
    """Spread coefficients of Table S-I for a wind speed (m/s) and a local hour."""
    speed = np.maximum(speed, 0.2)
    day = (hour >= 7) & (hour <= 18)
    knots = [1, 2, 3, 5, 6]
    cy = np.where(day, np.interp(speed, knots, [0.20, 0.17, 0.14, 0.10, 0.08]),
                  np.interp(speed, knots, [0.05, 0.05, 0.06, 0.08, 0.08]))
    cz = np.where(day, np.interp(speed, knots, [0.17, 0.13, 0.10, 0.07, 0.06]),
                  np.interp(speed, knots, [0.03, 0.03, 0.04, 0.06, 0.06]))
    return cy, cz


def pack(name, t, obs, uv, R, S, Q, hr, names=None, src=None, background_removed=False, op="each"):
    n = len(t) // W
    T = n * W
    uv = pd.DataFrame(uv).interpolate(limit_direction="both").values[:T]
    cy, cz = dispersion(np.hypot(*uv.T), hr[:T])
    Y = np.clip(np.nan_to_num(obs), 0, None) if background_removed else remove_background(obs)
    R = np.asarray(R, float)
    R = R[:, None] if R.ndim == 2 else R
    return dict(name=name, t=np.asarray(t, float)[:T], n=n, T=T, Y=tensor(Y[:T]), M=tensor(np.isfinite(obs)[:T]),
                UV=tensor(uv), R=tensor(R), S=tensor(S), cy=tensor(cy), cz=tensor(cz), hr=hr[:T], Qm=Q[:, :T],
                Qw=Q[:, :T].reshape(len(Q), n, W).mean(-1).T, names=names, src=src, op=op, raw=obs[:T])


def to_components(speed, direction):
    """Wind vector from the speed and the mathematical angle toward which the wind blows (radians)."""
    return np.stack([speed * np.cos(direction), speed * np.sin(direction)], 1)


def metec24():
    import rdata
    d = rdata.read_rds(DATA / "MDLQ/input_data/input_data_SAMPLE.RData")
    truth = rdata.read_rds(DATA / "MDLQ/input_data/ground_truth.RData")
    t = np.asarray(d["times"], float)
    names = [str(x) for x in d["obs"].columns]
    sensors = pd.read_csv(DATA / "MDLQ/input_data/sensor_locations.csv").set_index("name")
    sources = pd.read_csv(DATA / "MDLQ/input_data/source_locations.csv")
    R = np.stack([[(sensors.lon[k] - LON0) * MX, (sensors.lat[k] - LAT0) * MY, 2.0] for k in names])
    S = np.stack([(sources.lon - LON0) * MX, (sources.lat - LAT0) * MY, sources.height], 1)
    Q = np.zeros((5, len(t)))
    for i in range(len(truth)):
        on = (t >= truth.start.values[i]) & (t <= truth.end.values[i])
        for j, c in enumerate(["EG4W", "EG4S", "EG4T", "EG5W", "EG5S"]):
            rate = truth[c].values[i]
            if np.isfinite(rate):
                Q[j, on] += rate
    uv = to_components(np.asarray(d["WS"], float), np.asarray(d["WD"], float))
    return pack("METEC 2024", t, np.asarray(d["obs"], float), uv, R, S, Q, (t / 3600 - 7) % 24, names, SOURCES)


def _metec22_layout():
    names = ["S", "NW", "SE", "E", "N", "W", "SW", "NE"]
    order = ["Wellhead.West", "Separator.West", "Tank", "Wellhead.East", "Separator.East"]
    sensors = pd.read_csv(DATA / "DLQ/input_data/sensor_locations.csv", encoding="utf-8-sig").set_index("name")
    sources = pd.read_csv(DATA / "DLQ/input_data/source_locations.csv", encoding="utf-8-sig").set_index("name").loc[order]
    R = np.stack([[(sensors.lon[k] - LON0) * MX, (sensors.lat[k] - LAT0) * MY, 2.4] for k in names])
    S = np.stack([(sources.lon - LON0) * MX, (sources.lat - LAT0) * MY, sources.height], 1)
    return names, R, S


def _metec22_rates(t):
    log = pd.read_csv(DATA / "DLQ/input_data/leak_data.csv")
    Q = np.zeros((5, len(t)))
    index = {"4W": 0, "4S": 1, "4T": 2, "5W": 3, "5S": 4}
    for r in log.itertuples():
        a, b = (pd.Timestamp(x).timestamp() for x in (r.tc_ExpStartDatetime, r.tc_ExpEndDatetime))
        on = (t >= a) & (t <= b)
        if on.any() and r.tc_EquipmentGroupID in index:
            Q[index[r.tc_EquipmentGroupID], on] += r.tc_C1MassFlow / 1000.0
    return Q


def metec22():
    d = pd.read_csv(DATA / "DLQ/input_data/ADED_data_clean_SAMPLE.csv")
    d["time"] = pd.to_datetime(d.time)
    names, R, S = _metec22_layout()
    minutes = pd.date_range(d.time.min(), d.time.max(), freq="1min")
    obs = d.pivot_table(index="time", columns="name", values="methane").reindex(minutes)[names]
    angle = np.radians(d["wind.direction"])
    d["u"], d["v"] = -d["wind.speed"] * np.sin(angle), -d["wind.speed"] * np.cos(angle)
    uv = np.stack([d.groupby("time")[c].median().reindex(obs.index).values for c in "uv"], 1)
    t = obs.index.values.astype("datetime64[s]").astype(float)
    P = pack("METEC 2022", t, obs.values, uv, R, S, _metec22_rates(t), (t / 3600 - 7) % 24, names, SOURCES)
    P["stations"] = {k: g.groupby("time")[["u", "v"]].median().reindex(obs.index).values[: P["T"]]
                     for k, g in d.groupby("name") if g.u.notna().any()}
    return P


def with_station(P, station):
    """METEC 2022 with the record of one of its three wind sensors ('E', 'NW' or 'SW')."""
    P = dict(P)
    P["UV"] = tensor(pd.DataFrame(P["stations"][station]).interpolate(limit_direction="both").values)
    cy, cz = dispersion(P["UV"].norm(dim=1).numpy(), P["hr"])
    P["cy"], P["cz"] = tensor(cy), tensor(cz)
    return P


def month22():
    """The month of 2022 for which only the maximum of all instruments is public."""
    import rdata
    d = rdata.read_rds(DATA / "DLQ/output_data/DLQ_output.RData")
    t = np.asarray(d["event.mask"].time, float)
    names, R, S = _metec22_layout()
    uv = to_components(np.asarray(d["WS"], float), np.asarray(d["WD"], float))
    y = np.asarray(d["max.obs"], float)[:, None]
    return pack("Month record", t, y, uv, R, S, _metec22_rates(t), (t / 3600 - 7) % 24, names, SOURCES,
                background_removed=True, op="max")


def in_week_of_2022(t):
    """Windows of the month record that belong to the seven days of METEC 2022."""
    return (t >= pd.Timestamp("2022-05-09").timestamp()) & (t < pd.Timestamp("2022-05-16").timestamp())


def ginninderra(k=1, points=5, added=4):
    """Ginninderra period k: one metered source, four added positions, beams and point sensors, means of five minutes."""
    d = pd.read_csv(DATA / f"BayesianAT/Scripts/GA-inversion-data-{k}.csv")
    d["Time"] = pd.to_datetime(d.Time)
    ins = d.groupby("inst_no").first()
    ids = list(ins.index)
    start, end = d.Time.min().floor("30min"), d.Time.max().ceil("30min")
    steps = pd.date_range(start, end, freq="5min", inclusive="left")
    obs = d.pivot_table(index="Time", columns="inst_no", values="Concentration").reindex(steps)[ids]
    m = d.groupby("Time").first().reindex(steps)
    angle = np.radians(m.wind_dir)
    uv = np.stack([-m.wind_speed * np.sin(angle), -m.wind_speed * np.cos(angle)], 1)
    R = []
    for i in ids:
        a = ins.loc[i]
        if np.isfinite(a.x2):                               # beam: five points at equal distances
            f = (np.arange(points) + 0.5) / points
            R.append(np.stack([a.x1 + (a.x2 - a.x1) * f, a.y1 + (a.y2 - a.y1) * f, np.full(points, a.z)], 1))
        else:
            R.append(np.tile([a.x1, a.y1, a.z], (points, 1)))
    angle = np.deg2rad(45 + 90 * np.arange(added))
    release = [-21.78, 21.09, 0.3]
    corners = np.stack([release[0] + 30 * np.cos(angle), release[1] + 30 * np.sin(angle), np.full(added, 0.3)], 1)
    S = np.concatenate([[release], corners])

    def per_minute(x):
        return np.repeat(np.asarray(x, float), 5, 0)
    rate = m.release_rate.values * 60 / 1000.0              # g/min to kg/h
    t = np.arange(len(steps) * 5) * 60.0 + start.timestamp()
    Q = np.zeros((1 + added, len(t)))
    Q[0] = np.nan_to_num(per_minute(rate))
    P = pack(f"Ginninderra {'AB'[k - 1]}", t, per_minute(obs.values), per_minute(uv), np.stack(R), S, Q, (t / 3600) % 24,
             [str(ins.loc[i].inst_name) for i in ids], ["Release"] + [f"Added {i + 1}" for i in range(added)])
    P["rep"] = 5
    P["valid"] = per_minute(np.isfinite(rate).astype(float))[: P["T"]]
    # point sensors need one point only, which shortens the rendering
    count = [1 if ins.loc[i].inst_group in ("EC", "Picarro") else points for i in ids]
    P["RR"] = torch.cat([P["R"][j, :c] for j, c in enumerate(count)])
    P["ri"] = torch.tensor(np.repeat(np.arange(len(count)), count))
    P["rw"] = torch.tensor(np.repeat(1.0 / np.array(count), count), dtype=torch.float32)
    return P


def point_sensors(P):
    return [i for i in range(len(P["R"])) if np.ptp(P["R"][i, :, 0].numpy()) < 1]


RECORDS = {"24": metec24, "22": metec22, "M": month22, "G1": lambda: ginninderra(1), "G2": lambda: ginninderra(2)}
KEYS = list(RECORDS)
NAMES = {"24": "METEC 2024", "22": "METEC 2022", "M": "Month", "G1": "Ginninderra A", "G2": "Ginninderra B"}


def scored(P):
    """Windows in which an instrument reports and the metered rate is known for more than half of the window."""
    ok = (P["M"].reshape(P["n"], -1).sum(1) > 0).numpy()
    return ok & (P["valid"].reshape(P["n"], -1).mean(1) > 0.5) if "valid" in P else ok


def largest_reading(P):
    """Largest reading of each window (ppm)."""
    return (P["Y"] * P["M"]).reshape(P["n"], -1).amax(1)


def section(P, a, b):
    """Minutes a to b of a record."""
    Q = dict(P)
    for x in ("Y", "M", "UV", "cy", "cz"):
        Q[x] = P[x][a:b]
    Q["T"], Q["n"] = b - a, (b - a) // W
    return Q
