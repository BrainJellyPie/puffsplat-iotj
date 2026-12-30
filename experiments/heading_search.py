"""Heading and clock from all clear windows of each record: Table III, Fig. 4(a) to (c), and Tables S-II, S-VI and S-VIII.

Stores the explained share of each window for all 72 headings in results/heading.pkl, which other experiments use.
"""
import numpy as np

from puffsplat.sites import in_week_of_2022, metec22, with_station
from puffsplat.wind_search import HEADINGS, apply_pose, clear_windows, explained_share, heading_from_shares, shares_by_heading, wrap

from .common import CLOCK, DAY, NAMES, RECORDS, W, ev, interval, write_table

STATIONS = {"E": "East", "NW": "Northwest", "SW": "Southwest"}


def blocks_of(windows, block=12):
    return [np.where(windows // block == b)[0] for b in np.unique(windows // block)]


def bootstrap_heading(E, windows, samples=500, threshold=2.5):
    """Interval of the heading. The complete choice is repeated for each sample of blocks of six hours."""
    best = heading_from_shares(E, windows, threshold)
    blocks, rng = blocks_of(windows), np.random.default_rng(0)
    d = []
    for _ in range(samples):
        drawn = [blocks[j] for j in rng.integers(0, len(blocks), len(blocks))]
        label = np.concatenate([np.full(len(b), 12 * i) for i, b in enumerate(drawn)])
        d.append(wrap(heading_from_shares(E[:, np.concatenate(drawn)], label, threshold) - best))
    return best, best + interval(d)


def bootstrap_part(E, windows, samples=200):
    """Interval of the heading for the windows of the day or of the night, without the test for large corrections."""
    best = heading_from_shares(E, windows, None)
    blocks, rng = blocks_of(windows), np.random.default_rng(0)
    draws = (np.concatenate([blocks[j] for j in rng.choice(len(blocks), len(blocks))]) for _ in range(samples))
    return best, best + interval([wrap(heading_from_shares(E[:, w], windows[w], None) - best) for w in draws])


def angle_between(a, b):
    """Mean angle between the directions of two wind sensors in minutes with more than 1 m/s at both."""
    ok = np.isfinite(a).all(1) & np.isfinite(b).all(1) & (np.hypot(*a.T) > 1) & (np.hypot(*b.T) > 1)
    d = np.exp(1j * (np.arctan2(a[ok, 1], a[ok, 0]) - np.arctan2(b[ok, 1], b[ok, 0])))
    return np.degrees(np.angle(d.mean()))


def records():
    week = metec22()
    month = RECORDS["M"]()
    outside = ~in_week_of_2022(month["t"].reshape(-1, W)[:, 0])
    yield "24", RECORDS["24"](), None
    yield "22", week, None
    for s in STATIONS:
        yield "22 " + s, with_station(week, s), None
    yield "M", month, None
    yield "M without week", month, outside
    yield "G1", RECORDS["G1"](), None
    yield "G2", RECORDS["G2"](), None


if __name__ == "__main__":
    R, share, hours = {}, [], []
    for name, P, keep in records():
        k = name.split()[0]
        w = np.sort(clear_windows(P).numpy())
        w = w if keep is None else w[keep[w]]
        E = shares_by_heading(P, w, CLOCK[k])
        best, ci = bootstrap_heading(E, w)
        R[name] = dict(windows=w, shares=E, heading=best, interval=ci)
        print(f"{name}: {len(w)} windows, heading {best:.1f} [{ci[0]:.1f}, {ci[1]:.1f}], "
              f"without the test {heading_from_shares(E, w, None):.1f}", flush=True)
        if name in ("24", "22", "M without week", "G1", "G2"):
            m = E.mean(1)
            days = (P["n"] if keep is None else keep.sum()) / DAY
            share.append(dict(record=NAMES[k], windows=len(w), per_day=len(w) / days, best=m.max(),
                              recorded=m[np.abs(HEADINGS).argmin()], worst=m.min()))
            hour = P["hr"].reshape(-1, W)[:, 0][w]
            day = (hour >= 7) & (hour < 18)
            for part, use in (("7:00 to 18:00", day), ("Other", ~day)):
                h, c = bootstrap_part(E[:, use], w[use]) if use.sum() >= 12 else (np.nan, (np.nan, np.nan))
                hours.append(dict(record=NAMES[k], hours=part, windows=use.sum(), heading=h, low=c[0], high=c[1]))
        if name in ("24", "22", "G1"):                      # clock curves of Fig. 4(b)
            clocks = np.arange(-40, 41.0)
            wind = [apply_pose(P["UV"], np.radians(best), 0.0, float(c)) for c in clocks]
            R[name]["clocks"], R[name]["shares_by_clock"] = clocks, np.array([explained_share(P, u, clear_windows(P)).mean() for u in wind])
    ev.save("heading", R)
    write_table("table_3_heading", [dict(record=n, heading=d["heading"], low=d["interval"][0], high=d["interval"][1]) for n, d in R.items()],
                "record")
    write_table("table_S2_explained_share", share, "record")
    write_table("table_S6_day_and_night", hours, "record")
    S = metec22()["stations"]
    pairs = [(a, b) for i, a in enumerate(STATIONS) for b in list(STATIONS)[i + 1:]]
    write_table("table_S8_wind_sensors", [dict(sensors=f"{STATIONS[a]} minus {STATIONS[b]}", recorded=angle_between(S[a], S[b]),
                                               corrections=R[f"22 {b}"]["heading"] - R[f"22 {a}"]["heading"]) for a, b in pairs], "sensors")
