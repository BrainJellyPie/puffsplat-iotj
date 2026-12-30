"""Amount of data that the heading needs: Tables S-IV and S-IX, Fig. 6(c), and turns of complete records (Section S-II-B).

Needs results/heading.pkl.
"""
import numpy as np

from puffsplat.wind_search import THRESHOLD, heading_from_shares, wrap

from .common import DAY, ev, write_table

RECORDS_USED = ("24", "22", "G1", "G2", "M without week")
RANGES = {"M without week": (12, 50, 100, 200, 400, 1000)}


def random_selections(E, w, sizes=(25, 50, 100, 200, 400), samples=500):
    """Share of random selections of windows whose heading deviates by more than 30 degrees from that of all windows."""
    full = heading_from_shares(E, w, None)
    for m in (m for m in sizes if m <= len(w)):
        rng = np.random.default_rng(1)
        d = []
        for _ in range(samples):
            s = np.sort(rng.choice(len(w), m, replace=False))
            d.append([abs(wrap(heading_from_shares(E[:, s], w[s], v) - full)) for v in (None, THRESHOLD)])
        yield m, (np.array(d) > 30).mean(0)


def sections(E, w):
    """For all sections of consecutive days: days, clear windows, and deviation from the heading of the complete record without
    and with the test for large corrections."""
    full, day, rows = heading_from_shares(E, w, None), w // DAY, []
    for a in range(day.min(), day.max() + 1):
        for b in range(a, day.max() + 1):
            s = np.where((day >= a) & (day <= b))[0]
            if len(s) < 6 or not (day == a).any() or not (day == b).any():
                continue                                    # a section starts and ends with a day that has clear windows
            rows.append((b - a + 1, len(s), *(abs(wrap(heading_from_shares(E[:, s], w[s], v) - full)) for v in (None, THRESHOLD))))
    return np.array(rows)


def turns(E, w):
    """Error of the heading after the wind record is turned by multiples of 15 degrees."""
    full = heading_from_shares(E, w)
    return {a: wrap(heading_from_shares(np.roll(E, -a // 5, 0), w) + a - full) for a in range(-180, 180, 15)}


if __name__ == "__main__":
    H, S = ev.read("heading"), {}
    selections, days = [], []
    for k in RECORDS_USED:
        E, w = H[k]["shares"], H[k]["windows"]
        for m, (without, with_test) in random_selections(E, w):
            selections.append(dict(record=k, windows=m, test_omitted=without, test_applied=with_test))
        r = S[k] = sections(E, w)
        r = r[r[:, 0] < r[:, 0].max()]                      # the complete record is not a section of itself
        limits = RANGES.get(k, (6, 25, 50, 100, 1000))
        for lo, hi in zip(limits[:-1], limits[1:]):
            x = r[(r[:, 1] >= lo) & (r[:, 1] < hi)]
            if len(x):
                days.append(dict(record=k, windows=f"{lo}-{min(hi, len(w))}", sections=len(x), days=f"{x[:, 0].min():.0f}-{x[:, 0].max():.0f}",
                                 median_omitted=np.median(x[:, 2]), max_omitted=x[:, 2].max(), median_applied=np.median(x[:, 3]),
                                 max_applied=x[:, 3].max()))
        d = turns(E, w)
        small, large = ([abs(v) for a, v in d.items() if (abs(a) <= 45) == s] for s in (True, False))
        print(f"{k}: turns up to 45 degrees found within 10 degrees {np.mean(np.array(small) < 10):.2f}, larger turns "
              f"{np.mean(np.array(large) < 10):.2f}, largest error {max(small + large):.1f}", flush=True)
    ev.save("heading_sections", S)
    write_table("table_S4_random_selections", selections, "record")
    write_table("table_S9_sections_of_days", days, "record")
