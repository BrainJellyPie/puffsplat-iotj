"""A wind sensor that turns within the week, with one heading for the week or one for each day: Table S-XXIX and Fig. 4(d)."""
import math

from puffsplat.wind_search import THRESHOLD

from .common import DAY, RECORDS, W, apply_pose, calibrate, ev, network_ap, networks, search_wind_pose, section, write_table


def daily_wind(P, threshold):
    """Wind of each day calibrated with the windows of the same day."""
    wind, headings = P["UV"].clone(), []
    for d in range(0, P["n"], DAY):
        s = slice(d * W, min(P["n"], d + DAY) * W)
        pose = search_wind_pose(section(P, s.start, s.stop), threshold=threshold)
        wind[s] = apply_pose(P["UV"], pose["heading"], 0.0, pose["clock"])[s]
        headings.append(round(math.degrees(pose["heading"])))
    return wind, headings


if __name__ == "__main__":
    T, nets, rows = ev.metered(), networks(), []
    for k in ("24", "22"):
        P0 = RECORDS[k]()
        start = (P0["n"] // 2 // DAY * DAY + 20) * W        # tenth hour of the fourth day
        for turn in (0, 30, 90, 180):
            P = dict(P0)
            P["UV"] = P0["UV"].clone()
            P["UV"][start:] = apply_pose(P0["UV"], math.radians(turn))[start:]
            r = dict(record=k, turn=turn, recorded=network_ap(T, k, P, nets), one_heading=network_ap(T, k, P, nets, calibrate(P, search_wind_pose(P))))
            for name, threshold in (("daily", None), ("daily_with_test", THRESHOLD)):
                wind, headings = daily_wind(P, threshold)
                r[name] = network_ap(T, k, P, nets, wind)
                print(k, turn, name, headings, flush=True)
            rows.append(r)
    ev.save("sensor_turn", rows)
    write_table("table_S29_sensor_turn", rows, ["record", "turn"])
