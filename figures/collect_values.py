"""Collects the plotted values of Figs. 1 to 6 from the results of the experiments in results/figure_values.pkl.

Usage: python -m figures.collect_values [fig1] [fig2] ... Without arguments, the values of all figures are collected.
"""
import math
import sys

import numpy as np
import pandas as pd
import torch

from experiments.compare_methods import choice_and_detection, steps
from puffsplat import evaluation as ev
from puffsplat import metrics
from puffsplat import virtual_pads as vp
from puffsplat.renderer import KGH, concentration_map, observe, on_reporting_windows, render
from puffsplat.set_network import ANGLES, record_inputs, responses
from puffsplat.sites import KEYS, RECORDS, SOURCES, W, in_week_of_2022, tensor
from puffsplat.wind_search import apply_pose

METEC = ("24", "22", "M")
FOUR = (ev.OURS, "Transformer", "Puff + Lasso", "MDLQ")


def grid(low, high, size):
    x, y = np.meshgrid(np.linspace(low[0], high[0], size[0]), np.linspace(low[1], high[1], size[1]))
    return x, y, tensor(np.stack([x.ravel(), y.ravel()], 1))


def fig1():
    """Plumes of virtual pads for the drawing of the method. No field data are used."""
    src = np.array([[-22, -4, 2.0], [-12, 10, 2.0], [4, -8, 2.5], [14, 9, 2.0], [25, -3, 2.0]])
    a = 2 * np.pi * (np.arange(8) + 0.3) / 8
    sen = np.stack([46 * np.cos(a), 34 * np.sin(a), np.full(8, 2.0)], 1)
    t = np.arange(60.0)
    speed, direction = 2.1 + 0.3 * np.sin(t / 7), np.radians(28 + 16 * np.sin(t / 6.0) + 7 * np.sin(t / 2.3))
    P = dict(T=60, UV=tensor(np.stack([speed * np.cos(direction), speed * np.sin(direction)], 1)), cy=tensor(np.full(60, 0.13)),
             cz=tensor(np.full(60, 0.1)), S=tensor(src), R=tensor(sen)[:, None], op="each")
    nx, ny = 150, 110
    x, y, xy = grid((-58, -43), (58, 43), (nx, ny))

    def unit(Q, points, wind):
        R = torch.cat([points, torch.full((len(points), 1), 2.0)], 1)[:, None]
        with torch.no_grad():
            return render(Q, torch.tensor([40]), R=R, sub=5, wind=wind)[0].reshape(-1, ny, nx).numpy()
    pads = []
    for seed, S, K, turn in ((21, 4, 7, 2.2), (8, 6, 10, -0.6), (33, 3, 12, 0.9)):
        s, k = vp.layout(np.random.default_rng(seed), S, K)
        L = np.abs(k[:, :2]).max() * 1.12
        points = tensor(np.stack([x.ravel() / 58 * L, y.ravel() / 43 * L], 1))
        pads.append(dict(src=s, sen=k, L=L, C=unit({**P, "S": tensor(s)}, points, apply_pose(P["UV"], turn))))
    recorded = vp.autoregressive(np.random.default_rng(2), 120, 9.0, 1)[:, 0]
    return dict(src=src, sen=sen, az=direction, unit={d: unit(P, xy, apply_pose(P["UV"], math.radians(d))) for d in (-30, -15, 0, 15, 30)},
                pads=pads, recorded=recorded, true=recorded + 0.8 * vp.autoregressive(np.random.default_rng(4), 120, 3.0, 1)[:, 0])


def rendered_scene(d):
    """Wind, spread and rates (g/s) after joint refinement, for the renderer."""
    f = d["fit"]
    rate = tensor(np.repeat(f["rate_bins"], 10, 0) * np.repeat(d["p"], W, 0) / KGH)
    return dict(rate=rate, wind=torch.tensor(f["wind"]), ly=torch.tensor(f["ly"]), lz=torch.tensor(f["lz"]))


def best_minute(P, T, k, scene):
    """Minute with the largest readings in the window with the best agreement among the windows with the most active sources."""
    active, best = (T[k]["Q"] > 0).sum(1), (-9, 0)
    ok = T[k]["ok"] & (T[k]["peak"] > (3 if k[0] != "G" else 1.2))
    for i in np.where(ok & (active >= min(active[ok].max(), 3)))[0]:
        t = torch.arange(i * W, i * W + W)
        y, m = P["Y"][t].numpy(), P["M"][t].numpy() > 0
        with torch.no_grad():
            r = observe(render(P, t, **scene), P).numpy()
        agreement = np.corrcoef(np.arcsinh(y[m] / 0.3), np.arcsinh(r[m] / 0.3))[0, 1] + 0.15 * min((y.max(0) > 1).sum(), 4)
        best = max(best, (agreement, i))
    s = slice(best[1] * W, best[1] * W + W)
    return s.start + int((P["Y"][s] * P["M"][s]).numpy().sum(1).argmax())


def fig2():
    T, D = ev.metered(), {}
    for k in ("24", "22", "G1"):
        P, scene = RECORDS[k](), rendered_scene(ev.read(f"estimates/puff_splatting_{k}_0"))
        t = best_minute(P, T, k, scene)
        low, high = ((-75.0, -58.0), (77.0, 60.0)) if k[0] != "G" else ((-98.0, -46.0), (54.0, 72.0))
        x, _, xy = grid(low, high, (228, 177))
        D[k] = dict(minute=t, low=low, high=high, C=concentration_map(P, t, xy, 2.0, sub=8, **scene).numpy().reshape(x.shape),
                    y=P["Y"][t].numpy(), valid=P["M"][t].numpy() > 0, active=P["Qm"][:, t] > 0, S=P["S"].numpy(), R=P["R"].numpy(),
                    wind=scene["wind"][t].numpy(), recorded=P["UV"][t].numpy())
        if k == "24":
            with torch.no_grad():
                C = torch.cat([observe(render(P, m, **scene), P) for m in torch.arange(P["T"]).split(1500)]).numpy()
            D["signals"] = dict(Y=P["Y"].numpy(), C=C, M=P["M"].numpy() > 0)
    V = ev.estimates()[ev.OURS]
    q, p = V["24"][0]
    D["week"] = dict(Q=T["24"]["Q"], q=q * ev.scale_factor(T, V, "24", 0), p=p, hour=T["24"]["hour"], names=SOURCES)
    return D


def releases(T, V):
    """Metered and estimated mean rate of each release that lasts at least two scored windows."""
    out = []
    for k in KEYS:
        Q, ok = T[k]["Q"], T[k]["ok"]
        q = np.mean([x * ev.scale_factor(T, V, k, s) for s, (x, _) in enumerate(V[k])], 0)
        for j in range(Q.shape[1]):
            change = np.flatnonzero(np.diff(np.r_[0, (Q[:, j] > 0).astype(int), 0]))
            for a, b in zip(change[::2], change[1::2]):
                w = np.arange(a, b)[ok[a:b]]
                if len(w) >= 2:
                    out.append((k, Q[w, j].mean(), q[w, j].mean()))
    return out


def fig3():
    T, R = ev.metered(), ev.estimates()
    g = ev.table(T, R).groupby(["method", "record"])[["AP", "rate_error"]].mean().unstack()
    order = list(g["AP"][KEYS].mean(1).sort_values(ascending=False).index)
    B, choice = ev.bootstrap(T, R), {}
    for m in FOUR:
        c = choice_and_detection(T, R[m])
        choice[m] = [c[f"right source {k}"] for k in METEC]
    r = [x for x in releases(T, R[ev.OURS]) if x[0] != "M"]
    within = np.array([0.5 <= e / m <= 2 for _, m, e in r])
    print("releases", len(r), "within a factor of two", within.sum())                # last rows of Table S-XVI
    for k in ("24", "22", "G1", "G2"):
        of_record = np.array([x[0] == k for x in r])
        print(k, "releases", of_record.sum(), "within a factor of two", within[of_record].sum())
    return dict(order=order, AP=g["AP"].loc[order, KEYS].values, rate_error=g["rate_error"].loc[order, KEYS].values,
                gain={m: B[m]["AP"][:3] for m in B}, choice=choice, releases=r)


def fig4():
    H, G, F = ev.read("heading"), ev.read("heading_references"), {k: ev.read(f"wind_faults_{k}") for k in ("24", "22")}
    turn = pd.DataFrame(ev.read("sensor_turn")).groupby("turn")[["recorded", "one_heading", "daily"]].mean()

    def ap(m, kind, x, keys=("24", "22")):
        return float(np.mean([np.mean(F[k][(kind, x)][m]) for k in keys]))
    faults = {}
    for m in ("Puff Splatting", "Uncalibrated", "Transformer", "Calibrated Puff + Lasso", "Puff + Lasso", "MDLQ"):
        unchanged = ap(m, "heading", 0)
        faults[m] = dict(heading=[ap(m, "heading", x) for x in (0, 10, 20, 30, 45, 60, 90, 135, 180)],
                         clock=[unchanged] + [ap(m, "clock", x) for x in (2, 5, 10, 20, 30)])
        if "alibrated" not in m:                            # METEC 2022 has eight sensors
            eight = (ap(m, "sensors", 8, ("24",)) + ap(m, "heading", 0, ("22",))) / 2
            faults[m]["sensors"] = [ap(m, "sensors", x) for x in (2, 3, 4, 5, 6)] + [eight, unchanged]
    return dict(heading={k: dict(curve=d["shares"].mean(1), best=d["heading"], interval=d["interval"]) for k, d in H.items()},
                clock={k: (H[k]["clocks"], H[k]["shares_by_clock"]) for k in ("24", "22", "G1")},
                reference={k: d["geometry"][0] for k, d in G.items()}, turn={c: turn[c].values for c in turn}, faults=faults)


def clearest_window(P, T):
    """Window of METEC 2022 with one active source in which the match has one clear maximum under the five winds."""
    Q = T["22"]["Q"]
    _, Z = record_inputs(P)
    C, best = Z[..., :len(ANGLES)].numpy(), (-np.inf, 0, 0)
    for i in np.where((Q > 0).sum(1) == 1)[0]:
        if T["22"]["peak"][i] <= 4:
            continue
        j = Q[i].argmax()
        c = np.nanmean(np.sort(C[i, j], 0)[-3:], 0)
        strong = (P["Y"][i * W:i * W + W].numpy().max(0) > 1).sum()
        v = c.max() - np.sort(c)[1] + 0.3 * (c.argmax() in (1, 3)) + 0.15 * min(strong, 3)
        if v > best[0]:
            best = v, i, j
    return best[1], best[2], C


def fig5():
    T, P = ev.metered(), RECORDS["22"]()
    i, j, C = clearest_window(P, T)
    s = slice(i * W, i * W + W)
    y = P["Y"][s].numpy()
    t = s.start + int(y.sum(1).argmax())
    low, high = (-69.0, -53.0), (71.0, 57.0)
    x, _, xy = grid(low, high, (210, 165))
    R = torch.cat([xy, torch.full((x.size, 1), 2.4)], 1)[:, None]
    with torch.no_grad():
        maps = [render(P, torch.tensor([t]), R=R, sub=8, wind=apply_pose(P["UV"], math.radians(a)))[0, j].reshape(x.shape).numpy()
                for a in ANGLES]
    A = on_reporting_windows(lambda m: responses(P, m), P)
    series = [dict(y=y[:, k], unit=A[s, j, k].numpy(), match=C[i, j, k]) for k in np.argsort(-y.max(0))[:2]]
    V = steps()
    e = ev.table(T, V).groupby(["method", "record"])["rate_error"].mean()
    wind = [("Puff Splatting", *(np.mean([ev.mean_ap(T, k, [p for _, p in V[w][k]]) for k in METEC]) for w in ("recorded", "calibrated")))]
    for m in ("Plume + NNLS", "Puff + NNLS", "Puff + Lasso", "Puff + Kalman", "Back trajectory", "DLQ", "MDLQ"):
        wind.append((m, *(np.mean([ev.mean_ap(T, k, [ev.read(f"estimates/dispersion_{w}_{k}")[m][1]]) for k in METEC])
                          for w in ("recorded", "calibrated"))))
    variants = {r["variant"]: r for r in ev.read("network_variants")}
    parts = [("Set network", variants["Complete"]["mean"]), *((n, variants[n]["mean"]) for n in ("One wind", "No recurrence", "No exchange", "Small errors")),
             ("Recorded wind", variants["Complete"]["recorded"])]
    return dict(angles=ANGLES, low=low, high=high, maps=maps, reading=P["Y"][t].numpy(), R=P["R"].numpy()[:, 0], S=P["S"].numpy()[j],
                score=np.nanmean(np.sort(C[i, j], 0)[-3:], 0), series=series, parts=parts,
                steps={n: [e[n, k] for k in KEYS] for n in V}, wind=wind[:1] + sorted(wind[1:], key=lambda r: -r[2]))


def fig6():
    T, R = ev.metered(), ev.estimates()
    M, V = T["M"], R[ev.OURS]
    q = np.mean([a * ev.scale_factor(T, V, "M", s) for s, (a, _) in enumerate(V["M"])], 0)
    local = pd.to_datetime(M["t"], unit="s") - pd.Timedelta(hours=6)                    # daylight saving time
    day = (local.normalize() - local.normalize()[0]).days.values
    half_hour, week = (local.hour * 2 + local.minute // 30).values, in_week_of_2022(M["t"])

    def calendar(x):
        a = np.full((day.max() + 1, 48), np.nan)
        a[day, half_hour] = x
        return a
    labels = [(local[0].normalize() + pd.Timedelta(days=d)).strftime("%-d %b") for d in range(0, day.max() + 1, 7)]
    limits, detected = [0.03, 0.2, 0.4, 0.8, 1.6, 10], {}
    for m in FOUR:                                          # threshold: exceeded by 5 % of the inactive combinations of the record
        hit = [[] for _ in limits[1:]]
        for k in METEC:
            Q, ok = T[k]["Q"], T[k]["ok"]
            for _, p in R[m][k]:
                threshold = np.quantile(p[ok][Q[ok] == 0], 0.95)
                for i in range(5):
                    s = (Q > limits[i]) & (Q <= limits[i + 1]) & ok[:, None]
                    hit[i] += list(p[s] > threshold)
        detected[m] = [np.mean(h) for h in hit]
    reliability, source, edges = {}, {}, np.array([0, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0001])
    for m in (ev.OURS, "Transformer", "MDLQ"):
        p = np.concatenate([x[T[k]["ok"]].ravel() for k in KEYS for _, x in R[m][k]])
        z = np.concatenate([(T[k]["Q"][T[k]["ok"]] > 0).ravel() for k in KEYS for _ in R[m][k]])
        b = np.digitize(p, edges) - 1
        reliability[m] = np.array([(p[b == i].mean(), z[b == i].mean()) for i in range(len(edges) - 1) if (b == i).sum() > 20])
        source[m] = [np.mean([metrics.average_precision(M["Q"][:, [j]], x[:, [j]], M["ok"]) for _, x in R[m]["M"]]) for j in range(5)]
    return dict(metered=calendar(M["Q"].sum(1)), estimated=calendar(q.sum(1)), labels=labels, week=(day[week].min(), day[week].max() + 1),
                detected=detected, sections=ev.read("heading_sections"), reliability=reliability, source=source,
                active=(M["Q"][M["ok"]] > 0).mean(0))


if __name__ == "__main__":
    values = ev.read("figure_values") if ev.exists("figure_values") else {}
    for name in sys.argv[1:] or ("fig1", "fig2", "fig3", "fig4", "fig5", "fig6"):
        values[name] = globals()[name]()
        ev.save("figure_values", values)
        print(name, "collected", flush=True)
