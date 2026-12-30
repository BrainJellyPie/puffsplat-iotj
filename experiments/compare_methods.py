"""Scores of all methods: Table IV, Tables S-V, S-XII to S-XIX, S-XXIII and S-XXX.

Needs the results of run_puff_splatting, run_dispersion_methods and run_pad_networks.
"""
import numpy as np
import pandas as pd

from puffsplat import metrics
from puffsplat.dispersion_methods import METHODS as DISPERSION
from puffsplat.method import step_results
from puffsplat.pad_networks import MODELS
from puffsplat.sites import SOURCES, in_week_of_2022

from .common import KEYS, W, ev, write_table

OURS, METEC = ev.OURS, ("24", "22", "M")


def steps():
    """Results of Puff Splatting after each step, in the form of ev.estimates()."""
    V = {n: {k: [] for k in KEYS} for n in ("recorded", "calibrated", "complete")}
    for k in KEYS:
        for s in ev.TRAININGS:
            for n, x in step_results(ev.read(f"estimates/puff_splatting_{k}_{s}")).items():
                V[n][k].append(x)
    return V


def versions(T):
    """Both versions of the wind search and the wind pose after joint refinement (Table S-V)."""
    rows = []
    for k in KEYS:
        for s in ev.TRAININGS:
            r = dict(record=k, training=s + 1)
            for name, file in (("first", "puff_splatting_first"), ("second", "puff_splatting")):
                d = ev.read(f"estimates/{file}_{k}_{s}")
                m = metrics.scores(T[k]["Q"], d["q"], d["p"], T[k]["ok"])
                r.update({f"{name} heading": np.degrees(d["pose"]["heading"]), f"{name} clock": d["pose"]["clock"], f"{name} AP": m["AP"],
                          f"{name} MAE": m["MAE"]})
            rows.append({**r, **{f"refined {n}": d["fit"][n] for n in ("heading", "clock", "gain")}})
    return rows


def releases(T):
    """Number of releases, mean rates and overlaps in the scored windows (Table S-XII)."""
    for k in KEYS:
        Q = T[k]["Q"][T[k]["ok"]]
        yield dict(record=k, windows=len(Q), active_share=(Q > 0).mean(), mean_rate=Q[Q > 0].mean(),
                   several_active=((Q > 0).sum(1) > 1).mean(), active_combinations=(Q > 0).sum())


def choice_and_detection(T, V):
    """Share of the windows with one active source with the right choice, and AUROC of the largest score (Table S-XVII)."""
    r = {}
    for k in KEYS:
        ok = T[k]["ok"]
        active = T[k]["Q"][ok] > 0
        one = active.sum(1) == 1
        p = [x[ok] for _, x in V[k]]
        r[f"right source {k}"] = np.mean([metrics.share_right_source(x[one], active[one].argmax(1)) for x in p])
        r[f"AUROC {k}"] = np.mean([metrics.auroc(x.max(1), active.any(1)) for x in p])
    return r


def several_active(T, V, k, draws):
    """Right order of active and inactive sources and complete sets in windows with two to four active sources (Table S-XVIII)."""
    active = T[k]["Q"] > 0
    n = active.sum(1)
    w = np.where(T[k]["ok"] & (n > 1) & (n < 5))[0]
    _, block = np.unique(w // 12, return_inverse=True)
    order, complete, samples = [], [], []
    for _, p in V[k]:
        c = np.array([metrics.ordered_pairs(p[i], active[i]) for i in w], float)
        order.append(c[:, 0].sum() / c[:, 1].sum())
        complete.append(np.mean([p[i][active[i]].min() > p[i][~active[i]].max() for i in w]))
        right, pairs = (draws[k] @ np.bincount(block, c[:, j]) for j in (0, 1))
        samples.append(right / pairs)
    return np.mean(order), np.mean(complete), np.mean(samples, 0)


def block_draws(T, k, samples=1000):
    n = (T[k]["Q"] > 0).sum(1)
    blocks = len(np.unique(np.where(T[k]["ok"] & (n > 1) & (n < 5))[0] // 12))
    d = np.random.default_rng(0).integers(0, blocks, (samples, blocks))
    return np.stack([np.bincount(x, minlength=blocks) for x in d]).astype(float)


def single_source_releases(T, k):
    """Releases of at least 30 minutes from a single source, with the scored windows that they cover by at least one half."""
    on, ok = T[k]["Qm"] > 0, T[k]["ok"]
    one = on.sum(0) == 1
    for j in range(len(on)):
        change = np.flatnonzero(np.diff(np.r_[0, on[j].astype(int), 0]))
        for a, b in zip(change[::2], change[1::2]):
            if b - a >= 30 and one[a:b].mean() >= 0.9:
                w = [i for i in range(a // W, (b - 1) // W + 1) if i < len(ok) and ok[i] and min(b, i * W + W) - max(a, i * W) >= 15]
                if w:
                    yield j, w


def right_release(T, V, k):
    R = list(single_source_releases(T, k))
    return np.mean([[metrics.share_right_source(p[w].mean(0)[None], np.array([j])) for j, w in R] for _, p in V[k]])


def ap_by_source(T, V, k, ok):
    return [np.mean([metrics.average_precision(T[k]["Q"][:, [j]], p[:, [j]], ok) for _, p in V[k]]) for j in range(5)]


def recorded_and_calibrated(T, V):
    """All methods with the renderer and both winds (Table S-XXIII). In the METEC weeks, the pad-specific models except for
    PatchTST are averaged over the second and the third training."""
    r = {}
    for k in KEYS:
        d = {w: ev.read(f"estimates/dispersion_{w}_{k}") for w in ("recorded", "calibrated")}
        for m in DISPERSION:
            r.setdefault(m, {}).update({f"{k} {w}": ev.mean_ap(T, k, [d[w][m][1]]) for w in d})
        for m in MODELS:
            trainings = (1, 2) if k in ("24", "22") and m != "PatchTST" else ev.TRAININGS
            for w, file in (("recorded", m), ("calibrated", f"{m}_calibrated")):
                r.setdefault(m, {})[f"{k} {w}"] = ev.mean_ap(T, k, [ev.read(f"estimates/{file}_{k}_{s}")[1] for s in trainings])
        for w in d:
            r.setdefault("Set network", {})[f"{k} {w}"] = ev.mean_ap(T, k, [p for _, p in V[w][k]])
    d = pd.DataFrame(r).T
    for w in ("recorded", "calibrated"):
        d[f"mean {w}"] = d[[f"{k} {w}" for k in KEYS]].mean(1)
    return d


def differences(B, name, keys=(*KEYS, None)):
    """Mean difference and interval for each record and for the mean of the records."""
    def values(d, k):
        return d[name] if k is None else d[k][name]
    return pd.DataFrame({m: {f"{k or 'mean'} {n}": values(d, k)[i] for k in keys for i, n in enumerate(("difference", "low", "high"))}
                         for m, d in B.items()}).T


if __name__ == "__main__":
    T, R = ev.metered(), ev.estimates()
    V, D = steps(), ev.table(T, R)
    methods = D.groupby(["method", "record"])["AP"].mean().groupby("method").mean().sort_values(ascending=False).index

    S = ev.table(T, V).groupby(["method", "record"])[["AP", "rate_error"]].mean().unstack()
    for score in ("AP", "rate_error"):
        d = S[score].loc[["recorded", "calibrated", "complete"], KEYS]
        d["mean"] = d.mean(1)
        write_table(f"table_4_steps_{score}", d)
    for a, b in (("calibrated", "recorded"), ("complete", "calibrated")):
        B = ev.bootstrap(T, {a: V[a], b: V[b]}, base=a)
        write_table(f"table_4_change_{b}_to_{a}", pd.concat({n: differences(B, n) for n in ("AP", "rate_error")}))
    write_table("table_S5_versions_of_the_search", versions(T), ["record", "training"])
    write_table("table_S12_releases", list(releases(T)), "record")

    B = ev.bootstrap(T, R)
    for score, table in (("AP", "table_S13_AP"), ("rate_error", "table_S14_rate_error")):
        g = D.groupby(["method", "record"])[score].agg(["mean", "std"]).unstack()
        d = g["mean"].loc[methods, KEYS]
        d["mean"] = d.mean(1)
        for k in KEYS:
            d[f"SD {k}"] = g["std"].loc[methods, k]
        names = ("difference", "low", "high", "p", "p_Holm")
        d = d.join(pd.DataFrame({m: dict(zip(names, x[score])) for m, x in B.items()}).T)
        if score == "AP":
            for other in ("AUROC", "F1"):
                d[other] = D.groupby(["method", "record"])[other].mean().groupby("method").mean()
        else:
            for k in ("24", "22"):                          # the factor from METEC 2022 is applied to METEC 2024 and vice versa
                d[f"scale from {'22' if k == '24' else '24'}"] = D[D.record == k].groupby("method")["scale"].mean()
        write_table(table, d)
    write_table("table_S15_difference_by_record", differences(B, "AP", KEYS).loc[methods[1:]])
    d = ev.table(T, R, scaled=False).groupby(["method", "record"])["rate_error"].mean().unstack().loc[methods, KEYS]
    d["mean"] = d.mean(1)
    write_table("table_S16_rate_error_without_scale", d)

    write_table("table_S17_choice_and_detection", pd.DataFrame({m: choice_and_detection(T, R[m]) for m in methods}).T)
    draws, rows = {k: block_draws(T, k) for k in ("24", "M")}, []
    for k in draws:
        base = several_active(T, R[OURS], k, draws)[2]
        for m in methods:
            order, complete, samples = several_active(T, R[m], k, draws)
            mean, low, high = ev.summary(base - samples)
            rows.append(dict(record=k, method=m, right_order=order, complete_set=complete, difference=mean, low=low, high=high))
    write_table("table_S18_several_active_sources", rows, ["record", "method"])
    write_table("table_S19_complete_releases", pd.DataFrame({m: {k: right_release(T, R[m], k) for k in METEC} for m in methods}).T)
    write_table("table_S23_recorded_and_calibrated_wind", recorded_and_calibrated(T, V))

    rows = [dict(method=m, record=k, **dict(zip(SOURCES, ap_by_source(T, R[m], k, T[k]["ok"])))) for m in (OURS, "Transformer", "Puff + Lasso", "MDLQ")
            for k in METEC]
    rows.append(dict(method=OURS, record="22, maximum only", **dict(zip(SOURCES, ap_by_source(T, R[OURS], "M", in_week_of_2022(T["M"]["t"]))))))
    write_table("table_S30_sources", rows, ["method", "record"])
