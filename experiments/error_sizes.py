"""Agreement between measured and rendered signals without release labels: Table S-X."""
import numpy as np

from puffsplat import dispersion_methods as dm
from puffsplat import virtual_pads as vp
from puffsplat.renderer import KGH, render_record
from puffsplat.sites import ginninderra, metec22, metec24
from puffsplat.virtual_pads import virtual_record

from .common import write_table


def statistics(P, limit=2.0):
    """Quartiles of the relative residual, the best correlation and the ratio of the peaks for windows with a reading above 2 ppm."""
    A, rows = render_record(P), []
    for _, a, y in dm.windows(P, A):
        if len(y) == 0 or y.max() < limit:
            continue
        fitted = a @ (dm.solve_nnls(a, y) / KGH)
        signal = np.arcsinh(y / 0.5)
        rows.append((((signal - np.arcsinh(fitted / 0.5)) ** 2).mean() / (signal ** 2).mean(), max(dm.correlation(a, y)),
                     y.max() / max(fitted.max(), 1e-3)))
    return len(rows), np.quantile(rows, [0.25, 0.5, 0.75], axis=0)


def row(name, windows, q):
    return dict(record=name, windows=windows, **{n: ", ".join(f"{v:.2f}" for v in q[:, i])
                                                 for i, n in enumerate(("relative residual", "best correlation", "ratio of peaks"))})


if __name__ == "__main__":
    week = metec22()
    rows = [row(P["name"], *statistics(P)) for P in (week, metec24(), ginninderra(1))]
    src, sen = week["S"].numpy().astype(float), week["R"][:, 0].numpy().astype(float)
    virtual = [statistics(virtual_record(np.random.default_rng(s), 1800, src, sen, rotate=False, p_on=0.15)) for s in range(4)]
    rows.append(row("Virtual records", sum(n for n, _ in virtual), np.mean([q for _, q in virtual], 0)))
    print("error sizes", vp.ERRORS)
    write_table("table_S10_error_sizes", rows, "record")
