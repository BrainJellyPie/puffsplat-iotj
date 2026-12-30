"""Fig. 2. Field releases seen through the renderer. The three maps have the same scale in both directions."""

import warnings

from .figlib import *

# (a) to (c) rendered minute with the readings of the sensors
G = VALUES["fig2"]
F = Fig(2.8)
norm = LogNorm(0.1, 40)
TITLE = {"24": "METEC 2024", "22": "METEC 2022", "G1": "Ginninderra A"}
w0 = 1.66
h0 = w0 * 118 / 152
for n, k in enumerate(TITLE):
    d = G[k]
    lo, hi, C, y, has, S, R = (d[x] for x in ("low", "high", "C", "y", "valid", "S", "R"))
    x0 = 0.015 + n * (w0 + 0.035)
    ax = F.ax(x0, 0.19, w0, h0)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], C.shape[1]), np.linspace(lo[1], hi[1], C.shape[0]))
    ax.imshow(
        np.maximum(C, 0.001),
        extent=(lo[0], hi[0], lo[1], hi[1]),
        origin="lower",
        cmap=GAS,
        norm=norm,
        interpolation="bicubic",
        zorder=1,
        aspect="auto",
    )
    ax.contour(gx, gy, C, levels=[0.3, 1, 3, 10], colors="#7A3B2A", linewidths=0.4, alpha=0.65, zorder=2)
    for v in np.arange(-100, 101, 20):
        ax.axvline(v, color=SAND, lw=0.35, zorder=1.5)
        ax.axhline(v, color=SAND, lw=0.35, zorder=1.5)
    for j in range(len(R)):
        beam = np.ptp(R[j, :, 0]) > 1
        c = GAS(norm(max(y[j], 0.1)))
        if beam and has[j]:
            a, b = (R[j, 0, :2] - (R[j, 1, :2] - R[j, 0, :2]) / 2, R[j, -1, :2] + (R[j, 1, :2] - R[j, 0, :2]) / 2)
            ax.plot(*zip(a, b), color="#8C7F6A", lw=2.3, zorder=4)
            ax.plot(*zip(a, b), color=c, lw=1.6, zorder=4.1)
            ax.plot(*zip(a, b), "o", ms=1.9, color=INK, zorder=5)
        elif not beam:
            ax.scatter(
                *R[j, 0, :2],
                s=23,
                c=[c] if has[j] else "none",
                edgecolors=INK if has[j] else "#97917F",
                linewidths=0.8,
                linestyles="-" if has[j] else (0, (1.6, 1.1)),
                zorder=6
            )
    for j in range(len(S)):
        ax.plot(
            *S[j, :2],
            "s" if d["active"][j] else "X",
            ms=4.7 if d["active"][j] else 4.2,
            mfc=NAVY if d["active"][j] else "white",
            mec="white" if d["active"][j] else STONE,
            mew=0.6,
            zorder=7
        )
    r, v = (x / max(np.hypot(*x), 0.1) for x in (d["recorded"], d["wind"]))
    m = np.array([hi[0] - 15, hi[1] - 14])
    a = m - (r + v) * 6
    for u, L, col, lw, ls, ms, z in ((r, 25, STONE, 0.9, (0, (2.4, 1.3)), 6, 8), (v, 17.5, TEAL, 1.7, "-", 7.5, 9)):
        ax.annotate(
            "",
            a + u * L,
            a,
            arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, mutation_scale=ms, shrinkA=0, shrinkB=0, ls=ls),
            zorder=z,
        )
    x1, y1 = (lo[0] + 5, lo[1] + 7)
    if n == 0:
        ax.plot([x1, x1 + 20], [y1, y1], color=INK, lw=1.5, solid_capstyle="butt", zorder=9)
        ax.text(x1 + 23, y1, "20 m", fontsize=7.8, va="center", zorder=9, path_effects=halo(2.4))
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_xticks([])
    ax.set_yticks([])
    [s.set_visible(True) or s.set_color("#C9C1AE") or s.set_linewidth(0.6) for s in ax.spines.values()]
    F.letter(x0, 0.03, "abc"[n])
    F.text(x0 + 0.2, 0.032, TITLE[k], fontsize=8.4, fontweight="semibold")
cb = F.f.colorbar(matplotlib.cm.ScalarMappable(norm, GAS), cax=F.ax(5.13, 0.19, 0.07, h0))
cb.set_ticks([0.1, 1, 10])
cb.set_ticklabels(["0.1", "1", "10"])
cb.outline.set_linewidth(0.4)
cb.ax.minorticks_off()
cb.ax.tick_params(length=2, pad=1)
cb.ax.get_yticklabels()[0].set_va("bottom")
F.text(5.13, 0.035, "ppm", fontsize=7.8)
# (d) signals of one day at the three sensors with the largest mean reading
S = G["signals"]
day = 0
t = slice(day * 1440, (day + 1) * 1440)
y, c, m = (S["Y"][t], S["C"][t], S["M"][t])
k = np.argsort(-np.where(m, y, 0).mean(0))[:3]
f = lambda v: np.arcsinh(np.nanmean(np.where(v[1], v[0], np.nan).reshape(-1, 5), 1) / 0.5)
x = np.arange(288) / 12.0
warnings.simplefilter("ignore")  # gaps of five minutes without a reading
ax = F.ax(5.74, 0.19, 1.29, 1.16)
ticks = []
for r, i in enumerate(k):
    a, b = (f((y[:, i], m[:, i])), f((c[:, i], m[:, i])))
    u = np.nanmax(np.r_[a, b]) * 1.12
    z = -r * 1.0
    ax.fill_between(x, z, z + np.nan_to_num(a) / u, color=NAVY, alpha=0.22, lw=0)
    ax.plot(x, z + a / u, color=NAVY, lw=0.7)
    ax.plot(x, z + b / u, color=BRICK, lw=0.8, ls=(0, (4, 1)))
    ax.axhline(z, color=LINE, lw=0.5)
    v = max((q for q in (1, 2, 5, 10, 20, 50) if np.arcsinh(q / 0.5) / u < 0.8))
    ticks += [(z, "0"), (z + np.arcsinh(v / 0.5) / u, str(v))]
for h, s in ticks:
    ax.plot([-0.45, 0], [h, h], color=INK, lw=0.6, clip_on=False)
    ax.text(-0.75, h, s, fontsize=7.6, ha="right", va="center")
ax.set(xlim=(0, 24), ylim=(-2.02, 1.02), yticks=[], xticks=[0, 6, 12, 18, 24])
ax.spines["left"].set_visible(False)
ax.set_xticklabels(["0", "6", "12", "18", "24 h"])
ax.tick_params(axis="x", length=2, pad=1.5)
F.letter(5.45, 0.03, "d")
F.text(5.67, 0.032, "measured", fontsize=8.0, color=NAVY, fontweight="semibold")
F.text(6.29, 0.032, "rendered", fontsize=8.0, color=BRICK, fontweight="semibold")
F.text(6.9, 0.032, "ppm", fontsize=7.8)
# (e) week with metered rates above and estimated rates below the line
e = G["week"]
Q, q, p = (e["Q"], e["q"], e["p"])
H = 3.2
days = np.arange(len(Q) + 1) / 48.0
ax = F.ax(0.7, 1.655, 6.4, 0.81)
st = lambda x: np.r_[x, x[-1]]
for j in range(5):
    y0 = -2.05 * j
    ax.fill_between(days, y0, y0 + st(np.minimum(Q[:, j], H)) / H, step="post", color=NAVY, alpha=0.9, lw=0)
    ax.fill_between(days, y0, y0 - st(np.minimum(q[:, j] * (p[:, j] > 0.1), H)) / H, step="post", color=BRICK, alpha=0.9, lw=0)
    ax.axhline(y0, color=LINE, lw=0.5)
g = (e["hour"] < 7) | (e["hour"] >= 18)
c = np.flatnonzero(np.diff(np.r_[0, g.astype(int), 0]))
for a, b in zip(c[::2], c[1::2]):
    ax.axvspan(a / 48.0, b / 48.0, color="#F0ECE1", zorder=-1, lw=0)
ax.set_yticks([-2.05 * j for j in range(5)])
ax.set_yticklabels(e["names"], color=INK)
ax.tick_params(axis="y", length=0)
ax.set_xlim(0, days[-1])
ax.set_ylim(-9.2, 1.05)
ax.set_xticks(range(8))
ax.set_xlabel("Days since the start of the METEC 2024 record")
ax.spines["left"].set_visible(False)
F.letter(0.015, 1.52, "e")
F.text(0.7, 1.525, "↑ metered", color=NAVY, fontweight="semibold")
F.text(1.36, 1.525, "↓ estimated", color=BRICK, fontweight="semibold")
u = 0.81 / 10.25
F.f.add_artist(plt.Line2D([6.58 / WIDTH] * 2, [1 - 1.545 / F.h, 1 - (1.545 + u) / F.h], color=INK, lw=1.4))
F.text(6.63, 1.52, "3.2 kg/h", fontsize=7.8)
save(F, "fig2_scenes")
