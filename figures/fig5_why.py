"""Fig. 5. Principle of the calibration and role of the parts."""

from .figlib import *

G = VALUES["fig5"]
F = Fig(2.55)
norm = LogNorm(0.1, 40)
lo, hi = (G["low"], G["high"])
w0 = 0.795
h0 = w0 * (hi[1] - lo[1]) / (hi[0] - lo[0])
hot = int(np.argmax(G["score"]))
# (a) one window under five winds
for h, a in enumerate(G["angles"]):
    x0 = 0.03 + h * (w0 + 0.022)
    ax = F.ax(x0, 0.19, w0, h0)
    ax.imshow(
        np.maximum(G["maps"][h], 0.001),
        extent=(lo[0], hi[0], lo[1], hi[1]),
        origin="lower",
        cmap=GAS,
        norm=norm,
        aspect="auto",
        interpolation="bicubic",
    )
    for r, y in zip(G["R"], G["reading"]):
        ax.scatter(*r[:2], s=15, c=[GAS(norm(max(y, 0.1)))], edgecolors=INK, linewidths=0.65, zorder=5)
    ax.plot(*G["S"][:2], "s", ms=4.0, mfc=NAVY, mec="white", mew=0.5, zorder=6)
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), xticks=[], yticks=[])
    [
        s.set_visible(True) or s.set_color(BRICK if h == hot else "#C9C1AE") or s.set_linewidth(1.3 if h == hot else 0.6)
        for s in ax.spines.values()
    ]
    if h == 0:
        ax.plot([lo[0] + 70, lo[0] + 90], [lo[1] + 64] * 2, color=INK, lw=1.4, solid_capstyle="butt")
        ax.text(lo[0] + 93, lo[1] + 64, "20 m", fontsize=7.7, va="center", path_effects=halo(2.0), zorder=8)
    F.text(x0 + w0 / 2 + 0.06 * (h == 0), 0.035, f"{a:+.0f}°".replace("-", "−") if a else "0°", ha="center", color=INK)
    ax = F.ax(x0 + 0.02, 0.98, w0 - 0.04, 1.24)
    xx = np.arange(30)
    for r, s in enumerate(G["series"]):
        o = np.arcsinh(s["y"] / 0.5)
        m = np.arcsinh(s["unit"][:, h] / 0.5)
        m = m * (o @ m) / max(m @ m, 1e-06) if m.max() > 0.05 else m * 0
        k = 1.0 / max(o.max(), 1e-06)
        b = -r * 1.5
        ax.fill_between(xx, b, b + o * k, color=NAVY, alpha=0.2, lw=0)
        ax.plot(xx, b + o * k, color=NAVY, lw=0.8)
        ax.plot(xx, b + np.minimum(m * k, 1.3), color=BRICK, lw=1.1, ls=(0, (4, 1)))
        ax.text(29.4, b + 1.33, num(s["match"][h]), fontsize=7.7, ha="right", va="center", color=BRICK, path_effects=halo())
        ax.axhline(b, color=LINE, lw=0.5)
    ax.set(xlim=(0, 29), ylim=(-1.53, 1.49), yticks=[], xticks=[0, 10, 20])
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
F.text(2.06, 2.385, "Minute of the window", ha="center")
F.letter(0.015, 0.03, "a")
for x, c, ls, lw, s in (
    (0.03, NAVY, "-", 1.0, "measured"),
    (0.8, BRICK, (0, (4, 1)), 1.2, "rendered, with the correlation of the two"),
):
    F.f.add_artist(plt.Line2D([x / WIDTH, (x + 0.17) / WIDTH], [1 - 0.915 / F.h] * 2, color=c, ls=ls, lw=lw))
    F.text(x + 0.21, 0.85, s, fontsize=7.8, color=c)
# (b) set network after one change
R = G["parts"]
ax = F.ax(5.1, 0.19, 0.78, 0.7)
for r, (s, v) in enumerate(R):
    c = BRICK if r == 0 else NAVY
    ax.plot([R[0][1], v], [-r, -r], color=c, lw=1.3, alpha=0.5)
    ax.plot(v, -r, "D" if r == 0 else "o", ms=4.2 if r == 0 else 4.6, color=c, mec="white", mew=0.5)
ax.axvline(R[0][1], color=BRICK, lw=0.7, ls=(0, (3, 2)))
ax.set(yticks=[-r for r in range(len(R))], ylim=(-len(R) + 0.4, 0.6), xlim=(0.675, 0.825), xticks=[0.7, 0.75, 0.8])
ax.set_yticklabels([s for s, _ in R])
ax.tick_params(axis="y", length=0)
soft(ax, "x")
ax.set_xlabel("AP")
# (c) relative rate error of each record after each step
ax = F.ax(6.42, 0.19, 0.71, 0.7)
for n, mk, c, ms in (("recorded", "o", "white", 3.7), ("calibrated", "D", NAVY, 3.7), ("complete", "s", BRICK, 3.9)):
    ax.plot(
        G["steps"][n],
        -np.arange(5),
        mk,
        color=c,
        ms=ms,
        mec=NAVY if c == "white" else "white",
        mew=0.9 if c == "white" else 0.4,
        zorder=4 + (c == BRICK),
        ls="",
    )
for r in range(5):
    v = [G["steps"][n][r] for n in G["steps"]]
    ax.plot([min(v), max(v)], [-r, -r], color=NAVY, lw=1.2, alpha=0.45, zorder=3)
ax.set(yticks=-np.arange(5), ylim=(-4.55, 0.55), xlim=(0.4, 1.42), xticks=[0.5, 1.0])
ax.set_yticklabels(["2024", "2022", "Month", "A", "B"])
ax.tick_params(axis="y", length=0)
soft(ax, "x")
ax.set_xlabel("Relative rate error", loc="right")
# (d) recorded and calibrated wind for other methods
D = G["wind"]
ax = F.ax(5.1, 1.27, 2.02, 0.95)
for r, (m, a, b) in enumerate(D):
    c = BRICK if r == 0 else NAVY
    ax.plot([a, b], [-r, -r], color=c, lw=1.3, alpha=0.6, zorder=3)
    ax.plot(b, -r, "D", ms=4.0, color=c, mec="white", mew=0.5, zorder=4)
    ax.plot(a, -r, "o", ms=3.9, mfc="white", mec=c, mew=1.0, zorder=5)
ax.set(xlim=(0.38, 0.83), xticks=[0.4, 0.5, 0.6, 0.7, 0.8], yticks=[-r for r in range(len(D))], ylim=(-len(D) + 0.45, 0.55))
ax.set_yticklabels([d[0] for d in D])
ax.get_yticklabels()[0].set_color(BRICK)
ax.tick_params(axis="y", length=0)
soft(ax, "x")
ax.set_xlabel("AP")
for y, m, s in (
    (-4.6, dict(marker="o", mfc="white", mec=NAVY, mew=1.0, ms=3.9), "recorded wind"),
    (-5.9, dict(marker="D", color=NAVY, mec="white", mew=0.5, ms=4.0), "calibrated wind"),
):
    ax.plot(0.569, y, **m)
    ax.text(0.582, y - 0.04, s, fontsize=7.8, va="center", path_effects=halo(2.4))
F.letter(4.2, 0.03, "b")
F.letter(6.03, 0.03, "c")
F.letter(4.2, 1.12, "d")
save(F, "fig5_why")
