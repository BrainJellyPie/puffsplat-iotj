"""Fig. 6. Operation over weeks."""

from .figlib import *

G = VALUES["fig6"]
F = Fig(2.65)
norm = PowerNorm(0.55, 0, 5)
nd = len(G["metered"])
d0, d1 = G["week"]
MS = ("Puff Splatting", "Transformer", "Puff + Lasso", "MDLQ")
# (a) total release rate in each half hour, metered and estimated
for x0, k, s, c in ((0.46, "metered", "Metered", NAVY), (1.85, "estimated", "Estimated", BRICK)):
    ax = F.ax(x0, 0.19, 1.3, 2.11)
    im = ax.imshow(G[k], cmap=GAS, norm=norm, aspect="auto", interpolation="nearest", extent=(0, 24, nd, 0))
    ax.set(xticks=[0, 6, 12, 18, 24], yticks=np.arange(0, nd, 7) + 0.5)
    ax.set_xticklabels(["0", "6", "12", "18", "24" if x0 > 1 else ""])
    ax.set_yticklabels(G["labels"] if x0 < 1 else [])
    ax.set_xlabel("Local hour")
    ax.set_xticks(range(25), minor=True)
    ax.set_yticks(range(nd + 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.25)
    ax.tick_params(which="minor", length=0)
    ax.plot([24.45, 24.45], [d0 + 0.75, d1 - 0.25], color=STONE, lw=1.8, clip_on=False, solid_capstyle="butt")
    ax.set(xlim=(0, 24), ylim=(nd, 0))
    [v.set_visible(True) or v.set_color("#C9C1AE") or v.set_linewidth(0.6) for v in ax.spines.values()]
    F.text(x0, 0.032, s, fontsize=8.4, fontweight="semibold", color=c)
cb = F.f.colorbar(im, cax=F.ax(3.25, 0.19, 0.07, 2.11))
cb.set_ticks([0, 1, 2, 3, 4, 5])
cb.set_ticklabels(["0", "1", "2", "3", "4", "≥5"])
cb.outline.set_linewidth(0.4)
cb.ax.tick_params(length=2, pad=1)
cb.ax.get_yticklabels()[-1].set_va("top")
cb.ax.get_yticklabels()[0].set_va("bottom")
F.text(3.23, 0.035, "kg/h", fontsize=7.8)


def curve(ax, x, y, m):
    c, ls, mk, lw = STYLE[m]
    ax.plot(
        x,
        y,
        color=c,
        ls=ls,
        lw=lw,
        marker=mk,
        ms=4.0 if m == MS[0] else 3.5,
        mec="white",
        mew=0.4,
        zorder=5 if m == MS[0] else 3,
    )


half = dict(yticks=[0, 0.5, 1], yticklabels=["0", "0.5", "1"])
# (b) detected share by release rate
ax = F.ax(4.1, 0.35, 1.27, 0.75)
for m in MS:
    curve(ax, range(5), G["detected"][m], m)
ax.set(xticks=range(5), ylim=(0, 1), xlim=(-0.25, 4.25), **half)
ax.set_xticklabels(["0.2", "0.4", "0.8", "1.6", ">1.6"])
ax.set_xlabel("Release rate up to (kg/h)")
ax.set_ylabel("Detected")
soft(ax)
# (c) heading of a section of days against the complete record
ax = F.ax(5.95, 0.35, 1.17, 0.75)
for k in ("M", "G1", "22", "24"):
    v = G["sections"]["M without week" if k == "M" else k]
    c, ls, mk = SITE[k][:3]
    ax.plot(
        v[:, 1],
        np.maximum(v[:, 3], 0.25),
        mk,
        color=c,
        ms=2.7 if k != "G1" else 3.0,
        mec="white",
        mew=0.2,
        alpha=0.7,
        ls="",
        zorder=3 + (k == "24"),
    )
for v in (25, 200):
    ax.axvline(v, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=2)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set(xlim=(6, 620), xticks=[10, 25, 100, 200, 500], ylim=(0.2, 220), yticks=[1, 10, 100])
ax.set_xticklabels(["10", "25", "", "200", ""])
ax.set_yticklabels(["1", "10", "100"])
ax.minorticks_off()
ax.set_xlabel("Clear windows")
ax.set_ylabel("Deviation (°)", labelpad=0)
soft(ax)
for x, k, n in ((5.74, "24", "2024"), (6.13, "22", "2022"), (6.52, "G1", "A"), (6.74, "M", "Month")):
    F.mark(x, 0.215, SITE[k][2], SITE[k][0], ms=3.8)
    F.text(x + 0.05, 0.165, n, fontsize=7.6)
# (d) observed share against predicted probability
ax = F.ax(4.1, 1.55, 1.27, 0.75)
ax.plot([0, 1], [0, 1], color=LINE, lw=0.8)
for m, v in G["reliability"].items():
    curve(ax, *v.T, m)
ax.set(xlim=(0, 1.02), ylim=(0, 1.02), xticks=[0, 0.5, 1], xticklabels=["0", "0.5", "1"], **half)
ax.set_xlabel("Predicted probability")
ax.set_ylabel("Observed share")
soft(ax)
# (e) average precision of each source in the month record
ax = F.ax(5.95, 1.55, 1.17, 0.75)
w = 0.8 / 3
for i, (m, v) in enumerate(G["source"].items()):
    ax.barh(
        -np.arange(5) - (i - 1) * w,
        v,
        height=w * 0.88,
        color=STYLE[m][0],
        lw=0,
        hatch=(None, "/////", None)[i],
        edgecolor="white",
        alpha=(1, 0.85, 0.8)[i],
    )
for j, v in enumerate(G["active"]):
    ax.plot([v, v], [-j - 0.43, -j + 0.43], color=INK, lw=1.1)
ax.set(yticks=[-j for j in range(5)], xlim=(0, 1), ylim=(-4.55, 0.55), xticks=[0, 0.5, 1], xticklabels=["0", "0.5", "1"])
ax.set_yticklabels(["WH W", "Sep W", "Tanks", "WH E", "Sep E"])
ax.tick_params(axis="y", length=0)
ax.set_xlabel("AP by source, month")
soft(ax, "x")
F.legend(
    [(dict(color=STYLE[m][0], ls=STYLE[m][1], marker=STYLE[m][2], ms=3.8, mec="white", mew=0.4, lw=STYLE[m][3]), m) for m in MS],
    3.64,
    0.045,
    ncol=4,
    columnspacing=0.8,
    handlelength=1.75,
)
F.letter(0.015, 0.03, "a")
F.letter(3.62, 0.2, "b")
F.letter(5.46, 0.2, "c")
F.letter(3.62, 1.36, "d")
F.letter(5.46, 1.39, "e")
save(F, "fig6_month")
