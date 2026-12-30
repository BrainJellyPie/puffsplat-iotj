"""Fig. 3. Comparison of 18 methods on five field records."""

from puffsplat.pad_networks import MODELS

from .figlib import *

G = VALUES["fig3"]
O = G["order"]
n = len(O)
F = Fig(2.77)
Y0, ROW = (0.425, 0.118)
HT = n * ROW
OURS = O[0]
kind = lambda m: 0 if m == OURS else 2 if m in MODELS else 1
COL, MK = ((BRICK, NAVY, PLUM), ("D", "o", "s"))
COLS = ["2024", "2022", "Month", "A", "B", "Mean"]


def heat(x, A, cmap, lo, hi):
    ax = F.ax(x, Y0, 1.78, HT)
    A = np.c_[A, A.mean(1)]
    for i in range(n):
        for j in range(6):
            v = A[i, j]
            u = j + 0.14 * (j == 5)
            c = cmap(np.clip((v - lo) / (hi - lo), 0, 1))
            ax.add_patch(Rectangle((u + 0.025, n - 1 - i + 0.05), 0.95, 0.9, fc=c, ec="none"))
            ax.text(u + 0.5, n - 0.54 - i, f"{v:.2f}", fontsize=7.6, ha="center", va="center", color=ink_on(c))
    ax.set_xlim(0, 6.15)
    ax.set_ylim(0, n)
    ax.axis("off")
    [
        ax.text(j + 0.5 + (-0.05, -0.07, 0.07, 0.04, 0, 0.14)[j], n + 0.05, s, fontsize=7.6, ha="center", va="bottom")
        for j, s in enumerate(COLS)
    ]
    for a, b, s in ((0.06, 2.94, "METEC"), (3.06, 4.94, "Ginninderra")):
        ax.plot([a, b], [n + 1.16] * 2, color=LINE, lw=0.6, clip_on=False)
        ax.text((a + b) / 2, n + 1.17, s, fontsize=7.7, ha="center", va="bottom", color=STONE)
    return ax


# (a) average precision, (b) relative rate error
a = heat(0.96, G["AP"], BLU, 0.1, 1.02)
heat(2.8, G["rate_error"], LSC.from_list("g2", GAS(np.linspace(0, 0.82, 50))), 0.45, 2.6)
for i, m in enumerate(O):
    a.text(-0.42, n - 0.54 - i, m, fontsize=7.7, ha="right", va="center", color=COL[kind(m)])
    a.plot(-0.2, n - 0.5 - i, MK[kind(m)], ms=3.2, color=COL[kind(m)], mec="none", clip_on=False)
F.letter(0.015, 0.03, "a")
F.text(0.215, 0.032, "Average precision (AP)", fontsize=8.4, fontweight="semibold")
F.letter(2.8, 0.03, "b")
F.text(3.0, 0.032, "Relative rate error", fontsize=8.4, fontweight="semibold")
F.letter(4.64, 0.03, "c")
F.text(4.83, 0.032, "AP gain", fontsize=8.4, fontweight="semibold")
for x, k, s in ((1.02, 0, "trained on virtual pads"), (2.44, 1, "dispersion"), (3.2, 2, "trained for the test pad")):
    F.mark(x, 2.685, MK[k], COL[k], 4.4)
    F.text(x + 0.07, 2.62, s, fontsize=7.8, color=COL[k])
# (c) paired gain in AP, same rows
ax = F.ax(4.66, Y0, 0.63, HT)
for i, m in enumerate(O):
    if m != OURS:
        d = G["gain"][m]
        ax.plot(d[1:3], [n - 0.5 - i] * 2, color=COL[kind(m)], lw=2.6, alpha=0.38, solid_capstyle="round")
        ax.plot(d[0], n - 0.5 - i, MK[kind(m)], ms=3.5, color=COL[kind(m)], mec="white", mew=0.4)
ax.set_xlim(0, 0.74)
ax.set_ylim(0, n)
ax.set_yticks([])
ax.spines["left"].set_color(LINE)
ax.set_xticks([0, 0.3, 0.6])
ax.set_xticklabels(["0", "0.3", "0.6"])
soft(ax, "x")
# (d) choice of the source in windows with one active source
ax = F.ax(5.77, 0.07, 1.35, 0.98)
V = G["choice"]
ms_ = (OURS, "Transformer", "Puff + Lasso", "MDLQ")
wd = 0.19
for i, m in enumerate(ms_):
    c = STYLE[m][0]
    ax.bar(
        np.arange(3) + (i - 1.5) * wd,
        V[m],
        wd * 0.92,
        color=c if i == 0 else matplotlib.colors.to_rgba(c, 0.62),
        hatch=("", "////", "....", "")[i],
        edgecolor="white",
        lw=0.3,
        zorder=3,
    )
ax.set(xlim=(-0.5, 2.5), ylim=(0, 1.42), xticks=range(3), yticks=[0, 0.5, 1], yticklabels=["0", "0.5", "1"])
ax.set_xticklabels(["2024", "2022", "Month"])
ax.tick_params(axis="x", length=0)
ax.set_ylabel("Right source", labelpad=2.4)
soft(ax)
for i, m in enumerate(ms_):
    ax.text(
        (-0.47, 2.56)[i % 2],
        1.335 - 0.16 * (i // 2),
        m,
        fontsize=7.6,
        va="center",
        ha=("left", "right")[i % 2],
        color=dark(STYLE[m][0]),
        zorder=6,
    )
# (e) release by release
ax = F.ax(5.77, 1.52, 1.35, 0.92)
ax.plot([0.03, 9], [0.03, 9], color=LINE, lw=0.7, zorder=1)
ax.fill_between([0.03, 9], [0.015, 4.5], [0.06, 18], color="#F0ECE1", lw=0, zorder=0)
for k in ("24", "22", "G1", "G2"):
    x = np.array([v[1:] for v in G["releases"] if v[0] == k])
    ax.plot(
        x[:, 0],
        np.clip(x[:, 1], 0.03, 9),
        SITE[k][2],
        ms=2.9,
        color=SITE[k][0],
        alpha=0.8,
        mec="white",
        mew=0.25,
        zorder=3,
        clip_on=False,
    )
ax.set(xscale="log", yscale="log", xlim=(0.03, 9), ylim=(0.03, 9), xticks=[0.1, 1], yticks=[0.1, 1])
ax.set_xticklabels(["0.1", "1"])
ax.set_yticklabels(["0.1", "1"])
ax.minorticks_off()
ax.set_xlabel("Metered (kg/h)", labelpad=0.5)
ax.set_ylabel("Estimated (kg/h)")
for x, k in zip((5.74, 6.17, 6.6, 6.86), ("24", "22", "G1", "G2")):
    F.mark(x, 1.43, SITE[k][2], SITE[k][0], 4.2)
    F.text(x + 0.055, 1.365, SITE[k][3], fontsize=7.7, color=dark(SITE[k][0]))
F.letter(5.42, 0.03, "d")
F.letter(5.42, 1.36, "e")
save(F, "fig3_compare")
