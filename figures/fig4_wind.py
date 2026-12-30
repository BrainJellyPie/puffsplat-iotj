"""Fig. 4. Wind sensors checked by the gas, and wrong wind records and lost sensors."""

from .figlib import *

G = VALUES["fig4"]
F = Fig(2.67)
NAME = {"24": "METEC 2024", "22": "METEC 2022", "M": "Month", "G1": "Ginninderra A"}
# (a) explained share by heading
ax = F.ax(0.09, 0.36, 1.84, 1.84, projection="polar")
ax.set_theta_zero_location("N")
for k in ("24", "22", "G1"):
    c, ls = SITE[k][:2]
    d = G["heading"][k]["curve"]
    x = np.radians(np.arange(-180, 181, 5.0))
    y = np.r_[d, d[0]]
    y = 0.12 + 0.88 * (y - y.min()) / (y.max() - y.min())
    ax.fill(x, y, color=c, alpha=0.1, lw=0, zorder=3)
    ax.plot(x, y, color=c, lw=1.5, ls=ls, zorder=4)
ax.set_ylim(0, 1.02)
ax.set_yticks([0.33, 0.66, 1.0])
ax.set_yticklabels([])
ax.set_xticks(np.radians(np.arange(0, 360, 45)))
ax.set_xticklabels([])
ax.grid(color="#DDD8CC", lw=0.5)
ax.spines["polar"].set_color(LINE)
ax.spines["polar"].set_linewidth(0.7)
ax.set_facecolor(PAPER)
for a, r, s in (
    (0, 1.1, "0°"),
    (45, 1.16, "45°"),
    (135, 1.18, "135°"),
    (225, 1.18, "−135°"),
    (315, 1.17, "−45°"),
    (90, 0.85, "90°"),
    (180, 0.87, "180°"),
    (270, 0.83, "−90°"),
):
    ax.text(
        math.radians(a), r, s, fontsize=7.8, ha="center", va="center", zorder=8, path_effects=halo(2.0, PAPER) if r < 1 else None
    )
for a in range(0, 360, 15):
    ax.plot([math.radians(a)] * 2, [0.96, 1.02], color=STONE, lw=0.5, zorder=2)
F.legend(
    [(dict(color=SITE[k][0], ls=SITE[k][1], lw=1.6), NAME[k]) for k in ("24", "22", "G1")],
    0.03,
    2.37,
    ncol=2,
    columnspacing=1.0,
    handlelength=1.9,
)
F.letter(0.015, 0.03, "a")
F.text(0.215, 0.032, "Explained share by heading", fontsize=8.4, fontweight="semibold")
# (b) clock
ax = F.ax(2.42, 0.19, 1.32, 0.78)
for k in ("24", "22", "G1"):
    c, ls = SITE[k][:2]
    x, y = G["clock"][k]
    y = y - np.median(y)
    y = y / y.max()
    ax.fill_between(x, 0, y, color=c, alpha=0.1, lw=0)
    ax.plot(x, y, color=c, ls=ls, lw=1.1)
ax.set(xlim=(-40, 40), ylim=(-0.28, 1.08), xticks=[-40, -20, 0, 20, 40], yticks=[0, 1])
ax.set_xticklabels(["−40", "−20", "0", "20", "40"])
ax.set_xlabel("Clock offset (min)")
ax.set_ylabel("Scaled share", labelpad=1)
# (c) heading correction from the gas and geometric reference
ax = F.ax(4.5, 0.19, 0.98, 0.78)
rows = [
    ("22 E", "East", "22"),
    ("22 NW", "Northwest", "22"),
    ("22 SW", "Southwest", "22"),
    ("M without week", "Month", "M"),
    ("24", "2024", "24"),
    ("G1", "Ginn. A", "G1"),
    ("G2", "Ginn. B", "G2"),
]
for i, (k, s, z) in enumerate(rows):
    d = G["heading"][k]
    ax.plot(
        [d["interval"][0], min(d["interval"][1], 11.0)], [-i] * 2, color=SITE[z][0], lw=3.2, alpha=0.38, solid_capstyle="round"
    )
    if d["interval"][1] > 13:
        ax.plot(12.0, -i, ">", ms=4.0, color=SITE[z][0], mec="none", clip_on=False)
    ax.plot(d["best"], -i, SITE[z][2], ms=4.2, color=SITE[z][0], mec="white", mew=0.6)
    if k in G["reference"]:
        ax.plot(G["reference"][k], -i, "o", ms=5.6, mfc="none", mec=INK, mew=1.0, zorder=6)
ax.axvline(0, color=LINE, lw=0.7, ls=(0, (3, 2)))
ax.set(yticks=[-i for i in range(7)], ylim=(-6.55, 0.55), xlim=(-23.5, 13), xticks=[-20, -10, 0, 10])
ax.set_yticklabels([r[1] for r in rows], fontsize=7.5)
ax.set_xticklabels(["−20", "−10", "0", "10"])
ax.set_xlabel("Heading correction (°)")
ax.tick_params(axis="y", length=0)
soft(ax, "x")
# (d) wind sensor that turns within the week
ax = F.ax(6.04, 0.19, 1.09, 0.78)
x = range(4)
for m, c, ls, mk, mf, lw in (
    ("recorded", BRICK, (0, (2.2, 1.2)), "o", "white", 1.0),
    ("one_heading", NAVY, (0, (5, 1.4)), "s", NAVY, 1.1),
    ("daily", BRICK, "-", "o", BRICK, 1.9),
):
    ax.plot(
        x,
        G["turn"][m],
        color=c,
        ls=ls,
        marker=mk,
        ms=4.0,
        mfc=mf,
        mec=c if mf == "white" else "white",
        mew=0.8 if mf == "white" else 0.4,
        lw=lw,
        zorder=5 if lw > 1.5 else 4,
    )
ax.set(xticks=x, ylim=(0, 1), yticks=[0, 0.5, 1], xlim=(-0.2, 3.2))
ax.set_xticklabels(["0", "30", "90", "180"])
ax.set_yticklabels(["0", "0.5", "1"])
ax.set_xlabel("Turn (°)")
ax.set_ylabel("AP", labelpad=0)
soft(ax)
for y, m, c in ((0.31, "heading per week", NAVY), (0.14, "heading per day", BRICK)):
    ax.text(-0.1, y, m, fontsize=7.6, color=c, va="center", path_effects=halo(2.0))
# (e) to (g) wrong headings, wrong clocks and lost sensors
for a, xs, xl, x0, w, l in (
    ("heading", ["0", "10", "20", "30", "45", "60", "90", "135", "180"], "Heading error (°)", 2.42, 1.75, "e"),
    ("clock", ["0", "2", "5", "10", "20", "30"], "Clock error (min)", 4.43, 1.12, "f"),
    ("sensors", ["2", "3", "4", "5", "6", "8", "all"], "Sensors left", 5.83, 1.3, "g"),
):
    ax = F.ax(x0, 1.43, w, 0.62)
    for m, d in G["faults"].items():
        if a not in d:
            continue
        c, ls, mk, lw = STYLE[m]
        ax.plot(
            range(len(xs)),
            d[a],
            color=c,
            ls=ls,
            marker=mk,
            ms=4.2 if m == "Puff Splatting" else 3.6,
            mfc="white" if m[0] in "UC" else c,
            mec=c if m[0] in "UC" else "white",
            mew=0.8 if m[0] in "UC" else 0.4,
            lw=lw,
            zorder=5 if c == BRICK else 3,
        )
    ax.set(xticks=range(len(xs)), ylim=(0, 1), yticks=[0, 0.5, 1], xlim=(-0.3, len(xs) - 0.7))
    ax.set_xticklabels(xs, fontsize=7.7)
    ax.set_xlabel(xl)
    soft(ax)
    ax.set_yticklabels(["0", "0.5", "1"] if l == "e" else [])
    F.letter({"e": 2.12, "f": 4.26, "g": 5.66}[l], 1.3, l)
    if l == "e":
        ax.set_ylabel("AP", labelpad=1)
F.letter(2.12, 0.03, "b")
F.letter(3.84, 0.03, "c")
F.letter(5.62, 0.03, "d")
F.legend(
    [
        (
            dict(
                color=c,
                ls=ls,
                marker=mk,
                ms=3.8,
                mfc="white" if m[0] == "U" or m[0] == "C" else c,
                mec=c if m[0] == "U" or m[0] == "C" else "white",
                mew=0.8 if m[0] == "U" or m[0] == "C" else 0.4,
                lw=lw,
            ),
            m,
        )
        for m, (c, ls, mk, lw) in STYLE.items()
    ],
    2.13,
    2.395,
    ncol=3,
    columnspacing=0.6,
    handlelength=1.75,
    handletextpad=0.35,
    fontsize=7.7,
)
save(F, "fig4_wind")
