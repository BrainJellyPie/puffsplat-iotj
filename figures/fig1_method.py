"""Fig. 1. Overview of the method. All curves and plumes come from virtual pads."""

from matplotlib.transforms import Affine2D

from .figlib import *

W_, H_ = (716, 267)
Y1, H1, Y2, H2 = (135.5, 129, 2.5, 120)
fig = plt.figure(figsize=(W_ / 100, H_ / 100))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W_)
ax.set_ylim(0, H_)
ax.axis("off")
T = lambda x, y, s, fs=7.5, c=INK, **k: ax.text(
    x, y, s, fontsize=fs, color=dark(c), **{**dict(ha="center", va="center", zorder=30), **k}
)
FILL = {NAVY: "#EAF0F6", TEAL: "#E7F0F1", PLUM: "#F3EDF2", OCHRE: "#FAF3E2", SAGE: "#E9F2EA", BRICK: "#FAECE8", INK: "#F2F1ED"}


def panel(x, y, w, h, ec, n, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=6", fc=FILL[ec], ec="none", zorder=1))
    ax.add_patch(Circle((x + 10, y + h - 9.4), 6.3, fc=dark(ec), ec="none", zorder=5))
    ax.text(x + 10, y + h - 9.8, str(n), fontsize=7.8, color="white", ha="center", va="center", fontweight="bold", zorder=30)
    T(x + 19.5, y + h - 9.8, title, 8.4, ec, ha="left", fontweight="semibold")


def arrow(p, q, c=INK, lw=1.1, rad=0.0, st="-|>", ls="-", z=20, ms=7, sh=1):
    ax.add_patch(
        FancyArrowPatch(
            p,
            q,
            arrowstyle=st,
            mutation_scale=ms,
            color=c,
            lw=lw,
            linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=sh,
            shrinkB=sh,
            zorder=z,
        )
    )


def elbow(pts, c=INK, lw=1.2, ls="-", r=5, z=19):
    """polyline with rounded corners that ends in an arrow head"""
    P = np.array(pts, float)
    v = [P[0]]
    k = [Path.MOVETO]
    for i in range(1, len(P) - 1):
        a, b = (P[i - 1] - P[i], P[i + 1] - P[i])
        v += [P[i] + a / np.hypot(*a) * r, P[i], P[i] + b / np.hypot(*b) * r]
        k += [Path.LINETO, Path.CURVE3, Path.CURVE3]
    d = P[-1] - P[-2]
    v.append(P[-1] - d / np.hypot(*d) * 1.5)
    k.append(Path.LINETO)
    ax.add_patch(PathPatch(Path(v, k), fc="none", ec=c, lw=lw, ls=ls, zorder=z, capstyle="round"))
    e = P[-1] - d / np.hypot(*d) * 6
    ax.add_patch(
        FancyArrowPatch(e, P[-1], arrowstyle="-|>", mutation_scale=7.5, color=c, lw=0, shrinkA=0, shrinkB=0, zorder=z + 1)
    )


def chip(x, y, s, c, w, h=11.5, fs=7.7):
    ax.add_patch(
        FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=4", fc="white", ec="none", zorder=12)
    )
    T(x, y + 1.5, s, fs, c, va="center_baseline")


# virtual pad that all drawings share
G = VALUES["fig1"]
src, sen, az = (G["src"], G["sen"], G["az"])
ny, nx = G["unit"][0].shape[1:]


def tint(C, cols, k=6.0, gain=1.0):
    rgb = np.ones((ny, nx, 3))
    a = 1 - np.exp(-gain * C / k)
    for j in range(len(C)):
        rgb = rgb * (1 - a[j][..., None]) + np.array(to_rgb(cols[j])) * a[j][..., None]
    al = 1 - np.prod(1 - a, 0)
    return np.dstack([rgb, np.clip(al * 1.6, 0, 1)])


def sheet(x, y, w, h, img, shx=0.32, z=6, fc="#FFFDF8", ec=NAVY, lw=0.7, **k):
    """picture drawn on a sheared sheet with lower left corner x, y"""
    tr = Affine2D().scale(w, h).skew(0, 0) + Affine2D(np.array([[1, shx, x], [0, 1, y], [0, 0, 1.0]])) + ax.transData
    ax.add_patch(
        Polygon([[x, y], [x + w, y], [x + w + shx * h, y + h], [x + shx * h, y + h]], closed=True, fc=fc, ec=ec, lw=lw, zorder=z)
    )
    im = ax.imshow(
        img, extent=(0, 1, 0, 1), origin="lower", transform=tr, zorder=z + 0.1, aspect="auto", interpolation="bilinear", **k
    )
    im.set_clip_path(
        Polygon([[x, y], [x + w, y], [x + w + shx * h, y + h], [x + shx * h, y + h]], closed=True, transform=ax.transData)
    )
    return im


def place(p, x, y, w, h, shx=0.32):
    u, v = ((p[0] + 58) / 116, (p[1] + 43) / 86)
    return (x + u * w + shx * v * h, y + v * h)


C0 = G["unit"][0]
q = np.array([0, 1.1, 0, 0.9, 0])
_r = np.random.default_rng(11)
sig = np.stack(
    [
        sum(
            (
                h * np.exp(-0.5 * ((np.linspace(0, 1, 160) - c) / w) ** 2)
                for c, w, h in zip(_r.uniform(0.04, 0.96, 11), _r.uniform(0.006, 0.035, 11), _r.uniform(0.25, 1.0, 11))
            )
        )
        for _ in range(4)
    ],
    1,
)
sig = sig / sig.max(0)


def barbs(x0, x1, y, L=9.5, n=12, c=TEAL):
    for i, x in enumerate(np.linspace(x0, x1, n)):
        a = az[i * 5 % 60]
        arrow(
            (x - L / 2 * math.cos(a), y - L / 2 * math.sin(a)),
            (x + L / 2 * math.cos(a), y + L / 2 * math.sin(a)),
            c,
            0.8,
            ms=4.6,
            sh=0,
            z=11,
        )


# panel 1, record of the pad
panel(3, Y1, 152, H1, NAVY, 1, "Pad record")
px, py, pw, ph = (9, Y1 + 37.5, 106, 69)


def wellhead(x, y, c, s=1.0):
    ax.plot([x, x], [y, y + 11 * s], color=c, lw=1.8 * s**0.5, zorder=9)
    [ax.plot([x - w * s, x + w * s], [y + h * s] * 2, color=c, lw=1.3 * s**0.5, zorder=9) for w, h in ((3.4, 4), (2.6, 7.5))]
    ax.add_patch(Circle((x, y + 11.5 * s), 1.5 * s, fc="white", ec=c, lw=0.9, zorder=9))


def separator(x, y, c, s=1.0):
    ax.add_patch(
        FancyBboxPatch(
            (x - 7 * s, y + 2 * s),
            14 * s,
            6 * s,
            boxstyle=f"round,pad=0,rounding_size={3 * s}",
            fc="white",
            ec=c,
            lw=1.1,
            zorder=9,
        )
    )
    [ax.plot([x + d * s] * 2, [y, y + 2 * s], color=c, lw=1.1, zorder=9) for d in (-4, 4)]


def tank(x, y, c, s=1.0):
    ax.add_patch(Rectangle((x - 5 * s, y), 10 * s, 11 * s, fc="white", ec=c, lw=1.1, zorder=9))
    ax.add_patch(Ellipse((x, y + 11 * s), 10 * s, 3.4 * s, fc="white", ec=c, lw=1.1, zorder=9.1))


def node(x, y, c, s=1.0):
    ax.plot([x, x], [y, y + 8 * s], color=INK, lw=0.8, zorder=10)
    ax.add_patch(
        FancyBboxPatch(
            (x - 2.6 * s, y + 7.5 * s),
            5.2 * s,
            5.2 * s,
            boxstyle="round,pad=0,rounding_size=1.2",
            fc=c,
            ec=INK,
            lw=0.7,
            zorder=10.1,
        )
    )


sheet(px, py, pw, ph, tint(C0 * q[:, None, None], [RUST] * 5, 5.0, 1.3), fc="#F4EEDF", ec="#B8AE95", lw=0.6)
for u in np.linspace(0.125, 0.875, 7):
    a, b = ((px + u * pw, py), (px + u * pw + 0.32 * ph, py + ph))
    ax.plot(*zip(a, b), color="#E2DAC6", lw=0.4, zorder=6.05)
for v in np.linspace(0.2, 0.8, 4):
    ax.plot([px + 0.32 * v * ph, px + pw + 0.32 * v * ph], [py + v * ph] * 2, color="#E2DAC6", lw=0.4, zorder=6.05)
for j, f in enumerate((wellhead, separator, tank, separator, wellhead)):
    f(*np.array(place(src[j], px, py, pw, ph)) + [6.5 * (j == 4), -3.0 * (j == 4)], SRC5[j])
SC = [0.75, 0.5, 0.3, 0.06, 0.06, 0.06, 0.15, 0.06]
near = int(np.argmin(np.hypot(*(np.array(sen) - src[4])[:, :2].T)))
for k in range(8):
    node(*np.array(place(sen[k], px, py, pw, ph)) + [6.0 * (k == near), -4.0 * (k == near)], GAS(SC[k]))
ax_, ay_ = (137, Y1 + 45)
ax.plot([ax_, ax_], [ay_, ay_ + 23], color=INK, lw=1.0, zorder=11)
arrow((ax_ - 9, ay_ + 22), (ax_ + 12, ay_ + 29), TEAL, 1.6, ms=8, sh=0)
ax.add_patch(Circle((ax_, ay_ + 25), 2, fc="white", ec=INK, lw=0.8, zorder=22))
for i in range(3):
    y0 = Y1 + 28.5 - i * 8.6
    xs = np.linspace(24, 124, 160)
    ax.fill_between(xs, y0, y0 + sig[:, i] * 7.8, color=RUST, alpha=0.3, lw=0, zorder=8)
    ax.plot(xs, y0 + sig[:, i] * 7.8, color=RUST, lw=0.7, zorder=9)
    ax.plot([24, 124], [y0] * 2, color="#C9C2B2", lw=0.4, zorder=7)
    node(15, y0 - 2, GAS(SC[i]), 0.62)
T(138, Y1 + 21, "gas", 7.8, RUST)
T(138, Y1 + 5.8, "wind", 7.8, TEAL)
barbs(16, 116, Y1 + 5.6, 8.6, 13)
# panel 3, wind sweep
panel(166, Y1, 160, H1, TEAL, 3, "Wind sweep")
A5 = [-30, -15, 0, 15, 30]
TL = []
for i, a in enumerate(A5):
    x, y = (170.5 + i * 18.2, Y1 + 62 - i * 14.4)
    hot = a == 0
    col = BRICK if hot else TEAL
    TL.append((x, y))
    sheet(x, y, 59, 44.7, tint(G["unit"][a], SRC5, 7.0, 1.5), z=6 + i, ec=col, lw=1.2 if hot else 0.7)
    for s in sen:
        ax.plot(*place(s, x, y, 59, 44.7), "o", ms=1.8, mfc="white", mec=INK, mew=0.45, zorder=6.5 + i)
    ang = math.radians(28 + a)
    lx_, ly_ = [(258, Y1 + 101.5), (276, Y1 + 87), (294, Y1 + 72.5), (207.5, Y1 + 23.5), (225.5, Y1 + 9.5)][i]
    arrow(
        (lx_ - 5 * math.cos(ang), ly_ - 5 * math.sin(ang)),
        (lx_ + 6 * math.cos(ang), ly_ + 6 * math.sin(ang)),
        col,
        1.0,
        ms=5.5,
        sh=0,
        z=14 + i,
    )
    T(
        lx_ + (9 if i < 3 else -9),
        ly_ - 0.4,
        f"{a:+d}°".replace("-", "−") if a else "0°",
        7.8,
        col,
        ha="left" if i < 3 else "right",
        zorder=14 + i,
    )
# panel 4, set network
panel(337, Y1, 214, H1, PLUM, 4, "Set network")
R = np.random.default_rng(3)
nk = 7
cs = 5.2
for j in range(5):
    x, y = (343 + j * 8.8, Y1 + 71 - j * 16.2)
    g = np.zeros((nk, 5))
    g += R.random((nk, 5)) * 0.25
    if j in (1, 3):
        g += np.outer(
            np.exp(-0.5 * ((np.arange(nk) - 2 - (j == 3)) / 1.0) ** 2), np.exp(-0.5 * ((np.arange(5) - 2.4) / 0.9) ** 2)
        )
    cm = LSC.from_list("c", ["#FFFDF8", SRC5[j]])
    ax.add_patch(Rectangle((x - 1.4, y - 1.4), 5 * cs + 2.8, nk * cs + 2.8, fc="white", ec=SRC5[j], lw=0.9, zorder=6 + j))
    for a in range(nk):
        for b in range(5):
            ax.add_patch(
                Rectangle(
                    (x + b * cs + 0.3, y + a * cs + 0.3),
                    cs - 0.6,
                    cs - 0.6,
                    fc=cm(min(g[a, b], 1) * 0.9 + 0.04),
                    ec="none",
                    zorder=6.3 + j,
                )
            )
gx0, gy0 = (419, Y1 + 50.5)
M_ = R.random((5, nk)) * 0.35
M_[1] += np.array([0.1, 0.5, 0.6, 0.3, 0.05, 0, 0])
M_[3] += np.array([0, 0.1, 0.3, 0.6, 0.5, 0.1, 0])
for j in range(5):
    cm = LSC.from_list("c", ["#FFFDF8", SRC5[j]])
    for k in range(nk):
        ax.add_patch(
            FancyBboxPatch(
                (gx0 + k * 9 + 0.6, gy0 + (4 - j) * 10.5 + 0.6),
                7.8,
                9.3,
                boxstyle="round,pad=0,rounding_size=1.6",
                fc=cm(min(M_[j, k], 1) * 0.85 + 0.1),
                ec="none",
                zorder=8,
            )
        )
    arrow(
        (343 + j * 8.8 + 5 * cs + 2, Y1 + 71 - j * 16.2 + 28),
        (gx0 - 0.5, gy0 + (4 - j) * 10.5 + 5.2),
        SRC5[j],
        0.9,
        rad=-0.12 + 0.05 * j,
        ms=5,
        sh=0,
        z=5.9 if j < 4 else 12,
    )
arrow((gx0, gy0 + 56), (gx0 + 63, gy0 + 56), PLUM, 0.9, st="<|-|>", ms=5.5, sh=0)
arrow((gx0 + 67.6, gy0), (gx0 + 67.6, gy0 + 52.5), PLUM, 0.9, st="<|-|>", ms=5.5, sh=0)
tx = 503
for j in range(5):
    y = gy0 + (4 - j) * 10.5 + 5.2
    for k in range(nk):
        w = M_[j, k]
        v = np.array([[gx0 + k * 9 + 4.4, y], [gx0 + 60, y + (k - 3) * 1.7], [tx - 6, y]])
        ax.add_patch(
            PathPatch(Path(v, [1, 3, 3]), fc="none", ec=SRC5[j], lw=0.35 + 1.2 * w, alpha=0.25 + 0.55 * min(w, 1), zorder=7)
        )
    ax.add_patch(Circle((tx, y), 4.5, fc=LSC.from_list("c", ["#FFFFFF", SRC5[j]])(0.35), ec=SRC5[j], lw=1.1, zorder=9))
T(tx + 26.5, gy0 + 26, "sources", 7.6, STONE)
T(gx0 + 66, gy0 + 58, "instruments", 7.6, STONE, ha="left")
wx, wy = (420, Y1 + 7)
for i in range(6):
    x = wx + i * 17.4
    for j in range(5):
        ax.add_patch(
            Rectangle(
                (x, wy + (4 - j) * 5.2),
                9.8,
                4.8,
                fc=LSC.from_list("c", ["#FFFFFF", SRC5[j]])(0.2 + 0.6 * (j in (1, 3) and 1 < i < 5)),
                ec="none",
                zorder=8,
            )
        )
    if i < 5:
        arrow((x + 10, wy + 18), (x + 17.2, wy + 18), PLUM, 0.8, ms=4.4, sh=0)
        arrow((x + 17.2, wy + 7.6), (x + 10, wy + 7.6), PLUM, 0.8, ms=4.4, sh=0)
elbow([(tx, gy0 - 0.2), (tx, gy0 - 7.5), (wx + 53, gy0 - 7.5), (wx + 53, wy + 27)], PLUM, 0.9, r=3)
T(wx + 104, wy + 13, "time", 7.8, STONE, ha="left")
# panel 5, proposal and fusion
panel(562, Y1, 151, H1, OCHRE, 5, "Proposal and fusion")
xs = np.linspace(0, 1, 120)
FY = Y1 + 57
PI = [0.05, 0.95, 0.12, 0.9, 0.07]
MU = [0.4, 0.62, 0.45, 0.5, 0.4]
SG = [0.16, 0.07, 0.16, 0.09, 0.16]
YP = [Y1 + 91 - j * 18.6 for j in range(5)]
for j in range(5):
    y = YP[j]
    ax.add_patch(Circle((576, y + 5), 6.4, fc="white", ec=SRC5[j], lw=0.8, zorder=8))
    ax.add_patch(Wedge((576, y + 5), 6.4, 90 - 360 * PI[j], 90, fc=SRC5[j], alpha=0.75, ec="none", zorder=9))
    d = np.exp(-0.5 * ((xs - MU[j]) / SG[j]) ** 2) / SG[j] * PI[j]
    d = d / 14.5 * 16.2
    ax.plot([588, 660], [y] * 2, color="#CFC7B4", lw=0.5, zorder=7)
    ax.fill_between(588 + xs * 72, y, y + d, color=SRC5[j], alpha=0.35, lw=0, zorder=8)
    ax.plot(588 + xs * 72, y + d, color=SRC5[j], lw=0.9, zorder=9)
    if j in (1, 3):
        d2 = np.exp(-0.5 * ((xs - MU[j] + 0.1) / SG[j]) ** 2) / SG[j] / 14.5 * 13
        ax.plot(588 + xs * 72, y + d2, color=INK, lw=0.8, ls=(0, (2.5, 1.5)), zorder=9)
T(576, Y1 + 6, "on", 7.8, STONE)
T(624, Y1 + 6, "release rate", 7.8, STONE)
ax.add_patch(Circle((691, FY), 11.5, fc="white", ec=OCHRE, lw=1.2, zorder=9))
[
    ax.plot([691 - 4, 691 + 4], [FY - 4 * k_, FY + 4 * k_], color=OCHRE, lw=1.8, solid_capstyle="round", zorder=12)
    for k_ in (-1, 1)
]
for j in (0, 1, 2, 3, 4):
    arrow(
        (663, YP[j] + 5),
        (691 - 13 * math.cos((YP[j] + 5 - FY) / 60), FY + 13 * math.sin((YP[j] + 5 - FY) / 60)),
        SRC5[j],
        1.1 if j in (1, 3) else 0.6,
        rad=(YP[j] + 5 - FY) / 400,
        ms=5,
        sh=0,
    )
# panel V, virtual pads
panel(3, Y2, 152, H2, SAGE, "V", "Virtual pads")
lay = [(d["src"], d["sen"]) for d in G["pads"]]
for i, (s, k) in enumerate(lay):
    x, y = (7.5 + i * 46, Y2 + 59.5)
    L, c = (G["pads"][i]["L"], G["pads"][i]["C"])
    sheet(
        x,
        y,
        43,
        40,
        tint(c * np.array([1, 0, 1, 0, 1, 0])[: len(s), None, None], [SAGE] * 6, 5.0, 1.6),
        shx=0.2,
        ec=SAGE,
        z=6 + i,
    )
    f = lambda p: (x + (p[0] / L / 2 + 0.5) * 43 + 0.2 * (p[1] / L / 2 + 0.5) * 40, y + (p[1] / L / 2 + 0.5) * 40)
    for p in k:
        ax.plot(*f(p), "o", ms=2.0, mfc="white", mec=INK, mew=0.45, zorder=9 + i)
    for p in s:
        ax.plot(*f(p), "s", ms=2.5, mfc=SAGE, mec="white", mew=0.3, zorder=9 + i)
for i, (s, w) in enumerate((("turn", 24), ("wind", 27), ("width", 27), ("gain", 22), ("gaps", 23))):
    chip([18.5, 48, 80, 109, 136][i], Y2 + 48.5, s, SAGE, w)
e, e2 = (G["recorded"], G["true"])
xs2 = np.linspace(12, 148, 120)
ax.plot(xs2, Y2 + 17 + e * 4.8, color=TEAL, lw=1.1, zorder=8)
ax.plot(xs2, Y2 + 17 + e2 * 4.8, color=RUST, lw=0.7, zorder=8, alpha=0.9)
T(10, Y2 + 35.6, "true wind", 7.7, RUST, ha="left")
T(149, Y2 + 35.6, "recorded wind", 7.7, TEAL, ha="right")
# panel 2, wind pose
panel(166, Y2, 160, H2, NAVY, 2, "Wind pose from the gas")
ox, oy, r0 = (216, Y2 + 50, 35)
for r in (0.5, 1.0):
    ax.add_patch(
        Circle((ox, oy), r0 * r, fc="white" if r == 1.0 else "none", ec="#B9C6D3", lw=0.6, zorder=5 if r == 1.0 else 5.5)
    )
for a in range(0, 360, 15):
    u, v = (math.cos(math.radians(a)), math.sin(math.radians(a)))
    k = 0.92 if a % 45 == 0 else 0.96
    ax.plot([ox + r0 * k * u, ox + r0 * u], [oy + r0 * k * v, oy + r0 * v], color=NAVY, lw=0.7, zorder=6)
for s, a in (("N", 90), ("E", 0), ("S", 270), ("W", 180)):
    T(ox + (r0 + 6) * math.cos(math.radians(a)), oy + (r0 + 5.6) * math.sin(math.radians(a)), s, 7.7, NAVY)
an = np.radians(np.arange(0, 361, 3))
pk = math.radians(62)
rr = 0.34 + 0.56 * np.exp((np.cos(an - pk) - 1) * 9) + 0.05 * np.sin(3 * an) + 0.04 * np.cos(5 * an + 1)
ax.fill(ox + r0 * rr * np.cos(an), oy + r0 * rr * np.sin(an), color=NAVY, alpha=0.16, lw=0, zorder=6)
ax.plot(ox + r0 * rr * np.cos(an), oy + r0 * rr * np.sin(an), color=NAVY, lw=1.1, zorder=7)
mv = math.radians(108)
arrow((ox, oy), (ox + r0 * 0.98 * math.cos(mv), oy + r0 * 0.98 * math.sin(mv)), STONE, 1.3, ls=(0, (3, 1.6)), sh=0, z=8)
arrow((ox, oy), (ox + r0 * 0.98 * math.cos(pk), oy + r0 * 0.98 * math.sin(pk)), BRICK, 1.8, sh=0, z=9)
av = np.radians(np.linspace(66, 104, 20))
ax.plot(ox + 18.5 * np.cos(av), oy + 18.5 * np.sin(av), color=BRICK, lw=0.9, zorder=9)
T(ox - 1.2, oy + 24.8, "θ", 8.2, BRICK, zorder=31)
ax.add_patch(FancyBboxPatch((266, Y2 + 54), 55, 42, boxstyle="round,pad=0,rounding_size=3", fc="white", ec="none", zorder=5))
LY = Y2 + 56
lx = np.linspace(-1, 1, 160)
ly = 0.28 + 0.6 * np.exp(-np.abs(lx - 0.18) / 0.07) + 0.035 * np.sin(lx * 23) + 0.03 * np.cos(lx * 41)
ax.fill_between(268 + (lx + 1) * 25.5, LY, LY + ly * 38, color=NAVY, alpha=0.16, lw=0, zorder=6)
ax.plot(268 + (lx + 1) * 25.5, LY + ly * 38, color=NAVY, lw=1.0, zorder=7)
ax.plot([293.5] * 2, [LY, LY + 38], color=STONE, lw=0.8, ls=(0, (2, 1.6)), zorder=6)
ax.plot([298.1] * 2, [LY, LY + 33.5], color=BRICK, lw=1.1, zorder=6.5)
T(305, LY + 31, "τ", 8.2, BRICK)
T(293.5, Y2 + 47.5, "clock offset", 7.8, NAVY)
for i in range(9):
    h = [0.35, 0.5, 0.42, 0.9, 0.55, 0.38, 0.8, 0.5, 0.42][i] * 24
    ax.add_patch(Rectangle((267.6 + i * 5.8, Y2 + 16), 4.6, 24, fc="white", ec="none", zorder=6))
    ax.add_patch(Rectangle((267.6 + i * 5.8, Y2 + 16), 4.6, h, fc=NAVY, alpha=0.5, ec="none", zorder=7))
T(281.5, Y2 + 8, "explained share", 7.8, NAVY)
# panel 6, joint refinement
panel(337, Y2, 238, H2, BRICK, 6, "Joint refinement")
m_ = 14
LC = Y2 + 73.1
wp = np.cumsum(np.stack([1 + 0.1 * np.sin(np.arange(m_)), 0.22 + 0.42 * np.sin(np.arange(m_) / 2.1)], 1), 0)
wp = (wp - wp[0]) / (wp[-1] - wp[0])[0]
X = 356 + wp[:, 0] * 100
Y = Y2 + 56 + wp[:, 1] * 84
ax.plot(X, Y, color=TEAL, lw=1.0, ls=(0, (3, 1.5)), zorder=9)
for i in range(1, m_):
    d = np.array([X[i] - X[i - 1], Y[i] - Y[i - 1]])
    an_ = math.degrees(math.atan2(*d[::-1]))
    m = ((X[i] + X[i - 1]) / 2, (Y[i] + Y[i - 1]) / 2)
    for s, al in ((1.5, 0.1), (1.1, 0.16), (0.7, 0.22)):
        ax.add_patch(
            Ellipse(
                m,
                (np.hypot(*d) + 4 + i * 0.55) * s,
                (3.4 + i * 1.2) * s,
                angle=an_,
                fc=RUST,
                alpha=al * (1.25 - i * 0.055),
                ec="none",
                zorder=7,
            )
        )
    if i in (3, 6, 9, 12):
        ax.add_patch(Ellipse(m, np.hypot(*d) + 4 + i * 0.55, 3.4 + i * 1.2, angle=an_, fc="none", ec=BRICK, lw=0.8, zorder=8))
        ax.plot(*m, "o", ms=1.5, color=BRICK, zorder=9.5)
separator(353, Y2 + 49, NAVY, 0.95)
node(X[-1] + 4, Y[-1] - 15, GAS(0.6))
T(377, Y2 + 94, "splatted puffs", 7.8, BRICK)
for i in range(3):
    y = Y2 + 82.5 - i * 14.4
    xs3 = np.linspace(476, 534, 160)
    a = sig[:, i] * 11.8
    r = np.roll(a, 3 - 2 * i) * (0.8 + 0.14 * i) + 0.6
    ax.plot(xs3, y + a, color=NAVY, lw=0.9, zorder=9)
    ax.plot(xs3, y + r, color=BRICK, lw=0.8, ls=(0, (3, 1.1)), zorder=9)
    ax.fill_between(xs3, y + a, y + r, color=OCHRE, alpha=0.55, lw=0, zorder=8)
    arrow((X[-1] + 9, Y[-1] - 4), (474, y + 5), BRICK, 0.8, rad=[-0.12, 0, 0.12][i], ms=5, sh=0)
for i in range(3):
    arrow(
        (536, Y2 + 82.5 - i * 14.4 + 5),
        (546.4 + (1.6 if i != 1 else 0), LC + [6, 0, -6][i]),
        BRICK,
        0.8,
        rad=[-0.15, 0, 0.15][i],
        ms=5,
        sh=0,
    )
ax.add_patch(Circle((559, LC), 12.4, fc="white", ec=BRICK, lw=1.1, zorder=9))
T(559, LC + 1.1, "loss", 7.7, BRICK, va="center_baseline")
CH = [
    ("q", "rates", 362),
    ("θ", "heading", 402),
    ("g", "gain", 439),
    ("τ", "clock", 471),
    ("Δu", "wind", 506),
    ("σ", "width", 546),
]
for s, n, x in CH:
    chip(x, Y2 + 24.5, s, BRICK, 20, 12.5, 8.2)
    T(x, Y2 + 9.2, n, 7.8, STONE)
elbow([(559, LC - 13), (559, Y2 + 41), (362, Y2 + 41), (362, Y2 + 31.5)], BRICK, 1.0, ls=(0, (2.4, 1.6)), r=4)
for s, n, x in CH[1:]:
    arrow((x, Y2 + 41), (x, Y2 + 31), BRICK, 0.9, ls=(0, (2.4, 1.6)), ms=5, sh=0)
# panel 7, output
panel(586, Y2, 127, H2, INK, 7, "Attribution")
t2 = np.linspace(0, 1, 200)
RL = {
    0: [(0.55, 0.7, 0.35)],
    1: [(0.08, 0.42, 0.8), (0.72, 0.95, 0.5)],
    2: [(0.3, 0.5, 0.55)],
    3: [(0.2, 0.66, 0.9)],
    4: [(0.05, 0.18, 0.45), (0.8, 0.9, 0.7)],
}
for j in range(5):
    y = Y2 + 87.5 - j * 14.4
    ax.plot([609, 707], [y] * 2, color="#CFC7B4", lw=0.6, zorder=6)
    g = np.zeros(200)
    for a, b, h in RL[j]:
        g += h * (1 / (1 + np.exp(-(t2 - a) / 0.008)) - 1 / (1 + np.exp(-(t2 - b) / 0.008)))
    ax.fill_between(609 + t2 * 97, y, y + g * 12, color=SRC5[j], alpha=0.75, lw=0, zorder=8)
    (wellhead, separator, tank, separator, wellhead)[j](598, y - 0.5, SRC5[j], 0.68)
barbs(613, 703, Y2 + 19, 8.6, 11)
T(649.5, Y2 + 7.6, "rates and wind", 7.8, STONE)
# flow between the panels
YA, G1 = (Y1 + 66, Y2 + H2)
arrow((155, YA), (166, YA), NAVY, 1.7, ms=10, sh=0)
arrow((326, YA), (337, YA), TEAL, 1.7, ms=10, sh=0)
arrow((551, YA), (562, YA), PLUM, 1.7, ms=10, sh=0)
elbow([(155, Y1 + 13), (160.5, Y1 + 13), (160.5, Y2 + 85), (166, Y2 + 85)], NAVY, 1.4, r=4)
elbow([(200, G1), (200, Y1)], NAVY, 1.4)
elbow([(326, Y2 + 59), (337, Y2 + 59)], NAVY, 1.5)
elbow([(120, G1), (120, G1 + 7.6), (436, G1 + 7.6), (436, Y1)], SAGE, 1.3, ls=(0, (3.2, 1.7)), r=4)
elbow([(352, G1), (352, G1 + 3.6), (268, G1 + 3.6), (268, Y1)], BRICK, 1.4, r=2.4)
elbow([(606, Y1), (606, Y1 - 6.5), (548, Y1 - 6.5), (548, G1)], OCHRE, 1.4, r=4)
elbow([(691, FY - 12.5), (691, G1)], OCHRE, 1.7)
elbow([(575, Y2 + 101), (580.5, Y2 + 101), (580.5, Y1)], BRICK, 1.4, r=4)
if __name__ == "__main__":
    save(fig, "fig1_method")
