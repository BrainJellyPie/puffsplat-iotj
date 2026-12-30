"""Common look of the figures. Axes are placed in inches from the upper left corner of the figure."""

import math
from pathlib import Path as FilePath

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap as LSC
from matplotlib.colors import LogNorm, PowerNorm, to_rgb
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle, Wedge
from matplotlib.path import Path

from puffsplat.evaluation import read
from puffsplat.paths import FIGURES

VALUES = read("figure_values")  # see collect_values.py
WIDTH = 7.16  # text width in inches
INK, STONE, LINE = ("#20242C", "#5F5C56", "#8F8A7E")
NAVY, BRICK, OCHRE, SAGE, TEAL, PLUM, RUST = ("#1F3B63", "#A8322D", "#B9822A", "#4E7A5A", "#2B6E7A", "#6E4A6B", "#B25A2C")
DARK = {OCHRE: "#855A12", SAGE: "#3B6647", RUST: "#9A4A20"}
PAPER, SAND = ("#FBF8F1", "#E4DFD3")
GAS = LSC.from_list("gas", ["#FFFDF8", "#F6E6C2", "#E8BF72", "#D48A45", "#B24A32", "#7C1D2B"])
BLU = LSC.from_list("blu", ["#FCFBF7", "#D5E1EC", "#93B1CC", "#4F7BA6", "#1F3B63"])
SRC5 = [NAVY, TEAL, SAGE, OCHRE, BRICK]
# method: color, line, marker, width. One method looks the same in all figures.
STYLE = {
    "Puff Splatting": (BRICK, "-", "o", 1.9),
    "Uncalibrated": (BRICK, (0, (2.2, 1.2)), "o", 1.0),
    "Transformer": (PLUM, (0, (5, 1.4)), "s", 1.2),
    "Calibrated Puff + Lasso": (SAGE, "-", "D", 1.2),
    "Puff + Lasso": (SAGE, (0, (3, 1.2, 1, 1.2, 1, 1.2)), "D", 1.2),
    "MDLQ": (NAVY, (0, (1.2, 1.1)), "P", 1.3),
}
SITE = {
    "24": (NAVY, "-", "o", "2024"),
    "22": (BRICK, (0, (4, 1.3)), "s", "2022"),
    "M": (OCHRE, "-", "D", "Month"),
    "G1": (SAGE, (0, (4, 1.2, 1, 1.2)), "^", "A"),
    "G2": (PLUM, (0, (1.2, 1.1)), "v", "B"),
}
# TrueType files Inter-*.ttf in this folder take the place of an installed Inter, because an OpenType version of the font cannot be
# embedded as Type 42. Without the font Inter, matplotlib uses DejaVu Sans.
FONTS = sorted(FilePath(__file__).parent.glob('Inter-*.ttf'))
if FONTS:
    fm.fontManager.ttflist = [e for e in fm.fontManager.ttflist if e.name != 'Inter']
for font in FONTS:
    fm.fontManager.addfont(font)
plt.rcParams.update(
    {
        "font.family": ["Inter", "DejaVu Sans"],
        "font.size": 8.2,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#4A4A48",
        "axes.linewidth": 0.7,
        "xtick.color": "#3A3A38",
        "ytick.color": "#3A3A38",
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "xtick.major.pad": 1.6,
        "ytick.major.pad": 1.8,
        "axes.labelpad": 0.8,
        "axes.labelcolor": INK,
        "text.color": INK,
        "legend.frameon": False,
        "legend.handletextpad": 0.45,
        "legend.borderaxespad": 0.0,
        "legend.borderpad": 0.0,
        "legend.labelspacing": 0.25,
        "pdf.fonttype": 42,
        "axes.unicode_minus": True,
    }
)


def dark(c):
    return DARK.get(c, c)


def num(v):
    return f"{v:.2f}".replace("-", "−")


class Fig:
    """figure of fixed width; axes are placed in inches from the top left corner"""

    def __init__(s, h):
        s.f = plt.figure(figsize=(WIDTH, h))
        s.h = h

    def ax(s, x, y, w, h, **k):
        return s.f.add_axes([x / WIDTH, 1 - (y + h) / s.h, w / WIDTH, h / s.h], **k)

    def text(s, x, y, t, **k):
        return s.f.text(x / WIDTH, 1 - y / s.h, t, **{**dict(va="top", fontsize=8.2), **k})

    def letter(s, x, y, t):
        return s.text(x, y, f"({t})", fontweight="bold", fontsize=8.6)

    def mark(s, x, y, m, c, ms=4.0, **k):
        s.f.lines.append(
            plt.Line2D([x / WIDTH], [1 - y / s.h], marker=m, color=c, ms=ms, mec="white", mew=0.4, transform=s.f.transFigure, **k)
        )

    def legend(s, items, x, y, **k):
        return s.f.legend(
            [plt.Line2D([], [], **a) for a, _ in items],
            [n for _, n in items],
            loc="upper left",
            bbox_to_anchor=(x / WIDTH, 1 - y / s.h),
            **k,
        )


def halo(w=1.6, c="white"):
    return [pe.withStroke(linewidth=w, foreground=c)]


def soft(ax, axis="y"):
    ax.grid(axis=axis, color="#E7E3DA", lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def ink_on(c):
    """white or dark text, whichever contrasts more with the cell"""
    f = lambda r: sum(
        (k * (v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4) for k, v in zip((0.2126, 0.7152, 0.0722), to_rgb(r)))
    )
    b = f(c)
    return "white" if 1.05 / (b + 0.05) > (b + 0.05) / (f(INK) + 0.05) else INK


def save(fig, name):
    f = getattr(fig, "f", fig)
    f.savefig(FIGURES / f"{name}.pdf")
    plt.close(f)
