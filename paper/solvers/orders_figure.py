"""Figure solver_orders: error of each method on the test field against the NFE, 400 to 8000 NFE, with the
least-squares slope of each line on the log-log axes.

    python paper/solvers/orders_figure.py [--data DIR] [--out FOLDER]

Reads orders.csv of DIR/results/solvers (DIR defaults to $BACKBONE_DATA), as `orders.py --annealed` writes it, and
writes FOLDER/solver_orders.png (default DIR/figures).
"""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHODS = ("euler", "heun", "rk4", "ab2", "ab3", "expheun", "etdrk4")
COLOR = dict(zip(METHODS, plt.cm.tab10.colors))
LABEL = {"euler": "Lie–Euler", "heun": "RKMK-2", "rk4": "RKMK-4", "ab2": "AB2", "ab3": "AB3",
         "expheun": "exponential RKMK-2", "etdrk4": "exponential RKMK-4"}
FIT = (400, 8000)  # NFE: the range shown and fitted
MIN_GAP = 0.075  # axes fraction between two slope labels
STYLE = {"font.family": "serif", "font.serif": ["Latin Modern Roman", "DejaVu Serif"], "mathtext.fontset": "cm", "font.size": 8,
         "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}
WIDTH = 3.9  # inches
FULL_WIDTH = 6.27  # inches, the text width of the preprint


def spread(y, gap, lo=0.04, hi=0.96):
    """Positions close to `y` (axes fraction) with at least `gap` between neighbours, the block centred on `y` and
    kept between `lo` and `hi`."""
    y = np.asarray(y, float)
    order = np.argsort(y)
    out = y[order].copy()
    for _ in range(2):
        for i in range(1, len(out)):
            out[i] = max(out[i], out[i - 1] + gap)
        out -= (out - y[order]).mean()
    for i in range(1, len(out)):
        out[i] = max(out[i], out[i - 1] + gap)
    res = np.empty_like(out)
    res[order] = out
    return res + max(0.0, lo - res.min()) - max(0.0, res.max() - hi)


FIELDS = (("trained", "Trained test field"), ("annealed", "Annealed test field"))
COLUMNS = (("rotation_error_rad", "rotation error [rad]"), ("translation_error_A", "translation error [Å]"))


def figure(table, out):
    """Draws the four panels (trained rotation, trained translation, annealed rotation, annealed translation) of
    `table` in one row into `out`."""
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 4, figsize=(FULL_WIDTH, 2.35))
    axes = axes.reshape(2, 2)  # axes[field][column]
    for r, (field, _) in enumerate(FIELDS):
        t = table[(table.field == field) & table.evaluations.between(*FIT)]
        if t.empty:
            raise SystemExit(f"orders.csv has no rows of the {field} field: run orders.py --annealed")
        for ax, (col, ylabel) in zip(axes[r], COLUMNS):
            ends, slopes = [], []
            for m in METHODS:
                g = t[t.method == m].sort_values("evaluations")
                ax.plot(g.evaluations, g[col], "-o", color=COLOR[m], lw=0.9, ms=2.0, label=LABEL[m])
                slopes.append(np.polyfit(np.log(g.evaluations), np.log(g[col]), 1)[0])
                ends.append(g[col].iloc[-1])
            ax.set(xscale="log", yscale="log", xlim=(FIT[0] / 1.15, FIT[1] * 3.4), ylabel=ylabel, xlabel="NFE")
            ax.set_xticks([400, 1000, 4000, 8000], ["400", "1000", "4000", "8000"], rotation=45)
            ax.minorticks_off()
            lo, hi = ax.get_ylim()
            frac = (np.log(ends) - np.log(lo)) / (np.log(hi) - np.log(lo))
            for m, s, y in zip(METHODS, slopes, spread(frac, MIN_GAP)):
                ax.text(FIT[1] * 1.2, y, f"{-s:.2f}", color=COLOR[m], fontsize=6.5, va="center", ha="left",
                        transform=ax.get_xaxis_transform())
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l,
               loc="lower center", ncol=8, frameon=False, handlelength=1.6, columnspacing=0.9, fontsize=6.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.93), w_pad=0.6)
    for r, (_, title) in enumerate(FIELDS):
        left, right = axes[r, 0].get_position(), axes[r, 1].get_position()
        fig.text((left.x0 + right.x1) / 2, left.y1 + 0.012, title, ha="center", va="bottom", fontsize=8)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def data_folder(argument=None):
    """The data folder: the argument, else the environment variable BACKBONE_DATA."""
    folder = argument or os.environ.get("BACKBONE_DATA")
    if not folder:
        raise SystemExit("give the data folder with --data or the environment variable BACKBONE_DATA")
    return Path(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="data folder (default: $BACKBONE_DATA)")
    parser.add_argument("--out", type=Path, help="folder of the figure (default DIR/figures)")
    args = parser.parse_args()
    data = data_folder(args.data)
    out = args.out or data / "figures"
    orders = data / "results" / "solvers" / "orders.csv"
    if not orders.exists():
        raise SystemExit(f"{orders} not found: run orders.py --annealed first")
    out.mkdir(parents=True, exist_ok=True)
    figure(pd.read_csv(orders), out / "solver_orders.png")
    print("wrote", out / "solver_orders.png")


if __name__ == "__main__":
    main()
