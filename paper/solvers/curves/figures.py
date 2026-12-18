"""Figures solver_mmd, solver_mmd_annealed, solver_mmd_paired and solver_ca_distance, and table solver-band, from
curves.csv (a row per solver set) and cells.csv (a row per field).

    python paper/solvers/curves/figures.py [--data DIR] [--out FOLDER]

Reads curves.csv and cells.csv of DIR/results/solvers (DIR defaults to $BACKBONE_DATA), as score.py writes them, and
writes the figures and solver_band.csv to FOLDER (default DIR/figures).

Each panel
spans its smallest budget to one budget past the first (the third at the earliest) at which every method is at the
floor of the figure: the band, or a seed-pair swap p above 0.05 for the paired MMD².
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
CELLS = tuple((m, "trained") for m in ("ff2", "ff1_ot", "ff1_base", "frameflow", "qflow")) + tuple(
    (m, "annealed") for m in ("ff2", "ff1_ot", "ff1_base", "frameflow", "reqflow"))
BUDGETS = (4, 8, 12, 16, 24, 48, 96, 192)
COLOR = dict(zip(METHODS, plt.cm.tab10.colors))
LABEL = {"euler": "Lie–Euler", "heun": "RKMK-2", "rk4": "RKMK-4", "ab2": "AB2", "ab3": "AB3",
         "expheun": "exponential RKMK-2", "etdrk4": "exponential RKMK-4"}
ROW = ["FoldFlow-2", "FoldFlow-OT", "FoldFlow-Base", "FrameFlow", "ReQFlow"]  # ReQFlow's trained field is QFlow's
STYLE = {"font.family": "serif", "font.serif": ["Latin Modern Roman"], "mathtext.fontset": "cm", "font.size": 8,
         "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}
TEXT_WIDTH = 5.9  # inches
FLOOR = {"paired_mmd2": 1e-5}  # on the log axes values at or below it are drawn on it
DIST_RANGE = (16, 192)  # NFE shown in the Ca distance figure


def dist_ticks(ax):
    """Distances in plain numbers on a log axis, 1-2-5 steps where fewer than three decades are shown."""
    y0, y1 = ax.get_ylim()
    k = np.arange(np.floor(np.log10(y0)), np.ceil(np.log10(y1)) + 1)
    ticks = [d for d in 10.0 ** k if y0 <= d <= y1]
    if len(ticks) < 3:
        ticks = [m * d for d in 10.0 ** k for m in (1, 2, 5) if y0 <= m * d <= y1]
    ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
    ax.minorticks_off()


def window(s, cell, column, line_band=None):
    """(low, high) NFE of a panel with the rows `s` of one field and its row `cell` of cells.csv."""
    if column == "ca_median":
        return DIST_RANGE[0] * 0.9, DIST_RANGE[1] * 1.1
    x, budgets, at = s["nfe"], sorted(s["budget"].unique()), None
    if column == "paired_mmd2":
        at = s["paired_p"] > 0.05
    elif line_band:
        at = s[column] <= cell[line_band[1]]
    last = budgets[-1]
    if at is not None:
        reached = at.groupby(s["budget"]).all()
        inside = [b for b in budgets[2:] if reached[b]]
        if inside:
            last = budgets[min(budgets.index(inside[0]) + 1, len(budgets) - 1)]
    return x.min() * 0.9, x[s["budget"] <= last].max() * 1.1


def grid(curves, cells, column, ylabel, out, band=None, line=None, bars=False, line_band=None, symlog=False,
         fields=("trained", "annealed"), wrap=False):
    """Panels of `column` against the NFE, a column of five models per field (`wrap`: one field in 2 x 3 panels);
    `band` (low, high) columns: a bar on each point if `bars`, else a shaded interval; `line` a column of cells.csv
    drawn as a dashed line, `line_band` its (low, high) as a grey band; `symlog`: y linear from minus to plus the larger
    edge of the band (at least 1e-4) and logarithmic beyond, the estimates drawn as they are."""
    if wrap:
        fig, grid_axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH, 3.9), squeeze=False)
        axes = np.array([list(grid_axes.flat[:5])])
        grid_axes.flat[5].axis("off")
    else:
        fig, grid_axes = plt.subplots(5, len(fields), figsize=(TEXT_WIDTH if len(fields) == 2 else 3.4, 7.9),
                                      squeeze=False)
        axes = grid_axes.T
    seen, span, thresh = {}, {}, {}  # per panel: the (x, y) values shown, the NFE window, the linear range
    for row, field in enumerate(fields):
        models = [m for m, f in CELLS if f == field]
        for ax, model in zip(axes[row], models):
            s = curves[(curves["model"] == model) & (curves["field"] == field)]
            cell = cells[(cells["model"] == model) & (cells["field"] == field)].iloc[0]
            span[ax], seen[ax] = window(s, cell, column, line_band), []
            # on the trained fields a Ca distance below the converged set's own error says nothing: drawn on it
            dist_floor = cell["ca_check"] if column == "ca_median" and field == "trained" else None
            thresh[ax] = 1e-4
            if line:
                base = cell[line]
                ax.axhline(base, color="k", ls="--", lw=0.7)
                seen[ax] += [(np.nan, base)]
                if line_band:
                    lo, hi = cell[line_band[0]], cell[line_band[1]]
                    if np.isfinite(lo) and np.isfinite(hi):
                        thresh[ax] = max(hi, -lo, 1e-4)
                        ax.axhspan(lo, max(hi, lo), color="0.88", lw=0, zorder=0)
                        seen[ax] += [(np.nan, lo), (np.nan, max(hi, lo))]
            for m, g in s.groupby("method"):
                g = g.sort_values("nfe")
                x, y = g["nfe"], g[column].replace(np.inf, np.nan)
                if column in FLOOR:
                    y = y.clip(lower=FLOOR[column])
                b_lo, b_hi = (g[band[0]], g[band[1]]) if band else (None, None)
                if dist_floor is not None:
                    y, b_lo, b_hi = y.clip(lower=dist_floor), b_lo.clip(lower=dist_floor), b_hi.clip(lower=dist_floor)
                ax.plot(x, y, "-", lw=0.9, color=COLOR[m], label=LABEL[m])
                seen[ax] += list(zip(x, y)) + (list(zip(x, b_lo)) + list(zip(x, b_hi)) if band else [])
                if band and bars:
                    lo, hi = g[band[0]].to_numpy(), g[band[1]].to_numpy()
                    if column in FLOOR:
                        lo, hi = np.maximum(lo, FLOOR[column]), np.maximum(hi, FLOOR[column])
                    ok = np.isfinite(lo) & np.isfinite(hi)
                    ax.vlines(x.to_numpy()[ok], lo[ok], hi[ok], color=COLOR[m], lw=0.7, alpha=0.7)
                elif band:
                    ax.fill_between(x, b_lo, b_hi, color=COLOR[m], alpha=0.18, lw=0)
                ax.plot(x, y, "o", ms=2.2, color=COLOR[m])
            ax.set_xscale("log")
            if symlog:
                ax.set_yscale("symlog", linthresh=thresh[ax], linscale=0.25)
            else:
                ax.set_yscale("log")
    for ax, (lo, hi) in span.items():
        ticks = [b for b in BUDGETS if lo <= b <= hi * 1.05]
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(b) for b in ticks])
        ax.minorticks_off()
        shown = np.array([y for x, y in seen[ax] if (np.isnan(x) or lo <= x <= hi) and np.isfinite(y)])
        if len(shown) and symlog:
            ax.set_ylim(-thresh[ax], shown.max() * 1.3)
            decades = 10.0 ** np.arange(np.ceil(np.log10(2 * thresh[ax])), np.floor(np.log10(shown.max() * 1.3)) + 1)
            ax.set_yticks([0.0, *decades], ["0", *[f"$10^{{{int(np.log10(d))}}}$" for d in decades]])
            ax.minorticks_off()
        elif len(shown):
            shown = shown[shown > 0]
            ax.set_ylim(shown.min() / 1.3, shown.max() * 1.3)
            if column == "ca_median":
                dist_ticks(ax)
    if column == "ca_median" and grid_axes.shape[1] == 2:  # one y range per model, trained and annealed
        for a, b in grid_axes:
            if a in span and b in span:
                low, high = min(a.get_ylim()[0], b.get_ylim()[0]), max(a.get_ylim()[1], b.get_ylim()[1])
                for ax in (a, b):
                    ax.set_ylim(low, high)
                    dist_ticks(ax)
    for ax in grid_axes[:, 0]:
        ax.set_ylabel(ylabel)
    for k in range(grid_axes.shape[1]):  # the lowest panel drawn in each column
        [ax for ax in grid_axes[:, k] if ax.axison][-1].set_xlabel("NFE")
    h = {l: a for ax in axes.flat for a, l in zip(*ax.get_legend_handles_labels())}
    h[""] = plt.Line2D([], [], color="none")  # one legend column per family: Lie-Euler, RKMK, Adams, exponential
    order = [LABEL["euler"], "", *[LABEL[m] for m in METHODS[1:]]]
    if len(fields) == 1:
        order = [l for l in order if l]
    if wrap:
        grid_axes.flat[5].legend([h[l] for l in order], order, loc="center", ncol=1, frameon=False, handlelength=2.0)
        for k, ax in enumerate(axes[0]):
            ax.text(0.5, 1.04, ROW[k], transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
        fig.tight_layout(h_pad=1.0, w_pad=0.3, pad=0.3)
        fig.savefig(out, dpi=300)
        plt.close(fig)
        return
    fig.legend([h[l] for l in order], order, loc="lower center", ncol=4 if len(fields) == 2 else 2, frameon=False,
               handlelength=2.0, columnspacing=1.6)
    fig.tight_layout(rect=(0.04 if len(fields) == 2 else 0.07, 0.06 if len(fields) == 2 else 0.1, 1, 0.97), h_pad=0.9,
                     w_pad=1.2)
    for k, heading in enumerate({"trained": "Trained field", "annealed": "Annealed field"}[f] for f in fields):
        box = grid_axes[0, k].get_position()
        fig.text((box.x0 + box.x1) / 2, 0.985, heading, ha="center", va="top", fontsize=9)
    for r, row_name in enumerate(ROW):
        y = (grid_axes[r, 0].get_position().y1 + grid_axes[r, 0].get_position().y0) / 2
        fig.text(0.012, y, row_name, rotation=90, ha="left", va="center", fontsize=9)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def band_table(curves, cells):
    """Table of the smallest budget at which the lower end of a method's bar of the MMD² to the blocks of other draws
    reaches the upper edge of the converged set's band: a row per method, a column per field, empty where none does."""
    rows = []
    for method in LABEL:
        row = {"method": LABEL[method]}
        for m, f in [(m, f) for field in ("trained", "annealed") for m, f in CELLS if f == field]:
            g = curves[(curves["model"] == m) & (curves["field"] == f) & (curves["method"] == method)]
            g = g.sort_values("budget")
            high = cells[(cells["model"] == m) & (cells["field"] == f)]["mmd2_line_high"].iloc[0]
            inside, budgets = (g["mmd2_low"] <= high).to_numpy(), g["budget"].to_numpy()
            row[f"{f} {ROW[[c for c, cf in CELLS if cf == f].index(m)]}"] = next(
                (int(budgets[i]) for i in range(len(budgets)) if inside[i]), None)
        rows.append(row)
    return pd.DataFrame(rows).astype({c: "Int64" for c in rows[0] if c != "method"})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="data folder (default: $BACKBONE_DATA)")
    parser.add_argument("--out", type=Path, help="folder of the figures and the table (default DIR/figures)")
    args = parser.parse_args()
    data = args.data or os.environ.get("BACKBONE_DATA")
    if not data:
        raise SystemExit("give the data folder with --data or the environment variable BACKBONE_DATA")
    results = Path(data) / "results" / "solvers"
    out = args.out or Path(data) / "figures"
    plt.rcParams.update(STYLE)
    for name in ("curves.csv", "cells.csv"):
        if not (results / name).exists():
            raise SystemExit(f"{results / name} not found: run score.py first")
    curves, cells = pd.read_csv(results / "curves.csv"), pd.read_csv(results / "cells.csv")
    missing = [f"{m}:{f}" for m, f in CELLS if cells[(cells["model"] == m) & (cells["field"] == f)].empty]
    if missing:
        raise SystemExit(f"cells.csv has no row for {', '.join(missing)}: the figures need all {len(CELLS)} cells, so "
                         "run score.py for all of them (score.py --cells overwrites the files of an earlier run)")
    out.mkdir(parents=True, exist_ok=True)
    grid(curves, cells, "paired_mmd2", "MMD$^2$", out / "solver_mmd_paired.png")
    for field, name in (("trained", "solver_mmd.png"), ("annealed", "solver_mmd_annealed.png")):
        grid(curves, cells, "mmd2", "MMD$^2$", out / name, line="mmd2_line", band=("mmd2_low", "mmd2_high"),
             bars=True, line_band=("mmd2_line_low", "mmd2_line_high"), symlog=True, fields=(field,), wrap=True)
    table = band_table(curves, cells)
    table.to_csv(out / "solver_band.csv", index=False)
    print(table.to_string(index=False))
    grid(curves, cells, "ca_median", "C$\\alpha$ RMSD [Å]", out / "solver_ca_distance.png",
         band=("ca_low", "ca_high"))


if __name__ == "__main__":
    main()
