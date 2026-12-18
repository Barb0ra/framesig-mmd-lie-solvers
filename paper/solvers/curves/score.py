"""Scores the sets of the solver comparison (jobs.py) into curves.csv and cells.csv, the tables figures.py reads.

    python paper/solvers/curves/score.py [--data DIR] [--device cpu|cuda] [--cells ff2:trained ...]

The sets are read from DIR/solvers (DIR defaults to $BACKBONE_DATA), in the layout jobs.py writes, and the tables are
written to DIR/results/solvers.

The kernel is the paper's at dyadic order 3 (BASE_ORDER). A sample whose self-kernel there is finite but not positive
is solved at the first higher order up to 4 (MAX_ORDER) where it is, and every pair it is in at the larger order of the
two; a sample that fails at order 4 too, or whose self-kernel is not finite, makes its set's MMD² infinite.
"""

import argparse
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from backbone_signature_kernel import config, default_device, frames_from_rotations, gram, kernel_pairs

METHODS = ("euler", "heun", "rk4", "ab2", "ab3", "expheun", "etdrk4")
CELLS = tuple((m, "trained") for m in ("ff2", "ff1_ot", "ff1_base", "frameflow", "qflow")) + tuple(
    (m, "annealed") for m in ("ff2", "ff1_ot", "ff1_base", "frameflow", "reqflow"))
BUDGETS = (4, 8, 12, 16, 24, 48, 96, 192)
N, LENGTH, BASE_ORDER, MAX_ORDER = 256, 100, 3, 4
CHUNK, SEED, SWAPS, BOOTSTRAPS = 4000, 0, 9999, 2000


class Kernel:
    """The paper's kernel at a dyadic order chosen per sample; normalised blocks of loaded sets, kept per set."""

    def __init__(self, device="cpu"):
        self.kwargs = config.paper() | {"device": device}
        self.selfs, self.crosses = {}, {}

    def options(self, order):
        return self.kwargs | {"dyadic_order": int(order)}

    def self_kernels(self, x, order):
        """(S,) k(x, x) at `order`, not normalised."""
        return np.concatenate([kernel_pairs(x[c:c + CHUNK], x[c:c + CHUNK], **self.options(order))
                               for c in range(0, len(x), CHUNK)]) if len(x) else np.zeros(0)

    def escalate(self, frames, diag):
        """(orders, self-kernels) of a set: BASE_ORDER where its self-kernel is valid, else the first higher order at
        which it is, 0 where none is (a NaN or infinite one is an overflow, which no order cures)."""
        orders, diag = np.where(valid(diag), BASE_ORDER, 0), np.array(diag, float)
        retry = np.isfinite(diag) & (diag <= 0)
        for order in range(BASE_ORDER + 1, MAX_ORDER + 1):
            bad = np.where((orders == 0) & retry)[0]
            if not len(bad):
                break
            k = self.self_kernels([frames[i] for i in bad], order)
            ok = valid(k)
            orders[bad[ok]], diag[bad[ok]] = order, k[ok]
        diag[orders == 0] = np.nan
        return orders, diag

    def repair(self, xy, fx, fy, ox, oy, dx, dy):
        """The normalised block `xy` with every pair of a raised sample recomputed at the larger order and every pair
        whose normalisation overflows recomputed at its order, normalised as k / sqrt(dx) / sqrt(dy)."""
        xy = np.array(xy, float)
        xy[ox == 0, :] = np.nan
        xy[:, oy == 0] = np.nan
        pair_order = np.maximum.outer(ox, oy)
        ok = (ox[:, None] > 0) & (oy[None, :] > 0)
        todo = ok & ((pair_order > BASE_ORDER) | overflowing(dx, dy))
        sx, sy = np.sqrt(np.where(valid(dx), dx, np.nan)), np.sqrt(np.where(valid(dy), dy, np.nan))
        for order in np.unique(pair_order[todo]):
            mask = todo & (pair_order == order)
            rows, cols = np.where(mask.any(1))[0], np.where(mask.any(0))[0]
            g = gram([fx[a] for a in rows], [fy[b] for b in cols], chunk=CHUNK, **self.options(order))
            with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                norm = g / sx[rows][:, None] / sy[cols][None, :]
            sub = mask[np.ix_(rows, cols)]
            block = xy[np.ix_(rows, cols)]
            block[sub] = norm[sub]
            xy[np.ix_(rows, cols)] = block
        return xy

    def self_block(self, d):
        """{"xx": the set's normalised kernel with itself, "diag": its self-kernels, "orders": its samples' orders}."""
        key = d["path"]
        if key not in self.selfs:
            diag = self.self_kernels(d["frames"], BASE_ORDER)
            with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                xx = gram(d["frames"], chunk=CHUNK, **self.options(BASE_ORDER)) / np.sqrt(np.outer(diag, diag))
            orders, diag = self.escalate(d["frames"], diag)
            if (orders > BASE_ORDER).any() or (orders == 0).any() or overflowing(diag, diag).any():
                xx = self.repair(xx, d["frames"], d["frames"], orders, orders, diag, diag)
            self.selfs[key] = {"xx": xx, "diag": diag, "orders": orders}
        return self.selfs[key]

    def cross_block(self, a, b):
        """(S, M) normalised kernel of set a against set b."""
        key = (a["path"], b["path"])
        if key not in self.crosses:
            sa, sb = self.self_block(a), self.self_block(b)
            with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                xy = gram(a["frames"], b["frames"], chunk=CHUNK, **self.options(BASE_ORDER)) / np.sqrt(
                    np.outer(sa["diag"], sb["diag"]))
            if (sa["orders"] != BASE_ORDER).any() or (sb["orders"] != BASE_ORDER).any() or overflowing(
                    sa["diag"], sb["diag"]).any():
                xy = self.repair(xy, a["frames"], b["frames"], sa["orders"], sb["orders"], sa["diag"], sb["diag"])
            self.crosses[key] = xy
        return self.crosses[key]


def valid(k):
    return np.isfinite(k) & (k > 0)


def overflowing(dx, dy):
    """(S, M) pairs of valid samples whose normalisation sqrt(dx dy) overflows."""
    with np.errstate(over="ignore", invalid="ignore"):
        return np.isinf(np.outer(np.where(valid(dx), dx, 1.0), np.where(valid(dy), dy, 1.0)))


def load_full(path, draws=N):
    """The set of a file, which must hold at least `draws` draws (the sets jobs.py writes are full size)."""
    if not Path(path).exists():
        raise SystemExit(f"{path} not found: run the commands of jobs.py first")
    d = load(path)
    if len(d["seeds"]) < draws:
        raise SystemExit(f"{path} has {len(d['seeds'])} draws, the scores need {draws}: run jobs.py's commands as printed")
    return d


def load(path):
    """A set file's arrays with its `frames` and `path`."""
    d = dict(np.load(path, allow_pickle=True))
    return d | {"frames": frames_from_rotations(d["R"], d["T"], d["lengths"]), "path": Path(path)}


def mmd2(kxx, kyy, kxy, wx=None, wy=None, paired=False):
    """MMD² of (n, n) kxx, (m, m) kyy and (n, m) kxy with weights (n,) wx, (m,) wy (equal if None): each term is the
    ratio sum w_i w_j k_ij / sum w_i w_j over the pairs i != j, the unbiased estimate for equal weights. `paired`
    (n = m, index i of both from one prior draw) also leaves the same-draw pairs out of the cross term. inf if a kernel
    value is not finite, NaN if a term has no pair."""
    if not all(np.isfinite(k).all() for k in (kxx, kyy, kxy)):
        return np.inf
    wx = np.ones(len(kxx)) if wx is None else np.asarray(wx, float)
    wy = np.ones(len(kyy)) if wy is None else np.asarray(wy, float)

    def mean(K, a, b, off):
        W = np.outer(a, b)
        if off:
            np.fill_diagonal(W, 0.0)
        return float((W * K).sum() / W.sum()) if W.sum() > 0 else np.nan
    return mean(kxx, wx, wx, True) + mean(kyy, wy, wy, True) - 2 * mean(kxy, wx, wy, paired)


def swap_p(xx, yy, xy, swaps=SWAPS):
    """p of the paired MMD² of X and Y (index i of both one prior draw): swapping x_i and y_i flips the sign of every
    pair term h_ij = k(x_i, x_j) + k(y_i, y_j) - k(x_i, y_j) - k(y_i, x_j), so a pattern s of swaps gives s'Hs;
    p = (1 + patterns at or above the observed) / (1 + patterns) over `swaps` random patterns. NaN if a kernel value
    is not finite."""
    if not all(np.isfinite(k).all() for k in (xx, yy, xy)):
        return np.nan
    h = xx + yy - xy - xy.T
    np.fill_diagonal(h, 0.0)
    s = np.random.default_rng(SEED).choice([-1.0, 1.0], size=(swaps, len(h)))
    return float((1 + (((s @ h) * s).sum(1) >= h.sum()).sum()) / (1 + swaps))


def median_interval(dist, draws=BOOTSTRAPS):
    """(2.5 %, 97.5 %) of the median of (S,) `dist` over `draws` resamples with replacement."""
    dist = np.asarray(dist, float)
    if len(dist) < 2 or not np.isfinite(dist).all():
        return np.nan, np.nan
    idx = np.random.default_rng(SEED).integers(0, len(dist), (draws, len(dist)))
    return tuple(np.quantile(np.median(dist[idx], axis=1), (0.025, 0.975)))


def block_interval(values):
    """(mean, 2.5 %, 97.5 %) of the mean of (K,) `values`, one per block: the Student t interval with K - 1 degrees of
    freedom; the mean inf or NaN and the interval NaN if a value is not finite."""
    from scipy.stats import t as student

    values = np.asarray(values, float)
    if not np.isfinite(values).all():
        return (np.inf if np.isinf(values).any() else np.nan), np.nan, np.nan
    if len(values) < 2:
        return float(values.mean()), np.nan, np.nan
    half = student.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return float(values.mean()), float(values.mean() - half), float(values.mean() + half)


def rms(a, b):
    """rms distance (Å) of two (N, 3) Ca traces, both centred, not superposed."""
    return float(np.sqrt((((a - a.mean(0)) - (b - b.mean(0))) ** 2).sum(1).mean()))


def positions(seeds, of):
    """(len(of),) positions in `seeds` of the draws `of`."""
    where = {int(s): i for i, s in enumerate(seeds)}
    return np.array([where[int(s)] for s in of], int)


def ca(d):
    """{draw: (N, 3) Ca trace} of a loaded set."""
    return {int(s): f[:, :3, 3] for s, f in zip(d["seeds"], d["frames"])}


def same_draws(kernel, d, c):
    """{paired_mmd2, paired_p, ca_median, ca_low, ca_high} of set d against set c on d's draws."""
    pos = positions(c["seeds"], d["seeds"])
    xc = kernel.cross_block(d, c)[:, pos]
    xx, yy = kernel.self_block(d)["xx"], kernel.self_block(c)["xx"][np.ix_(pos, pos)]
    dist = np.array([rms(x[:, :3, 3], c["frames"][j][:, :3, 3]) for x, j in zip(d["frames"], pos)])
    low, high = median_interval(dist)
    return {"paired_mmd2": mmd2(xx, yy, xc, paired=True), "paired_p": swap_p(xx, yy, xc), "ca_median": np.median(dist),
            "ca_low": low, "ca_high": high}


def block_value(kernel, a, sa, b, sb):
    """MMD² between the rows `sa` (a slice) of set a and the rows `sb` of set b."""
    xx = kernel.self_block(a)["xx"]
    xy = xx[sa, sb] if a is b else kernel.cross_block(a, b)[sa, sb]
    return mmd2(xx[sa, sa], kernel.self_block(b)["xx"][sb, sb], xy)


def score_cell(kernel, sets, model, field):
    """(rows of curves.csv, row of cells.csv) of one field."""
    cell = Path(sets) / "fidelity" / model / f"{field}_fresh" / f"L{LENGTH}"
    ref = load_full(cell / "reference_e400.npz", 2 * N)
    folder = Path(sets) / "null_blocks" / model / f"{field}_fresh"
    files = [f for f in folder.glob("euler_e400_s*.npz") if re.fullmatch(r"euler_e400_s\d+-\d+\.npz", f.name)]
    others = [load_full(f) for f in sorted(files, key=lambda f: int(f.stem.split("_s")[1].split("-")[0]))]
    blocks = [(ref, slice(N * k, N * (k + 1))) for k in range(1, len(ref["seeds"]) // N)] + [(b, slice(0, N))
                                                                                             for b in others]
    if field == "annealed":  # Ca against RKMK-4 at 1080 NFE on all 256 draws, and AB2 at 1080 NFE against it
        rk4 = ca(load(cell / "check_e1080.npz")) | ca(load(cell / "check_e1080_s32-224.npz"))
        floor = ca(load(cell / "ab2_check_e1080.npz"))
        ca_check = np.median([rms(floor[k], rk4[k]) for k in sorted(floor)])
    else:
        check, conv = ca(load(cell / "check_e1080.npz")), ca(ref)
        ca_check = np.median([rms(check[k], conv[k]) for k in check])
    line = block_interval([block_value(kernel, ref, slice(0, N), b, sb) for b, sb in blocks])
    cells = {"model": model, "field": field, "ca_check": ca_check, "mmd2_line": line[0], "mmd2_line_low": line[1],
             "mmd2_line_high": line[2]}
    rows = []
    for method in METHODS:
        for budget in BUDGETS:
            path = Path(sets) / "samplers" / model / f"{field}_fresh" / f"L{LENGTH}" / f"{method}_e{budget}.npz"
            if not path.exists():
                continue
            d = load_full(path)
            row = {"model": model, "field": field, "method": method, "budget": budget,
                   "nfe": int(d["evaluations"]) - 1, **same_draws(kernel, d, ref)}
            if field == "annealed":
                x = ca(d)
                dist = np.array([rms(x[k], rk4[k]) for k in sorted(x)])
                low, high = median_interval(dist)
                row |= {"ca_median": np.median(dist), "ca_low": low, "ca_high": high}
            mean, low, high = block_interval([block_value(kernel, d, slice(0, N), b, sb) for b, sb in blocks])
            rows.append(row | {"mmd2": mean, "mmd2_low": low, "mmd2_high": high})
            kernel.selfs.pop(d["path"], None)
            kernel.crosses = {k: v for k, v in kernel.crosses.items() if k[0] != d["path"]}
    return rows, cells


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="data folder (default: $BACKBONE_DATA)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=default_device(),
                        help="(default: cuda if pysiglib is built with CUDA)")
    parser.add_argument("--cells", nargs="+", help="<model>:<field> ..., only these cells (figures.py needs all of them)")
    args = parser.parse_args()
    # the samples of a solver with too few steps overflow; they are counted below
    warnings.filterwarnings("ignore", message="sig_kernel produced NaN or Inf")
    data = args.data or os.environ.get("BACKBONE_DATA")
    if not data:
        raise SystemExit("give the data folder with --data or the environment variable BACKBONE_DATA")
    cells = [tuple(c.split(":")) for c in args.cells] if args.cells else list(CELLS)
    kernel, rows, cell_rows = Kernel(args.device), [], []
    for model, field in cells:
        r, c = score_cell(kernel, Path(data) / "solvers", model, field)
        rows += r
        cell_rows.append(c)
        kernel.selfs, kernel.crosses = {}, {}
        print(model, field, len(r), "sets", flush=True)
    out = Path(data) / "results" / "solvers"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "curves.csv", index=False)
    pd.DataFrame(cell_rows).to_csv(out / "cells.csv", index=False)


if __name__ == "__main__":
    main()
