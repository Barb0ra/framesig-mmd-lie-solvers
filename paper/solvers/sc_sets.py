"""Table solver-sc: the self-conditioning input of the previous step (as released) against the input at the current
state, on the annealed and the trained field of the five solver models. ReQFlow's trained field is QFlow's.

    python paper/solvers/sc_sets.py mmd [--data DIR] [--device cpu|cuda]
    python paper/solvers/sc_sets.py table [--data DIR] [--out FOLDER]

`mmd` writes sc_sets.csv and sc_null.csv to DIR/results/solvers from the sampled sets under DIR/solvers/fidelity (the
layout of `paths`, as paper/solvers/curves/jobs.py --part sc writes them) and the reference backbones DIR/evaluation.npz
(from paper/kernel_evaluation/fetch.py), then does what
`table` does: write the table from sc_sets.csv to FOLDER/solver_sc.csv (default DIR/figures) and print it with the
caption's null band from sc_null.csv. DIR defaults to $BACKBONE_DATA.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from backbone_signature_kernel import config, default_device, frames_from_rotations, gram, mmd2

N, N_NULL, SEED = 50, 1000, 0
STEPS = dict(ff2=50, ff1_ot=50, ff1_base=50, frameflow=100, reqflow=500)  # the released step counts
FF1 = ("ff1_ot", "ff1_base")
MODELS = [("FoldFlow-2", "ff2", "ff2"), ("FoldFlow-OT", "ff1_ot", "ff1_ot"), ("FoldFlow-Base", "ff1_base", "ff1_base"),
          ("FrameFlow", "frameflow", "frameflow"), ("ReQFlow", "reqflow", "qflow")]  # name, annealed, trained model
FIELDS = ("annealed", "trained")


def paths(ann, tr):
    """{(field, self-conditioning input): set file relative to the sets folder}."""
    return {("annealed", "previous"): Path(ann, "papers", f"released_{STEPS[ann]}_L100.npz"),
            ("annealed", "fresh"): Path(ann, "settings", "C50_L100.npz" if ann in FF1 else "C_L100.npz"),
            ("trained", "previous"): Path(tr, "settings", "B50_L100.npz" if tr in FF1 else "B_L100.npz"),
            ("trained", "fresh"): Path(tr, "settings", "D50_L100.npz" if tr in FF1 else "D_L100.npz")}


def load_set(path):
    """([N x (100, 4, 4)] frames, (N,) seeds) of a set file."""
    d = np.load(path, allow_pickle=True)
    assert len(d["lengths"]) == N and (d["lengths"] == 100).all(), path
    return frames_from_rotations(d["R"], d["T"], d["lengths"]), d["seeds"]


def null_quantiles(kpp, size_b):
    """(5 %, 95 %) of the MMD² between N and `size_b` reference backbones over N_NULL random splits."""
    rng = np.random.default_rng(SEED)
    null = []
    for _ in range(N_NULL):
        i = rng.permutation(len(kpp))
        a, b = i[:N], i[N:N + size_b]
        null.append(mmd2(kpp[np.ix_(a, a)], kpp[np.ix_(b, b)], kpp[np.ix_(a, b)]))
    return np.quantile(null, 0.05), np.quantile(null, 0.95)


def compute(results, sets, reference, device):
    """Writes sc_sets.csv and sc_null.csv in the folder `results`."""
    for path, command in ((reference, "paper/kernel_evaluation/fetch.py"),
                          (Path(sets), "the commands of jobs.py --part sc")):
        if not Path(path).exists():
            raise SystemExit(f"{path} not found: run {command} first")
    kwargs = config.paper() | {"device": device}
    with np.load(reference) as r:
        reps = np.split(r["frames"], np.cumsum(r["lengths"])[:-1])
    kpp = gram(reps, **kwargs)
    p_self = np.diag(kpp).copy()
    kpp = kpp / np.sqrt(np.outer(p_self, p_self))
    off = ~np.eye(N, dtype=bool)
    rows = []
    for name, ann, tr in MODELS:
        p = paths(ann, tr)
        blocks, seeds = {}, {}
        for key, f in p.items():
            x, seeds[key] = load_set(Path(sets) / f)
            gx = gram(x, **kwargs)
            sx = np.diag(gx).copy()
            gxy = gram(x, reps, **kwargs)
            blocks[key] = (x, sx, gx / np.sqrt(np.outer(sx, sx)), gxy / np.sqrt(np.outer(sx, p_self)))
        for field in FIELDS:
            a, c = (field, "previous"), (field, "fresh")
            assert (seeds[a] == seeds[c]).all(), (name, field)
            kac = gram(blocks[a][0], blocks[c][0], **kwargs) / np.sqrt(np.outer(blocks[a][1], blocks[c][1]))
            ka, kc = blocks[a][2], blocks[c][2]
            # the same prior draw's pair is left out of the cross term too
            between = ka[off].mean() + kc[off].mean() - 2 * kac[off].mean()
            rows.append({"model": name, "field": field,
                         "mmd2_pdb_previous": mmd2(ka, kpp, blocks[a][3]),
                         "mmd2_pdb_current": mmd2(kc, kpp, blocks[c][3]), "mmd2_between": between})
    Path(results).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(Path(results) / "sc_sets.csv", index=False)
    null = [("50 against the other 479", *null_quantiles(kpp, len(kpp) - N)), ("50 against 50", *null_quantiles(kpp, N))]
    pd.DataFrame(null, columns=["comparison", "q05", "q95"]).to_csv(Path(results) / "sc_null.csv", index=False)


def table(results):
    """(the table, the caption's null band as lines) from sc_sets.csv and sc_null.csv; QFlow names ReQFlow's trained
    field."""
    if not (Path(results) / "sc_sets.csv").exists():
        raise SystemExit(f"{Path(results) / 'sc_sets.csv'} not found: run sc_sets.py mmd first")
    t = pd.read_csv(Path(results) / "sc_sets.csv")
    t.loc[(t["model"] == "ReQFlow") & (t["field"] == "trained"), "model"] = "QFlow"
    null = pd.read_csv(Path(results) / "sc_null.csv")
    caption = [f"MMD² of {r.comparison} reference backbones, 5th to 95th percentile: {r.q05:.4f} to {r.q95:.4f}"
               for r in null.itertuples()]
    return t.round(3), caption


def data_folder(argument=None):
    """The data folder: the argument, else the environment variable BACKBONE_DATA."""
    folder = argument or os.environ.get("BACKBONE_DATA")
    if not folder:
        raise SystemExit("give the data folder with --data or the environment variable BACKBONE_DATA")
    return Path(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("table", "mmd"))
    parser.add_argument("--data", help="data folder (default: $BACKBONE_DATA)")
    parser.add_argument("--out", type=Path, help="table: folder of the table (default DIR/figures)")
    parser.add_argument("--device", default=default_device(), choices=("cpu", "cuda"),
                        help="(default: cuda if pysiglib is built with CUDA)")
    args = parser.parse_args()
    data = data_folder(args.data)
    results = data / "results" / "solvers"
    if args.stage == "mmd":
        compute(results, data / "solvers" / "fidelity", data / "evaluation.npz", args.device)
    tab, caption = table(results)
    out = args.out or data / "figures"
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "solver_sc.csv", index=False)
    print("\n".join([tab.to_string(index=False), ""] + caption))


if __name__ == "__main__":
    main()
