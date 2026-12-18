"""MMD² of the sampled sets to the PDB reference set and to each other: tables model-sets and model-sets-scaling.

    python paper/model_evaluation/mmd.py [--data DIR] [--scaling whitening coordinate identity]

DIR (default $BACKBONE_DATA) holds evaluation.npz and calibration.npz, the reference chains and the calibration chains
written by paper/kernel_evaluation/fetch.py, and samples/<model>/<field>/, one folder a set with field 'annealed'
(annealed or noise-scaled) or 'trained', each with the set files the adapters write (npz with concatenated R, T and
lengths), read in name order; ReQFlow's set as trained is QFlow's, samples/qflow/trained. The other two inner products
are fitted on the calibration chains. Writes mmd_<scaling>.csv to
DIR/results/model_evaluation, where the table scripts read them, and with the whitened inner product also
mmd_to_trained.csv: the MMD² of each modified set to its set as trained.
"""

import argparse
import csv
import os
from dataclasses import replace
from pathlib import Path

import numpy as np

from backbone_signature_kernel import backbone, config, kernel

SETS = [("FoldFlow-Base", "annealed or noise-scaled", "ff1_base/annealed"),
        ("FoldFlow-OT", "annealed or noise-scaled", "ff1_ot/annealed"),
        ("FoldFlow-2", "annealed or noise-scaled", "ff2/annealed"),
        ("FrameFlow", "annealed or noise-scaled", "frameflow/annealed"),
        ("ReQFlow", "annealed or noise-scaled", "reqflow/annealed"),
        ("FrameDiff", "annealed or noise-scaled", "framediff/annealed"),
        ("FoldFlow-Base", "as trained", "ff1_base/trained"),
        ("FoldFlow-OT", "as trained", "ff1_ot/trained"),
        ("FoldFlow-2", "as trained", "ff2/trained"),
        ("FrameFlow", "as trained", "frameflow/trained"),
        ("ReQFlow", "as trained", "qflow/trained"),
        ("FrameDiff", "as trained", "framediff/trained")]
SET_SIZE, NULL_DRAWS, BOOTSTRAP_DRAWS, EXCHANGES, SEED, EXCHANGE_SEED = 256, 1000, 1000, 9999, 0, 2
SCALINGS = ("whitening", "coordinate", "identity")


def kernel_arguments(scaling, calibration):
    """Keyword arguments of the kernel functions: the paper's, or its configuration with another inner product fitted
    on the list of frames `calibration`."""
    if scaling == "whitening":
        return config.paper()
    return config.fit(calibration, replace(config.PAPER, scaling=scaling))[0]


def data_folder(argument=None):
    """The data folder: the argument, else the environment variable BACKBONE_DATA."""
    folder = argument or os.environ.get("BACKBONE_DATA")
    if not folder:
        raise SystemExit("give the data folder with --data or the environment variable BACKBONE_DATA")
    return Path(folder)


def reference_frames(path):
    """List of (N, 4, 4) frames of an npz with concatenated (sum N, 4, 4) `frames` and their `lengths`."""
    with np.load(path) as stored:
        return np.split(np.asarray(stored["frames"], float), np.cumsum(stored["lengths"])[:-1])


def set_frames(folder):
    """List of (N, 4, 4) frames of the set files in `folder`, in name order."""
    out = []
    for path in sorted(Path(folder).glob("*.npz")):
        with np.load(path) as d:
            out += backbone.frames_from_rotations(d["R"], d["T"], d["lengths"])
    return out


def cosine(g, self_a, self_b):
    """(n, m) g / sqrt(self_a self_b^T)."""
    return g / np.sqrt(np.outer(self_a, self_b))


def null_range(kpp, size=SET_SIZE, draws=NULL_DRAWS, seed=SEED):
    """5th and 95th percentile of MMD² between `size` reference chains and the others, over random splits."""
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(draws):
        i = rng.permutation(len(kpp))
        a, b = i[:size], i[size:]
        null.append(kernel.mmd2(kpp[np.ix_(a, a)], kpp[np.ix_(b, b)], kpp[np.ix_(a, b)]))
    return np.quantile(null, 0.05), np.quantile(null, 0.95)


def off_diagonal_mean(k, counts):
    """Mean of k over the pairs of different chains, chain i taken counts[i] times."""
    return (counts @ k @ counts - counts ** 2 @ np.diag(k)) / (counts.sum() ** 2 - (counts ** 2).sum())


def bootstrap_interval(kxx, kyy, kxy, draws=BOOTSTRAP_DRAWS, seed=SEED):
    """Half-width of the 95% bootstrap interval of MMD², 1.96 standard deviations over `draws` resamples of the chains
    of both sets with replacement."""
    rng = np.random.default_rng(seed)
    n, m = len(kxx), len(kyy)
    values = []
    for _ in range(draws):
        cx = np.bincount(rng.integers(n, size=n), minlength=n).astype(float)
        cy = np.bincount(rng.integers(m, size=m), minlength=m).astype(float)
        values.append(off_diagonal_mean(kxx, cx) + off_diagonal_mean(kyy, cy) - 2 * (cx @ kxy @ cy) / (n * m))
    return 1.96 * float(np.std(values, ddof=1))


def to_trained(kaa, ktt, kat, paired, draws=BOOTSTRAP_DRAWS, exchanges=EXCHANGES):
    """{'mmd2', 'mmd2_interval', 'exchange_5', 'exchange_95', 'exchanges_at_least'} of a modified set against its set
    as trained from their (n, n) normalised kernel matrices: MMD², the half-width of its 95% bootstrap interval, the
    5th and 95th percentile of MMD² over `exchanges` random exchanges of chains between the two sets, and how many
    exchanges reach the observed MMD². With `paired`, chain i of both sets comes from the same prior draw: the pairs
    of one draw are left out of the cross term, a resample takes both chains of a draw and an exchange swaps them."""
    n = len(kaa)

    def estimate(ca, ct):
        if paired:
            cross = (ca @ kat @ ct - (ca * ct) @ np.diag(kat)) / (ca.sum() * ct.sum() - (ca * ct).sum())
        else:
            cross = (ca @ kat @ ct) / (ca.sum() * ct.sum())
        return off_diagonal_mean(kaa, ca) + off_diagonal_mean(ktt, ct) - 2 * cross

    rng, values = np.random.default_rng(SEED), []
    for _ in range(draws):
        ca = np.bincount(rng.integers(n, size=n), minlength=n).astype(float)
        ct = ca if paired else np.bincount(rng.integers(n, size=n), minlength=n).astype(float)
        values.append(estimate(ca, ct))

    k = np.block([[kaa, kat], [kat.T, ktt]])
    np.fill_diagonal(k, 0)
    if paired:
        k[np.arange(n), np.arange(n) + n] = k[np.arange(n) + n, np.arange(n)] = 0

    def statistic(signs):
        x = signs > 0
        y = ~x
        pairs = x.sum() * y.sum() - (np.count_nonzero(x[:n] != x[n:]) if paired else 0)
        return (k[np.ix_(x, x)].sum() + k[np.ix_(y, y)].sum()) / (n * (n - 1)) - 2 * k[np.ix_(x, y)].sum() / pairs

    observed, rng, null = statistic(np.repeat([1, -1], n)), np.random.default_rng(EXCHANGE_SEED), []
    for _ in range(exchanges):
        if paired:
            flip = rng.choice([1, -1], size=n)
            null.append(statistic(np.concatenate([flip, -flip])))
        else:
            null.append(statistic(rng.permutation(np.repeat([1, -1], n))))
    one = np.ones(n)
    return {"mmd2": estimate(one, one), "mmd2_interval": 1.96 * float(np.std(values, ddof=1)),
            "exchange_5": np.quantile(null, 0.05), "exchange_95": np.quantile(null, 0.95),
            "exchanges_at_least": int((np.array(null) >= observed).sum())}


def normalised_set(folder, k):
    """(list of (N, 4, 4) frames, (n,) self-kernels, (n, n) normalised kernel matrix) of the set in `folder`."""
    x = set_frames(folder)
    if len(x) != SET_SIZE:
        raise ValueError(f"{folder}: {len(x)} chains, the null is drawn for {SET_SIZE}")
    gx = kernel.gram(x, **k)
    sx = np.diag(gx).copy()
    return x, sx, cosine(gx, sx, sx)


def mmd_rows(samples, reference, k, sets=SETS, label="", store=None):
    """[{'model', 'setting', 'mmd2', 'mmd2_interval', 'null_5', 'null_95'}] of each set of `sets` in `samples` against
    `reference`, with the kernel arguments `k`; each set's normalised_set is kept in the dict `store` if given."""
    gpp = kernel.gram(reference, **k)
    p_self = np.diag(gpp).copy()
    kpp = cosine(gpp, p_self, p_self)
    null_5, null_95 = null_range(kpp)
    rows = []
    for model, setting, folder in sets:
        x, sx, kxx = normalised_set(Path(samples) / folder, k)
        if store is not None:
            store[folder] = x, sx, kxx
        kxy = cosine(kernel.gram(x, reference, **k), sx, p_self)
        rows.append({"model": model, "setting": setting, "mmd2": kernel.mmd2(kxx, kpp, kxy),
                     "mmd2_interval": bootstrap_interval(kxx, kpp, kxy), "null_5": null_5, "null_95": null_95})
        print(f"{label} {model} {setting}: {rows[-1]['mmd2']:.4f} ± {rows[-1]['mmd2_interval']:.4f}", flush=True)
    return rows


def to_trained_rows(samples, k, sets=SETS, store=None):
    """[{'model', 'paired', and the entries of to_trained}] of each modified set of `sets` against the set as trained
    of the same model, with the kernel arguments `k`; sets are taken from the dict `store` where it has them."""
    store = {} if store is None else store
    trained = {model: folder for model, setting, folder in sets if setting == "as trained"}
    rows = []
    for model, setting, folder in sets:
        if setting == "as trained":
            continue
        for f in (folder, trained[model]):
            if f not in store:
                store[f] = normalised_set(Path(samples) / f, k)
        (a, sa, kaa), (t, st, ktt) = store[folder], store[trained[model]]
        paired = Path(folder).parent == Path(trained[model]).parent
        rows.append({"model": model, "paired": paired,
                     **to_trained(kaa, ktt, cosine(kernel.gram(a, t, **k), sa, st), paired)})
        print(f"{model} to as trained: {rows[-1]['mmd2']:.4f} ± {rows[-1]['mmd2_interval']:.4f}, exchanges 95th "
              f"percentile {rows[-1]['exchange_95']:.4f}, {rows[-1]['exchanges_at_least']} of {EXCHANGES} reach it",
              flush=True)
    return rows


def write(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="data folder (default: $BACKBONE_DATA)")
    parser.add_argument("--scaling", nargs="+", choices=SCALINGS, default=["whitening"])
    args = parser.parse_args()
    data = data_folder(args.data)
    for path, command in ((data / "evaluation.npz", "paper/kernel_evaluation/fetch.py"),
                          (data / "calibration.npz", "paper/kernel_evaluation/fetch.py"),
                          (data / "samples", "the commands of paper/solvers/curves/jobs.py --part models")):
        if not path.exists():
            raise SystemExit(f"{path} not found: run {command} first")
    reference, calibration = reference_frames(data / "evaluation.npz"), reference_frames(data / "calibration.npz")
    results = data / "results" / "model_evaluation"
    for scaling in args.scaling:
        k, store = kernel_arguments(scaling, calibration), {}
        write(mmd_rows(data / "samples", reference, k, label=scaling, store=store), results / f"mmd_{scaling}.csv")
        if scaling == "whitening":
            write(to_trained_rows(data / "samples", k, store=store), results / "mmd_to_trained.csv")


if __name__ == "__main__":
    main()
