"""The kernel's results of the evaluation from the kernel matrices of kernels.py.

    python paper/kernel_evaluation/results.py [--data DIR] [--grams FOLDER]

Writes results.csv, response_single_draw.csv, sample_size.csv and hyperparameters.csv to DIR/results/kernel_evaluation.
The pools with missing residues are tested on their kernel matrices at dyadic order 3 (kernels.py), against null
pairs of the evaluation chains solved at order 3 too.
"""

import argparse
import csv
from functools import cache
from pathlib import Path

import numpy as np

import twosample as T
from fetch import data_folder, load, require
from kernels import ABLATION, PAPER, missing_name
from perturbations import EDITS

SELECTIONS = {"length_spread": [10, 8, 7, 6, 5], "helix": [0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.18],
              "compact": [0.2, 0.3, 0.4, 0.5, 0.6]}
COLLAPSE = [50, 35, 25, 20, 10, 5, 3]  # distinct proteins in a set of repeated proteins
EXPERIMENTS = ["length_spread", "broken", "peptide_bond", "peptide_angles", "helix", "compact", "mode_collapse",
               "frame_rotation", "torsion_noise", "coordinate_noise"]
STRENGTHS = SELECTIONS | EDITS | {"mode_collapse": COLLAPSE}
N_NULL, N_FP, COLLAPSE_NULL = 5000, 500, 1000
SIZES = [25, 50, 100, 150]
SINGLE_DRAW = {"broken": [1, 2, 4], "peptide_bond": [0.02, 0.03, 0.04, 0.05, 0.1, 0.2, 0.5],
               "peptide_angles": [0.5, 0.75, 1, 1.5, 2.5, 5, 10, 20], "frame_rotation": [5, 10, 12, 14, 16, 18, 20],
               "torsion_noise": [0.25, 0.35, 0.5, 1, 1.5, 2, 3, 5], "coordinate_noise": [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]}
ABLATION_STRENGTH = {"length_spread": 6, "broken": 1, "peptide_bond": 0.03, "peptide_angles": 0.75, "helix": 0.08,
                     "compact": 0.5, "mode_collapse": 50, "frame_rotation": 14, "torsion_noise": 1.5, "coordinate_noise": 0.2}
SINGLE_DRAW_SET = Path(__file__).resolve().parents[1] / "data" / "single_draw_set.txt"


class Chains:
    """The evaluation chains: lengths, helix and strand shares of their letters, and CA radii of gyration."""

    def __init__(self, path):
        chains = load(path)
        letters = [str(s) for s in chains["ss"]]
        self.index = chains["pool_index"]
        self.size = len(letters)
        self.lengths = np.array([len(f) for f in chains["frames"]], float)
        self.helix = np.array([s.count("H") / len(s) for s in letters])
        self.strand = np.array([s.count("E") / len(s) for s in letters])
        ca = [f[:, :3, 3] for f in chains["frames"]]
        self.gyration = np.array([np.sqrt(np.mean(np.sum((c - c.mean(0)) ** 2, axis=1))) for c in ca])


class Grams:
    """The stored kernel matrices of one configuration, as float64; those of the pools with missing residues from
    the folder `missing`."""

    def __init__(self, folder, size, tensor=False, missing=None):
        self.folder, self.size, self.tensor = Path(folder), size, tensor
        self.missing = Grams(missing, size, tensor) if missing else None

    def block(self, name):
        return np.asarray(np.load(self.folder / f"{name}.npy", mmap_mode="r"), float)

    @cache
    def untouched(self):
        return self.block("P")

    def joint(self, tag):
        """(2R, 2R) [[P, P x edit], [edit x P, edit]]."""
        if self.missing and tag.startswith("broken"):
            return self.missing.joint(tag)
        cross = self.block(f"P__{tag}")
        return np.block([[self.untouched(), cross], [cross.T, self.block(tag)]])

    @cache
    def table(self):
        """(kernel matrix of the table of noised copies, copies per chain)."""
        path = next(p for p in sorted(self.folder.glob("mode_collapse_copies*.npy"))
                    if not p.stem.endswith(("_self", "_factors")))
        K = np.load(path, mmap_mode="r")
        return K, len(K) // self.size

    def usable(self, K):
        """Finite and, with the cosine normalisation, |k| <= 1 up to float32 rounding."""
        return bool(np.isfinite(K).all() and (self.tensor or np.abs(K).max() <= 1 + 1e-3))


def exponent_of(chains, key, s):
    """(beta, exponent (R,)) of a change of set composition at strength s."""
    h, L = chains.helix, chains.lengths
    tag = f"{key}-{s}"
    if key == "helix":  # rise of the mean helix share
        return T.calibrate(h[:, None], np.array([float(s)]), tag)
    if key == "compact":  # radius of gyration down by s SD, helix share and length held
        g = chains.gyration
        return T.calibrate(np.column_stack([g, h, L]), np.array([-s * g.std(), 0, 0]), tag)
    if key == "length_spread":  # mean squared distance from 100 residues down to s^2, helix and strand share held
        d2 = (L - 100) ** 2
        return T.calibrate(np.column_stack([d2, h, chains.strand]), np.array([s ** 2 - d2.mean(), 0, 0]), tag)
    raise KeyError(key)


def null(grams, n=T.N_SET):
    """{null (5000,), fp (500,)} MMD² of null pairs of sets of n."""
    tag = "" if n == T.N_SET else f"-n{n}"
    K = grams.untouched()
    return {"null": T.mmd2(K, *T.pairs(N_NULL, grams.size, "null-full" + tag, n)),
            "fp": T.mmd2(K, *T.pairs(N_FP, grams.size, "fp-full" + tag, n))}


def experiment_grams(grams, key):
    """The kernel matrices an experiment is tested on, and its null pairs drawn from: those at dyadic order 3 for the
    pools with missing residues, the configuration's own otherwise."""
    return grams.missing if key == "broken" and grams.missing else grams


def baselines(grams):
    """{experiment: {null, fp}} the null pairs each experiment is tested against."""
    shared, collapse, missing = null(grams), collapse_null(grams), null(experiment_grams(grams, "broken"))
    return {key: collapse if key == "mode_collapse" else missing if key == "broken" else shared for key in EXPERIMENTS}


def collapse_null(grams):
    """{null (1000,), fp (500,)} MMD² of pairs of two sets of noised copies."""
    K, copies = grams.table()
    return {"null": T.collapse_mmd2(K, copies, *T.copy_pairs(COLLAPSE_NULL, "null-collapse", grams.size)),
            "fp": T.collapse_mmd2(K, copies, *T.copy_pairs(N_FP, "fp-collapse", grams.size))}


def summary(values, base):
    """{power, low, high, false_positive_rate, ...} of test values against a null."""
    hit, fp = T.rejected(values, base["null"]), T.rejected(base["fp"], base["null"])
    thr, med = T.threshold(base["null"]), float(np.median(base["null"]))
    p, lo, hi = T.wilson(int(hit.sum()), len(hit))
    return dict(power=p, low=lo, high=hi, false_positive_rate=fp.mean(), mean_value=values.mean(), null_median=med,
                threshold=thr, response=(values.mean() - med) / (thr - med) if thr > med else np.nan)


def test_values(grams, key, s, x, y, chosen):
    """(200,) MMD² of the test pairs of an experiment at strength s, NaN where the kernel matrix is not usable; None
    where the table of noised copies is too small."""
    if key in SELECTIONS:
        return T.mmd2(grams.untouched(), x, chosen[(key, s)])
    if key == "mode_collapse":
        K, copies = grams.table()
        if -(-T.N_SET // s) > copies:
            return None
        if not grams.usable(np.asarray(K)):
            return np.full(T.N_TEST, np.nan)
        return T.collapse_mmd2(K, copies, *T.collapse_pairs(s, T.N_TEST, "test", grams.size))
    K = grams.joint(f"{key}_{s:g}")
    return T.mmd2(K, x, y + grams.size) if grams.usable(K) else np.full(T.N_TEST, np.nan)


def selections(chains, x):
    """{(experiment, strength): (200, 100) second sets of the test pairs} of the changes of set composition."""
    return {(key, s): T.selected_pairs(x, exponent_of(chains, key, s)[1], f"{key}-{s}")
            for key, strengths in SELECTIONS.items() for s in strengths}


def main_rows(grams, x, y, chosen, bases):
    rows = []
    for key in EXPERIMENTS:
        for s in STRENGTHS[key]:
            values = test_values(grams, key, s, x, y, chosen)
            if values is None:
                continue
            row = dict(experiment=key, strength=str(s), metric="kernel", kind="tested")
            if not np.isnan(values).all():
                row |= summary(values, bases[key])
            rows.append(row)
    return rows


def single_draw_rows(grams, bases, pool_index):
    """Every edit on one pair of sets: the edited copies of the fixed set against untouched chains outside it."""
    position = {int(i): r for r, i in enumerate(pool_index)}
    chains = np.array([position[int(line)] for line in SINGLE_DRAW_SET.read_text().split()])
    rows = []
    for key, strengths in SINGLE_DRAW.items():
        med, thr = float(np.median(bases[key]["null"])), T.threshold(bases[key]["null"])
        first = T.rng("single-draw-first-uniform", key).permutation(np.setdiff1d(np.arange(grams.size), chains))[:T.N_SET]
        values = {0: T.mmd2(experiment_grams(grams, key).untouched(), first[None], chains[None])[0]}
        for s in strengths:
            K = grams.joint(f"{key}_{s:g}")
            if grams.usable(K):
                values[s] = T.mmd2(K, first[None], (chains + grams.size)[None])[0]
        start = (values[0] - med) / (thr - med)
        for s, v in values.items():
            response = (v - med) / (thr - med)
            rows.append(dict(experiment=key, strength=str(s), metric="kernel", value=v, null_median=med, threshold=thr,
                             response=response, response_from_untouched=response - start))
    return rows


def size_rows(grams):
    rows = []
    for n in SIZES:
        base = null(grams, n)
        fp = T.rejected(base["fp"], base["null"])
        rows.append(dict(n=n, metric="kernel", false_positive_rate=fp.mean(), null_median=np.median(base["null"]),
                         null_q05=np.quantile(base["null"], 0.05), null_q95=np.quantile(base["null"], 0.95),
                         threshold=T.threshold(base["null"])))
    return rows


def hyper_rows(folder, paper_grams, x, y, chosen, main):
    """One row per configuration of the ablation and experiment, at the strengths of the table."""
    rows = []
    for key, s in ABLATION_STRENGTH.items():
        used = next(r for r in main if r["experiment"] == key and r["strength"] == str(s))
        rows.append(dict(configuration=PAPER.name, experiment=key, strength=str(s),
                         **{k: used[k] for k in ("power", "low", "high", "false_positive_rate", "threshold", "mean_value")}))
        for variant in ABLATION:
            grams = Grams(folder / variant.name, paper_grams.size, variant.normalisation == "tensor",
                          folder / missing_name(variant))
            base = collapse_null(grams) if key == "mode_collapse" else null(experiment_grams(grams, key))
            values = test_values(grams, key, s, x, y, chosen)
            row = dict(configuration=variant.name, experiment=key, strength=str(s))
            if not np.isnan(values).all():
                p, lo, hi = T.wilson(int(T.rejected(values, base["null"]).sum()), T.N_TEST)
                row |= dict(power=p, low=lo, high=hi, false_positive_rate=T.rejected(base["fp"], base["null"]).mean(),
                            threshold=T.threshold(base["null"]), mean_value=values.mean())
            rows.append(row)
    return rows


def write(path, columns, rows):
    """Writes rows with numbers to 6 significant digits, NaN as empty."""
    def text(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.6g}"
        return v

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, columns, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows({k: text(v) for k, v in row.items()} for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="data folder (default: $BACKBONE_DATA)")
    parser.add_argument("--grams", type=Path, help="folder of the kernel matrices (default DIR/grams)")
    parser.add_argument("--no-ablation", action="store_true", help="leave out the hyperparameter table")
    args = parser.parse_args()
    folder = data_folder(args.data)
    grams_folder, out = args.grams or folder / "grams", folder / "results" / "kernel_evaluation"
    chains = Chains(require(folder / "evaluation.npz", "fetch.py"))
    grams = Grams(require(grams_folder / PAPER.name, "kernels.py"), chains.size, missing=grams_folder / missing_name(PAPER))
    x, y = T.pairs(T.N_TEST, chains.size, "test")
    chosen = selections(chains, x)
    bases = baselines(grams)
    main_table = main_rows(grams, x, y, chosen, bases)
    columns = ["experiment", "strength", "metric", "kind", "power", "low", "high", "false_positive_rate", "response",
               "mean_value", "null_median", "threshold"]
    write(out / "results.csv", columns, main_table)
    write(out / "response_single_draw.csv", ["experiment", "strength", "metric", "response", "value", "null_median",
                                             "threshold", "response_from_untouched"],
          single_draw_rows(grams, bases, chains.index))
    write(out / "sample_size.csv", ["n", "metric", "null_median", "null_q05", "null_q95", "threshold", "false_positive_rate"],
          size_rows(grams))
    if not args.no_ablation:
        write(out / "hyperparameters.csv", ["configuration", "experiment", "strength", "power", "low", "high",
                                            "false_positive_rate", "threshold", "mean_value"],
              hyper_rows(grams_folder, grams, x, y, chosen, main_table))
    print("wrote", out)


if __name__ == "__main__":
    main()
