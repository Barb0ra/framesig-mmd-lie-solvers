"""Kernel matrices of the evaluation chains and of their perturbed copies.

    python paper/kernel_evaluation/kernels.py [--data DIR] [--device cpu|cuda] [--ablation] [TAG ...]

Writes DIR/grams/<configuration name>/P.npy (the evaluation chains), <tag>.npy (a pool of perturbations.py) and
P__<tag>.npy (rows the evaluation chains), cosine-normalised and stored as float32, with the self-kernels P_self.npy
and <tag>_self.npy beside them, and mode_collapse_copies.npy, the matrix of the table of noised copies. The pools with
missing residues are solved at dyadic order 3 (MISSING_ORDER), together with the evaluation chains they are tested
against, in the folder of the same configuration at that order. The paper's configuration is read from the package;
--ablation computes the configurations of the hyperparameter table, fitted on DIR/calibration.npz, on the pools of the
strengths the table uses. Blocks already stored are skipped. The device is cuda if pysiglib is built with CUDA and
torch sees a GPU, cpu otherwise.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from backbone_signature_kernel import config, kernel

from fetch import data_folder, load
from perturbations import COPIES, tags

PAPER = config.PAPER
ABLATION = [replace(PAPER, eps=1e-2), replace(PAPER, eps=1e-4), replace(PAPER, path_length=9.0),
            replace(PAPER, path_length=17.0), replace(PAPER, scaling="coordinate"), replace(PAPER, scaling="identity"),
            replace(PAPER, radial=None), replace(PAPER, radial=1.0), replace(PAPER, normalisation="tensor"),
            replace(PAPER, time=0.125), replace(PAPER, time=0.5), replace(PAPER, length_exponent=0.0),
            replace(PAPER, length_exponent=1.0), replace(PAPER, centre=False)]
ABLATION_TAGS = ["peptide_bond_0.03", "peptide_angles_0.75", "broken_1", "coordinate_noise_0.2", "torsion_noise_1.5",
                 "frame_rotation_14"]
ABLATION_COPIES = 2  # 50 distinct proteins in a set of 100 need two copies of each
MISSING_ORDER = 3


def missing_name(variant):
    """Name of the folder of a configuration's blocks of the pools with missing residues."""
    return replace(variant, dyadic_order=MISSING_ORDER).name


def psi(t, c, a=1.0):
    """psi of self-kernels t: t up to C, then C + (C / a)(1 - (C / t)^a)."""
    t = np.asarray(t, dtype=float)
    return np.where(t <= c, t, c + c / a * (1 - (c / t) ** a))


def tensor_factors(frames, kw, c, rtol=1e-4):
    """(M,) factors lambda_i with k(lambda_i x_i, lambda_i x_i) = psi(k(x_i, x_i)) to `rtol`, by bisection on
    log lambda; a path already at its target gets factor 1."""
    pairs = {key: value for key, value in kw.items() if key not in ("bin", "chunk")}
    targets = psi(kernel.kernel_pairs(frames, frames, **pairs), c)

    def self_kernels(log_factors, index):
        chains = [frames[i] for i in index]
        return kernel.kernel_pairs(chains, chains, factors=np.exp(log_factors), **pairs)

    factors = np.ones(len(frames))
    todo = np.flatnonzero(~(np.abs(self_kernels(np.zeros(len(frames)), np.arange(len(frames))) - targets) <= rtol * targets))
    low, high = np.full(len(frames), -1.0), np.full(len(frames), 1.0)
    for bound, step, outside in ((low, -1.0, lambda k, t: ~(k < t)), (high, 1.0, lambda k, t: k < t)):
        index = todo  # widen until low's self-kernel is below the target and high's is not
        while len(index := index[outside(self_kernels(bound[index], index), targets[index])]):
            bound[index] += step
            if np.abs(bound).max() > 50:
                raise RuntimeError("no factor within exp(+-50) reaches the target")
    index = todo
    for _ in range(100):
        if not len(index):
            return factors
        middle = (low[index] + high[index]) / 2
        k = self_kernels(middle, index)
        done = np.abs(k - targets[index]) <= rtol * targets[index]
        factors[index[done]] = np.exp(middle[done])
        above = ~(k < targets[index])  # a non-finite kernel counts as above
        high[index[above]], low[index[~above]] = middle[above], middle[~above]
        index = index[~done]
    raise RuntimeError(f"bisection did not reach rtol {rtol} for {len(index)} paths")


def own(frames, kw, tensor_c):
    """(the stored kernel matrix of a list of frames, its self-kernels or, with the tensor normalisation, factors)."""
    if tensor_c is not None:
        f = tensor_factors(frames, kw, tensor_c)
        g = kernel.gram(frames, **kw, factors_x=f)
        return g, f
    g = kernel.gram(frames, **kw)
    d = np.diag(g).copy()
    return g / np.sqrt(np.outer(d, d)), d


def run(folder, grams, name, kw, tensor_c, wanted, copies):
    """Stores the blocks of P, of every pool in `wanted` and of the table of noised copies with `copies` copies."""
    out = grams / name
    out.mkdir(parents=True, exist_ok=True)
    side = "factors" if tensor_c is not None else "self"
    p = load(folder / "evaluation.npz")["frames"]
    if not (out / "P.npy").exists():
        g, d = own(p, kw, tensor_c)
        np.save(out / f"P_{side}.npy", d)
        np.save(out / "P.npy", g.astype(np.float32))
    dp = np.load(out / f"P_{side}.npy")
    for tag in wanted:
        if (out / f"P__{tag}.npy").exists():
            continue
        e = load(folder / "pools" / f"{tag}.npz")["frames"]
        g, de = own(e, kw, tensor_c)
        np.save(out / f"{tag}_{side}.npy", de)
        np.save(out / f"{tag}.npy", g.astype(np.float32))
        if tensor_c is not None:
            cross = kernel.gram(p, e, **kw, factors_x=dp, factors_y=de)
        else:
            cross = kernel.gram(p, e, **kw) / np.sqrt(np.outer(dp, de))
        np.save(out / f"P__{tag}.npy", cross.astype(np.float32))
        print(name, tag, flush=True)
    if copies and not (out / "mode_collapse_copies.npy").exists():
        table = load(folder / "pools" / "mode_collapse_copies.npz")["frames"]
        frames = [f for row, f in enumerate(table) if row % COPIES < copies]
        g, d = own(frames, kw, tensor_c)
        np.save(out / f"mode_collapse_copies_{side}.npy", d)
        np.save(out / "mode_collapse_copies.npy", g.astype(np.float32))
        print(name, "mode_collapse_copies", flush=True)


def default_device():
    """'cuda' if pysiglib is built with CUDA and torch sees a GPU, 'cpu' otherwise."""
    try:
        import pysiglib
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if getattr(pysiglib, "BUILT_WITH_CUDA", False) and torch.cuda.is_available() else "cpu"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tags", nargs="*", help="pools (default: every pool, or the ablation's with --ablation)")
    parser.add_argument("--data", help="data folder (default: $BACKBONE_DATA)")
    parser.add_argument("--grams", type=Path, help="folder of the kernel matrices (default DIR/grams)")
    parser.add_argument("--device", default=default_device(), choices=("cpu", "cuda"), help="(default: cuda if available)")
    parser.add_argument("--ablation", action="store_true", help="the configurations of the hyperparameter table")
    args = parser.parse_args()
    folder = data_folder(args.data)
    grams = args.grams or folder / "grams"
    if not args.ablation:
        jobs = [(PAPER, config.paper(), None, args.tags or tags(), COPIES)]
    else:
        calibration = load(folder / "calibration.npz")["frames"]
        jobs = ((variant, *config.fit(calibration, variant), args.tags or ABLATION_TAGS, ABLATION_COPIES)
                for variant in ABLATION)
    for variant, kw, fitted, wanted, copies in jobs:
        kw, tensor_c = kw | {"device": args.device}, fitted["tensor_c"] if fitted else None
        missing = [tag for tag in wanted if tag.startswith("broken")]
        run(folder, grams, variant.name, kw, tensor_c, [tag for tag in wanted if tag not in missing], copies)
        if missing:
            run(folder, grams, missing_name(variant), kw | {"dyadic_order": MISSING_ORDER}, tensor_c, missing, 0)


if __name__ == "__main__":
    main()
