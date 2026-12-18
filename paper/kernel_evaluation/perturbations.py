"""Perturbed copies of the evaluation chains, and the pools of them the kernel evaluation tests.

    python paper/kernel_evaluation/perturbations.py [--data DIR] [TAG ...]

Reads DIR/evaluation.npz (fetch.py) and writes DIR/pools/<tag>.npz (concatenated `frames`, `lengths`), one pool per
backbone edit and strength, tag = f"{edit}_{strength:g}", and DIR/pools/mode_collapse_copies.npz, the table of noised
copies of every chain (row = chain * COPIES + copy).
"""

import argparse
from multiprocessing import Pool

import numpy as np

from backbone_signature_kernel import backbone, se3

from fetch import atomically, data_folder, load, require

EDITS = {"broken": [1, 2, 4], "peptide_bond": [0.01, 0.02, 0.03, 0.04, 0.05, 0.1, 0.2, 0.5],
         "peptide_angles": [0.25, 0.5, 0.75, 1, 1.5, 2.5, 5, 10, 20],
         "frame_rotation": [1, 2, 5, 10, 12, 14, 16, 18, 20, 40],
         "torsion_noise": [0.1, 0.25, 0.35, 0.5, 1, 1.5, 2, 3, 5, 10, 20, 60],
         "coordinate_noise": [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]}
DEGREES = ("torsion_noise", "peptide_angles", "frame_rotation")  # strengths in degrees
EDIT_SEED, FAMILY = 11, {"torsion_noise": 0, "peptide_bond": 1, "peptide_angles": 2, "frame_rotation": 5}
BROKEN_SEED, BROKEN_MAX, COORDINATE_SEED = 5509, 8, 5512
COLLAPSE_SEED, COLLAPSE_DEGREES, COPIES = 5510, 1.0, 10


def rotate_frames(frames, angle, rng):
    """(N, 4, 4) frames each turned by `angle` about a random axis through its own CA."""
    axes = rng.normal(size=(len(frames), 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    return frames @ se3.exp(np.concatenate([np.zeros((len(axes), 3)), angle * axes], axis=1))


def edit_internal(frames, family, strength, rng):
    """(N, 4, 4) frames rebuilt from internal coordinates changed by `family` and posed on the first frame: torsion
    noise N(0, strength^2) on phi and psi, or C-N bonds, or CA-C-N and C-N-CA angles, longer or wider by `strength`."""
    angles, c_n, ca_c_n, c_n_ca, omega = backbone.internal_coordinates(backbone.atoms(frames))
    if family == "torsion_noise":
        angles = angles + strength * rng.normal(size=angles.shape)
    elif family == "peptide_bond":
        c_n = c_n + strength
    elif family == "peptide_angles":
        ca_c_n, c_n_ca = ca_c_n + strength, c_n_ca + strength
    else:
        raise ValueError(f"unknown family {family!r}")
    edited = backbone.frames(backbone.build(angles, c_n, ca_c_n, c_n_ca, omega))
    return se3.left_multiply(frames[0] @ se3.inverse(edited[0]), edited)


def edit(frames, key, s, index):
    """(M, 4, 4) copy of the chain with pool index `index` under edit `key` at strength `s`."""
    if key == "coordinate_noise":  # Gaussian noise on the CA positions, every frame keeps its orientation
        new = frames.copy()
        new[:, :3, 3] += s * np.random.default_rng([COORDINATE_SEED, index]).normal(size=(len(frames), 3))
        return new
    if key == "broken":  # residues start .. start + s - 1 deleted
        start = int(np.random.default_rng([BROKEN_SEED, index]).integers(1, len(frames) - BROKEN_MAX))
        return frames[np.r_[0:start, start + s:len(frames)]]
    strength = np.radians(s) if key in DEGREES else s
    rng = np.random.default_rng([EDIT_SEED, FAMILY[key], index])
    if key == "frame_rotation":
        return rotate_frames(frames, strength, rng)
    return edit_internal(frames, key, strength, rng)


def noised_copy(frames, index, copy):
    """(N, 4, 4) copy `copy` of a chain in the table of repeated proteins: 1 degree of torsion noise."""
    rng = np.random.default_rng([COLLAPSE_SEED, index, copy])
    return edit_internal(frames, "torsion_noise", np.radians(COLLAPSE_DEGREES), rng)


def tags():
    return [f"{key}_{s:g}" for key, strengths in EDITS.items() for s in strengths]


def parse(tag):
    """(edit, strength) of a tag."""
    key, s = tag.rsplit("_", 1)
    return key, next(v for v in EDITS[key] if f"{v:g}" == s)


def _one(job):
    frames, key, s, index = job
    return edit(frames, key, s, index) if key != "copies" else noised_copy(frames, index, s)


def save(path, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    atomically(np.savez, path, frames=np.concatenate(frames), lengths=np.array([len(f) for f in frames]))


def build(folder, wanted, jobs=None):
    """Builds the pools in `wanted` with `jobs` worker processes (default: one a core)."""
    chains = load(require(folder / "evaluation.npz", "fetch.py"))
    index = chains["pool_index"]
    with Pool(jobs) as workers:
        for tag in wanted:
            path = folder / "pools" / f"{tag}.npz"
            if path.exists():
                continue
            if tag == "mode_collapse_copies":
                todo = [(f, "copies", c, i) for f, i in zip(chains["frames"], index) for c in range(COPIES)]
            else:
                key, s = parse(tag)
                todo = [(f, key, s, i) for f, i in zip(chains["frames"], index)]
            save(path, workers.map(_one, todo, chunksize=8))
            print("pool", tag, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tags", nargs="*", help="pools to build (default: every edit and the noised copies)")
    parser.add_argument("--data", help="data folder (default: $BACKBONE_DATA)")
    args = parser.parse_args()
    build(data_folder(args.data), args.tags or tags() + ["mode_collapse_copies"])


if __name__ == "__main__":
    main()
