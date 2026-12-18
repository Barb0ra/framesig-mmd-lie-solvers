"""Residue frames of protein backbones from N, CA, C coordinates or structure files, and ideal backbone geometry.

Lengths in angstrom, angles in radians. The frame of a residue has its origin at CA, first axis along CA-C and second
axis in the plane of N, CA, C.
"""

from __future__ import annotations

import warnings

import numpy as np

from .se3 import make_transform

N_CA, CA_C, C_N = 1.458, 1.525, 1.329  # bond lengths (Engh and Huber)
N_CA_C, CA_C_N, C_N_CA = np.radians([111.2, 116.2, 121.7])  # bond angles
OMEGA = np.pi
REFERENCE = np.array([N_CA * np.array([np.cos(N_CA_C), np.sin(N_CA_C), 0]), [0, 0, 0], [CA_C, 0, 0]])  # N, CA, C
STANDARD = ("ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
            "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL")


def frames(atoms: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """(N, 4, 4) frames of (N, 3, 3) N, CA, C positions.

    With an (N, 3) `mask`, a residue missing any of its three atoms takes the frame of the complete residue before
    it, or after it at the start of the chain.
    """
    atoms = np.asarray(atoms)
    if mask is not None:
        complete = np.asarray(mask, dtype=bool).all(axis=1)
        if not complete.any():
            raise ValueError("no complete residue")
        k = np.maximum.accumulate(np.where(complete, np.arange(len(atoms)), -1))
        k[k < 0] = np.argmax(complete)
        atoms = atoms[k]
    atoms = atoms.astype(np.float64)
    n, ca, c = atoms[:, 0], atoms[:, 1], atoms[:, 2]
    e1 = (c - ca) / np.linalg.norm(c - ca, axis=1, keepdims=True)
    e2 = (n - ca) - np.sum((n - ca) * e1, axis=1, keepdims=True) * e1
    e2 /= np.linalg.norm(e2, axis=1, keepdims=True)
    return make_transform(np.stack([e1, e2, np.cross(e1, e2)], axis=-1), ca)


def read_structure(path):
    """biotite AtomArray of the first model of a PDB or mmCIF file, possibly gzipped, all alternative locations."""
    import gzip
    import io

    from biotite.structure.io import pdb, pdbx

    path = str(path)
    with (gzip.open if path.endswith(".gz") else open)(path, "rt") as f:
        text = io.StringIO(f.read())
    options = {"model": 1, "altloc": "all", "extra_fields": ["occupancy"]}
    if path.removesuffix(".gz").endswith((".cif", ".mmcif")):
        return pdbx.get_structure(pdbx.CIFFile.read(text), **options)
    return pdb.PDBFile.read(text).get_structure(**options)


def residue_starts(chain) -> np.ndarray:
    """Indices where the residues of a one-chain AtomArray start, and its length: a new residue begins when the residue
    number or insertion code changes. Not the name: the alternative residues of a point mutation (microheterogeneity)
    share one number, and biotite before 1.3 split them into two residues, which changed the length of such chains."""
    change = (chain.res_id[1:] != chain.res_id[:-1]) | (chain.ins_code[1:] != chain.ins_code[:-1])
    return np.concatenate(([0], np.flatnonzero(change) + 1, [len(chain)]))


def atoms_from_file(path, chain: str | None = None, centre: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3, 3) float32 N, CA, C positions and their (N, 3) mask from a PDB or mmCIF file, possibly gzipped.

    The first model is read, its chains in order of appearance (only `chain` if given), and the residues from the
    first to the last standard amino acid are kept. Of alternative locations, each atom keeps the one with the
    highest occupancy, the first on ties. With `centre`, each chain is moved by minus the mean CA position of its
    residues, as in the preprocessing of FrameDiff, which the paper's PDB chains went through.
    """
    structure = read_structure(path)
    if chain is not None:
        structure = structure[structure.chain_id == chain]
    atoms, mask, standard, protein_chains = [], [], [], 0
    for name in dict.fromkeys(structure.chain_id):
        part = structure[structure.chain_id == name]
        starts = residue_starts(part)
        positions, present = np.zeros((len(starts) - 1, 3, 3)), np.zeros((len(starts) - 1, 3), dtype=bool)
        first = len(standard)
        for row, (start, stop) in enumerate(zip(starts[:-1], starts[1:])):
            residue = part[start:stop]
            standard.append(residue.res_name[0] in STANDARD)
            for column, atom in enumerate(("N", "CA", "C")):
                candidates = np.flatnonzero(residue.atom_name == atom)
                if len(candidates):
                    best = candidates[np.argmax(residue.occupancy[candidates])]  # argmax keeps the first on ties
                    positions[row, column], present[row, column] = residue.coord[best], True
        protein_chains += any(standard[first:])
        if centre:
            positions = positions - np.sum(positions[:, 1], axis=0) / (np.sum(present[:, 1]) + 1e-5)
        atoms.append(positions * present[..., None])
        mask.append(present)
    standard = np.flatnonzero(standard)
    if not len(standard):
        raise ValueError(f"no standard amino acid in {path}")
    if protein_chains > 1:
        warnings.warn(f"{path} has {protein_chains} protein chains, read as one path with a jump between chains, for "
                      "which the kernel can be NaN or zero: pass chain='A' (a chain id) to read a single chain",
                      stacklevel=2)
    span = slice(standard[0], standard[-1] + 1)
    return np.concatenate(atoms)[span].astype(np.float32), np.concatenate(mask)[span]


def frames_from_file(path, chain: str | None = None, centre: bool = False) -> np.ndarray:
    """(N, 4, 4) frames of a PDB or mmCIF file, read as by `atoms_from_file`."""
    return frames(*atoms_from_file(path, chain, centre))


def frames_from_rotations(R: np.ndarray, T: np.ndarray, lengths) -> list[np.ndarray]:
    """List of (N, 4, 4) frames from concatenated (sum N, 3, 3) R and (sum N, 3) T, R made orthonormal by SVD."""
    u, _, vt = np.linalg.svd(np.asarray(R, float))
    g = np.tile(np.eye(4), (len(T), 1, 1))
    g[:, :3, :3], g[:, :3, 3] = u @ vt, T
    return np.split(g, np.cumsum(lengths)[:-1])


def atoms(frames: np.ndarray) -> np.ndarray:
    """(N, 3, 3) N, CA, C positions that (N, 4, 4) frames carry REFERENCE onto (ideal residue geometry)."""
    return np.einsum("nij,aj->nai", frames[:, :3, :3], REFERENCE) + frames[:, None, :3, 3]


def place(a, b, c, bond, angle, torsion):
    """(3,) position of atom d with bond |cd|, angle bcd and torsion abcd from (3,) positions a, b, c (NeRF)."""
    bc = (c - b) / np.linalg.norm(c - b)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    d = bond * np.array([-np.cos(angle), np.sin(angle) * np.cos(torsion), np.sin(angle) * np.sin(torsion)])
    return c + d[0] * bc + d[1] * np.cross(n, bc) + d[2] * n


def build(angles, c_n=C_N, ca_c_n=CA_C_N, c_n_ca=C_N_CA, omega=OMEGA):
    """(N, 3, 3) N, CA, C positions from (N, 2) (phi, psi), starting at REFERENCE.

    The peptide geometry is a scalar or (N - 1,) per peptide; phi of the first and psi of the last residue are unused.
    """
    peptide = [np.broadcast_to(np.asarray(x, float), (len(angles) - 1,)) for x in (c_n, ca_c_n, c_n_ca, omega)]
    out = [REFERENCE]
    for psi, phi, bond, angle, next_angle, torsion in zip(angles[:-1, 1], angles[1:, 0], *peptide):
        n, ca, c = out[-1]
        n_next = place(n, ca, c, bond, angle, psi)
        ca_next = place(ca, c, n_next, N_CA, next_angle, torsion)
        out.append(np.stack([n_next, ca_next, place(c, n_next, ca_next, CA_C, N_CA_C, phi)]))
    return np.stack(out)


def _dihedral(a, b, c, d):
    """(...) torsions abcd of (..., 3) positions."""
    b1, b2, b3 = b - a, c - b, d - c
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    return np.arctan2(np.linalg.norm(b2, axis=-1) * np.sum(b1 * n2, axis=-1), np.sum(n1 * n2, axis=-1))


def _bond_angle(a, b, c):
    """(...) angles abc at b of (..., 3) positions."""
    u, v = a - b, c - b
    return np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1), np.sum(u * v, axis=-1))


def internal_coordinates(atoms: np.ndarray):
    """`build`'s arguments from (N, 3, 3) N, CA, C: (N, 2) (phi, psi), nan where undefined, and (N - 1,) C-N,
    CA-C-N, C-N-CA and omega."""
    n, ca, c = atoms[:, 0], atoms[:, 1], atoms[:, 2]
    angles = np.full((len(atoms), 2), np.nan)
    angles[1:, 0] = _dihedral(c[:-1], n[1:], ca[1:], c[1:])
    angles[:-1, 1] = _dihedral(n[:-1], ca[:-1], c[:-1], n[1:])
    return (angles, np.linalg.norm(n[1:] - c[:-1], axis=1), _bond_angle(ca[:-1], c[:-1], n[1:]),
            _bond_angle(c[:-1], n[1:], ca[1:]), _dihedral(ca[:-1], c[:-1], n[1:], ca[1:]))
