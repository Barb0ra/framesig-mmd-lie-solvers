import numpy as np
import pytest

from backbone_signature_kernel import backbone, config, kernel, se3

ALPHA, BETA = np.radians([-63.8, -41.1]), np.radians([-120.0, 130.0])


def chain(rng, n=40):
    """(n, 3, 3) N, CA, C of a helix, a strand and a helix with noisy angles."""
    third = n // 3
    centres = np.concatenate([np.tile(ALPHA, (third, 1)), np.tile(BETA, (third, 1)), np.tile(ALPHA, (n - 2 * third, 1))])
    return backbone.build(centres + np.radians(10) * rng.normal(size=(n, 2)))


def test_invariance_under_rigid_motion():
    rng = np.random.default_rng(0)
    atoms = [chain(rng, n) for n in (30, 37, 45)]
    rotation = se3.exp(np.r_[0, 0, 0, rng.normal(size=3)])[:3, :3]
    moved = [a @ rotation.T + 25 * rng.normal(size=3) for a in atoms]
    x, y = [backbone.frames(a) for a in atoms], [backbone.frames(a) for a in moved]
    k = config.paper()
    options = {key: value for key, value in k.items() if key != "dyadic_order"}
    assert np.allclose(kernel.path(x[0], **options), kernel.path(y[0], **options), atol=1e-9)
    assert np.allclose(kernel.normalised_gram(x, **k), kernel.normalised_gram(y, **k), atol=1e-9)
    assert np.allclose(kernel.normalised_gram(x, y, **k), kernel.normalised_gram(x, **k), atol=1e-9)


def _truncated_signature(path, order):
    """Signature of a piecewise linear (L, d) path up to level `order`, flattened, by Chen's identity."""
    d = path.shape[1]
    levels = [np.zeros((d,) * m) for m in range(1, order + 1)]
    for increment in np.diff(path, axis=0):
        exp = [increment]
        for m in range(2, order + 1):
            exp.append(np.tensordot(exp[-1], increment, axes=0) / m)
        out = [a + b for a, b in zip(levels, exp)]
        for i in range(1, order + 1):
            for j in range(1, order - i + 1):
                out[i + j - 1] += np.tensordot(levels[i - 1], exp[j - 1], axes=0)
        levels = out
    return np.concatenate([[1.0]] + [level.ravel() for level in levels])


@pytest.mark.parametrize("seed", [0, 1])
def test_kernel_against_truncated_signature(seed):
    rng = np.random.default_rng(seed)
    x = [backbone.frames(chain(rng, 6)) for _ in range(3)]
    options = {"scaling": 0.08 * np.eye(6), "time_step": 0.05, "radial": 0.05, "radial_centre": 0.5,
               "length_exponent": 0.5}
    paths = [kernel.path(f, **options) for f in x]
    signatures = np.array([_truncated_signature(p, 6) for p in paths])
    expected = signatures @ signatures.T
    assert np.allclose(kernel.gram(x, **options, dyadic_order=6), expected, rtol=1e-7, atol=0)


def test_mmd2_and_permutation_test():
    rng = np.random.default_rng(2)
    z = rng.normal(size=(40, 3))
    z[20:] += 1.5
    K = np.exp(-np.sum((z[:, None] - z[None]) ** 2, axis=-1) / 2)
    x, y = np.arange(20), np.arange(20, 40)
    value = kernel.mmd2(K[np.ix_(x, x)], K[np.ix_(y, y)], K[np.ix_(x, y)])
    pairs = [(i, j) for i in x for j in x if i != j]
    within = np.mean([K[i, j] for i, j in pairs]) + np.mean([K[i + 20, j + 20] for i, j in pairs])
    assert np.isclose(value, within - 2 * K[np.ix_(x, y)].mean())
    assert kernel.permutation_test(K, x, y, 200, np.random.default_rng(0)) == 1 / 201
    assert kernel.permutation_test(K, x[::2].tolist() + y[::2].tolist(), x[1::2].tolist() + y[1::2].tolist()) > 0.05


def test_default_device_agrees_with_cpu():
    rng = np.random.default_rng(3)
    x = [backbone.frames(chain(rng, n)) for n in (30, 37, 45)]
    assert kernel.default_device() in ("cpu", "cuda")
    k = config.paper()
    assert np.allclose(kernel.normalised_gram(x, **k), kernel.normalised_gram(x, **k, device="cpu"), atol=1e-9)


def test_residues_do_not_depend_on_the_biotite_version(tmp_path):
    """A point mutation (SER and GLY at residue 2) is one residue; biotite before 1.3 split it into two."""
    lines, serial = [], 1
    for number, names in enumerate([("ALA",), ("SER", "GLY"), ("THR",)], start=1):
        for altloc, name in zip("AB" if len(names) > 1 else " ", names):
            for atom, x in (("N", 0.0), ("CA", 1.46), ("C", 2.5)):
                lines.append(f"ATOM  {serial:5d} {atom:<4s}{altloc}{name:>3s} A{number:4d}    {x + 3.8 * number:8.3f}{0.5 * number:8.3f}{0.0:8.3f}"
                             f"  0.50 20.00           {atom[0]}")
                serial += 1
    path = tmp_path / "mutant.pdb"
    path.write_text("\n".join(lines) + "\nEND\n")
    atoms, mask = backbone.atoms_from_file(path)
    assert len(atoms) == 3 and mask.all()
