"""Signature kernel of protein backbones given as (N, 4, 4) residue frames.

The keyword arguments of `path` are those `config.paper()` and `config.fit` return.
"""

from __future__ import annotations

import numpy as np

from .se3 import check_se3n, inverse, log, steps


def step_twists(x: np.ndarray, mean: np.ndarray | None = None) -> np.ndarray:
    """(..., N - 1, 6) twists log(m^-1 g_n^-1 g_{n+1}) of (..., N, 4, 4) frames, with m = `mean` or I."""
    x_steps = steps(x)
    x_steps = x_steps if mean is None else inverse(mean) @ x_steps
    return log(x_steps)


def contacts(x: np.ndarray) -> np.ndarray:
    """(..., N) contact counts of (..., N, 4, 4) frames: CA within about 10 A and at least 3 residues away."""
    t = np.asarray(x, dtype=float)[..., :3, 3]
    d = np.linalg.norm(t[..., :, None, :] - t[..., None, :, :], axis=-1)
    index = np.arange(t.shape[-2])
    # 1 / (1 + exp((d - 10) / 0.5)), written without overflow
    return np.where(
        np.abs(index[:, None] - index[None]) >= 3, 0.5 * (1 - np.tanh(d - 10)), 0.0
    ).sum(-1)


def contact_channel(x: np.ndarray, centre: float) -> np.ndarray:
    """(..., N) running sums of contacts(x) - `centre`."""
    return np.cumsum(contacts(x) - centre, axis=-1)


def path(
    x: np.ndarray,
    mean: np.ndarray | None = None,
    scaling: np.ndarray | None = None,
    time_step: float | None = None,
    length_exponent: float = 0.0,
    radial: float | None = None,
    radial_centre: float | None = None,
) -> np.ndarray:
    """(..., N, d) path of (..., N, 4, 4) frames: 6 channels, one more with `time_step` and one with `radial`.

    `mean` (4, 4) centres the steps, `scaling` (6, 6) multiplies the twists, `radial` multiplies the contact channel
    centred at `radial_centre`, and the whole path is multiplied by N ** -length_exponent.
    """
    increments = step_twists(x, mean)
    if scaling is not None:
        increments = increments @ np.asarray(scaling, dtype=float).T
    if time_step is not None:
        step = np.full(increments.shape[:-1] + (1,), time_step)
        increments = np.concatenate([increments, step], axis=-1)
    start = np.zeros(increments.shape[:-2] + (1, increments.shape[-1]))
    out = np.concatenate([start, np.cumsum(increments, axis=-2)], axis=-2)
    if radial is not None:
        if radial_centre is None:
            raise ValueError("radial needs radial_centre")
        r = contact_channel(x, radial_centre)[..., None]
        out = np.concatenate([out, radial * (r - r[..., :1, :])], axis=-1)
    if length_exponent != 0:
        out = out * float(np.shape(x)[-3]) ** -length_exponent
    return out


def _builder(validate, options):
    """Function (frames, name) -> path with the given options, checking the frames if `validate`."""
    return lambda z, name: path(
        check_se3n(z, name) if validate else np.asarray(z, dtype=float), *options
    )


def _torch(device):
    """torch for device 'cuda', None for 'cpu'; `device` None is `default_device()`."""
    import pysiglib

    device = default_device() if device is None else device
    if device == "cuda" and not getattr(pysiglib, "BUILT_WITH_CUDA", False):
        raise RuntimeError(
            "pysiglib has no CUDA support; use device='cpu', or install it with "
            "pip install 'pysiglib[cuda]>=4.2,<5' (Linux x86-64 and Windows)"
        )
    if device == "cuda":
        import torch

        return torch
    return None


def default_device():
    """'cuda' if pysiglib is built with CUDA and torch sees a GPU, 'cpu' otherwise."""
    import pysiglib
    import torch

    return (
        "cuda"
        if getattr(pysiglib, "BUILT_WITH_CUDA", False) and torch.cuda.is_available()
        else "cpu"
    )


def kernel_pairs(
    x: list[np.ndarray],
    y: list[np.ndarray],
    *,
    mean: np.ndarray | None = None,
    scaling: np.ndarray | None = None,
    time_step: float | None = None,
    length_exponent: float = 0.0,
    radial: float | None = None,
    radial_centre: float | None = None,
    factors: np.ndarray | None = None,
    dyadic_order: int = 2,
    validate: bool = True,
    device: str | None = None,
) -> np.ndarray:
    """(B,) kernels k(x_i, y_i) of two length-B lists of frames; `factors`, (B,) or (2, B), multiply the paths."""
    if len(x) != len(y):
        raise ValueError(
            f"x and y must be lists of the same length, got {len(x)} and {len(y)}"
        )
    import pysiglib

    torch = _torch(device)
    build = _builder(
        validate, (mean, scaling, time_step, length_exponent, radial, radial_centre)
    )
    paths = [
        (build(a, f"x[{i}]"), build(b, f"y[{i}]")) for i, (a, b) in enumerate(zip(x, y))
    ]
    if factors is not None:
        factors = np.broadcast_to(np.asarray(factors, dtype=float), (2, len(paths)))
        paths = [(f * a, g * b) for (a, b), f, g in zip(paths, *factors)]
    groups: dict[tuple[int, int], list[int]] = {}
    for i, (path_a, path_b) in enumerate(paths):
        groups.setdefault((len(path_a), len(path_b)), []).append(i)

    kernels = np.empty(len(paths))
    for indices in groups.values():
        batch = [
            np.ascontiguousarray([paths[i][side] for i in indices]) for side in (0, 1)
        ]
        if torch is not None:
            batch = [torch.as_tensor(z, device="cuda") for z in batch]
        values = pysiglib.sig_kernel(batch[0], batch[1], dyadic_order=dyadic_order)
        kernels[indices] = np.ravel(
            values.cpu().numpy() if torch is not None else values
        )
    return kernels


def _padded_groups(
    paths: list[np.ndarray], bin: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """(indices, (n, L, d) paths) per group of ceil(length / `bin`), each padded with its last point to length L."""
    groups: dict[int, list[int]] = {}
    for i, p in enumerate(paths):
        groups.setdefault(-(-len(p) // bin), []).append(i)
    out = []
    for key in sorted(groups):
        indices = np.array(groups[key])
        length = max(len(paths[i]) for i in indices)
        padded = [
            np.concatenate(
                [paths[i], np.repeat(paths[i][-1:], length - len(paths[i]), axis=0)]
            )
            for i in indices
        ]
        out.append((indices, np.ascontiguousarray(padded)))
    return out


def gram(
    x: list[np.ndarray],
    y: list[np.ndarray] | None = None,
    *,
    mean: np.ndarray | None = None,
    scaling: np.ndarray | None = None,
    time_step: float | None = None,
    length_exponent: float = 0.0,
    radial: float | None = None,
    radial_centre: float | None = None,
    factors_x: np.ndarray | None = None,
    factors_y: np.ndarray | None = None,
    dyadic_order: int = 2,
    validate: bool = True,
    bin: int = 50,
    chunk: int = 16000,
    device: str | None = None,
) -> np.ndarray:
    """(len x, len y) kernels between two lists of frames of any lengths, (len x, len x) if y is None.

    `factors_x` and `factors_y` multiply the paths. Paths are grouped by ceil(length / `bin`) and padded with their
    last point, a zero increment that leaves the kernel unchanged, and solved `chunk` pairs at a time.
    """
    import pysiglib

    torch = _torch(device)
    build = _builder(
        validate, (mean, scaling, time_step, length_exponent, radial, radial_centre)
    )
    multiply = lambda paths, factors: (
        paths
        if factors is None
        else [f * p for p, f in zip(paths, factors, strict=True)]
    )
    symmetric = y is None
    groups_x = _padded_groups(
        multiply([build(z, f"x[{i}]") for i, z in enumerate(x)], factors_x), bin
    )
    groups_y = (
        groups_x
        if symmetric
        else _padded_groups(
            multiply([build(z, f"y[{i}]") for i, z in enumerate(y)], factors_y), bin
        )
    )
    if torch is not None:
        to_device = lambda groups: [
            (indices, torch.as_tensor(paths, device="cuda"))
            for indices, paths in groups
        ]
        groups_x = to_device(groups_x)
        groups_y = groups_x if symmetric else to_device(groups_y)

    out = np.empty((len(x), len(x) if symmetric else len(y)))
    for g, (indices_a, paths_a) in enumerate(groups_x):
        for h, (indices_b, paths_b) in enumerate(groups_y):
            if symmetric and h < g:
                continue
            a, b = np.meshgrid(
                np.arange(len(indices_a)), np.arange(len(indices_b)), indexing="ij"
            )
            a, b = (
                (a[a <= b], b[a <= b])
                if symmetric and g == h
                else (a.ravel(), b.ravel())
            )
            for start in range(0, len(a), chunk):
                i, j = a[start : start + chunk], b[start : start + chunk]
                if torch is not None:
                    i, j = torch.as_tensor(i, device="cuda"), torch.as_tensor(
                        j, device="cuda"
                    )
                values = pysiglib.sig_kernel(
                    paths_a[i], paths_b[j], dyadic_order=dyadic_order
                )
                values = np.ravel(values.cpu().numpy() if torch is not None else values)
                i, j = (
                    indices_a[a[start : start + chunk]],
                    indices_b[b[start : start + chunk]],
                )
                out[i, j] = values
                if symmetric:
                    out[j, i] = values
    return out


def _check_self(d, name=""):
    """Raise if a self-kernel is not finite and positive, as the normalised kernel is then NaN or meaningless."""
    bad = np.flatnonzero(~(np.isfinite(d) & (np.asarray(d) > 0)))
    if len(bad):
        raise ValueError(
            f"the self-kernel of path {bad[:5].tolist()}{' of ' + name if name else ''} is not finite and "
            "positive: the PDE has not converged (several chains read as one path, a jump between "
            "residues or a very long chain); for a file with several chains, read one with chain="
        )


def normalised_gram(
    x: list[np.ndarray],
    y: list[np.ndarray] | None = None,
    self_x: np.ndarray | None = None,
    self_y: np.ndarray | None = None,
    **kernel,
) -> np.ndarray:
    """(len x, len y) cosine-normalised kernels k(x, y) / sqrt(k(x, x) k(y, y)), (len x, len x) if y is None.

    Self-kernels not given are the diagonal of the gram matrix (y None) or computed by `kernel_pairs`. A self-kernel that
    is not finite and positive raises a ValueError naming the paths, as a path that long or with a jump that large
    (for instance several chains read as one path) has not converged.
    """
    k = gram(x, y, **kernel)
    if y is None:
        d = np.diag(k).copy() if self_x is None else self_x
        _check_self(d)
        root = np.sqrt(d)
        return k / root[:, None] / root[None, :]
    pairs = {
        key: value
        for key, value in kernel.items()
        if key not in ("bin", "chunk", "factors_x", "factors_y")
    }
    dx = kernel_pairs(x, x, **pairs) if self_x is None else self_x
    dy = kernel_pairs(y, y, **pairs) if self_y is None else self_y
    _check_self(dx, "x")
    _check_self(dy, "y")
    return k / np.sqrt(dx)[:, None] / np.sqrt(dy)[None, :]


def mmd2(kxx: np.ndarray, kyy: np.ndarray, kxy: np.ndarray) -> float:
    """Unbiased MMD² from the (n, n), (m, m) and (n, m) kernel matrices, diagonals left out."""
    n, m = len(kxx), len(kyy)
    if n < 2 or m < 2:
        raise ValueError("need at least two samples per distribution")
    return float(
        (kxx.sum() - np.trace(kxx)) / (n * (n - 1))
        + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
        - 2.0 * kxy.mean()
    )


def _signs(n, permutations, rng):
    """(P, 2n) labels +1 for x and -1 for y in the pooled order (x, y) after each permutation."""
    if np.isscalar(permutations):
        permutations = np.argsort(rng.random((permutations, 2 * n)), axis=1)
    return np.where(np.argsort(permutations, axis=1) < n, 1.0, -1.0)


def permutation_test(
    K: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    permutations: int | np.ndarray = 1000,
    rng=None,
) -> float:
    """Permutation p-value of MMD² of the (M, M) kernel matrix K between index sets x and y, both (n,).

    `permutations` is a count or (P, 2n) indices into the pooled (x, y); p = (1 + #{null >= observed}) / (1 + P).
    """
    if len(x) != len(y):
        raise ValueError(f"x and y must have the same size, got {len(x)} and {len(y)}")
    rng = np.random.default_rng(0) if rng is None else rng
    n, pooled = len(x), np.concatenate([x, y])
    restricted = K[np.ix_(pooled, pooled)].astype(float)
    np.fill_diagonal(restricted, 0)
    S = np.vstack([np.repeat([1.0, -1.0], n), _signs(n, permutations, rng)])
    total, quadratic = restricted.sum(), ((S @ restricted) * S).sum(
        1
    )  # s^T K s for every labelling
    statistic = (total + quadratic) / (2 * n * (n - 1)) - (total - quadratic) / (
        2 * n**2
    )
    observed, null = statistic[0], statistic[1:]
    return (1 + np.count_nonzero(null >= observed)) / (1 + len(null))
