"""Draws of pairs of sets of evaluation chains, and the two-sample test on a kernel matrix.

A set is N_SET distinct chains of the R evaluation chains; a pair is two sets with no chain in common. Pair r of a list
named `key` comes from its own generator rng(key, r). In a joint kernel
matrix of the chains and an edited pool, the edited copy of chain i is i + R.
"""

import zlib

import numpy as np

N_SET, N_TEST, ALPHA, SEED = 100, 200, 0.05, 5505


def rng(*key):
    """Generator seeded by SEED and the key (strings hashed with crc32)."""
    return np.random.default_rng([SEED] + [zlib.crc32(k.encode()) if isinstance(k, str) else int(k) for k in key])


def pairs(count, size, key, n=N_SET):
    """((count, n) X, (count, n) Y): pair r is 2n distinct chains of range(size) from rng(key, r), the first n are X."""
    d = np.array([rng(key, r).permutation(size)[:2 * n] for r in range(count)])
    return d[:, :n], d[:, n:]


def select(x, exponent, g, n=N_SET):
    """(n,) second set: n chains outside x drawn successively with probability proportional to exp(exponent), as the
    top n of exponent + g, g the (size,) Gumbel noise of this draw."""
    keys = exponent + g
    keys[x] = -np.inf
    y = np.argpartition(-keys, n)[:n]
    assert np.isfinite(keys[y]).all(), "fewer than n chains available"
    return y


def selected_pairs(x, exponent, key):
    """(len(x), n) second sets for the first sets x, draw r with rng(key, r)."""
    return np.array([select(a, exponent, rng(key, r).gumbel(size=len(exponent))) for r, a in enumerate(x)])


def calibrate(features, target, key, n=N_SET, draws=4000, step=0.05, iterations=30):
    """(beta, exponent (size,)) such that the mean of the (size, K) `features` over the second sets, selected with the
    exponent z @ beta of the standardised features z, exceeds their mean over all chains by `target` (K,); Newton steps
    on a fixed set of draws with a finite-difference Jacobian."""
    size, k = features.shape
    z = (features - features.mean(0)) / features.std(0)
    xs = [rng(key, "cal", r).permutation(size)[:n] for r in range(draws)]
    gs = rng(key, "cal-noise").gumbel(size=(draws, size))
    mask = np.zeros((draws, size), bool)
    np.put_along_axis(mask, np.array(xs), True, axis=1)
    base = features.mean(0)
    tol = 1e-3 * features.std(0)

    def achieved(beta):
        keys = np.where(mask, -np.inf, z @ beta + gs)
        y = np.argpartition(-keys, n, axis=1)[:, :n]
        return features[y].mean((0, 1)) - base

    beta = np.zeros(k)
    for _ in range(iterations):
        gap = achieved(beta) - target
        if np.all(np.abs(gap) < tol):
            break
        jac = np.column_stack([(achieved(beta + step * e) - achieved(beta - step * e)) / (2 * step) for e in np.eye(k)])
        beta = beta - np.linalg.solve(jac, gap)
    else:
        raise ValueError(f"calibration did not converge: gap {gap}")
    return beta, z @ beta


def mmd2(K, x, y, chunk=200):
    """(count,) unbiased MMD² of a kernel matrix K between the sets of rows x and y, both (count, n)."""
    out = []
    for s in range(0, len(x), chunk):
        a, b = x[s:s + chunk], y[s:s + chunk]
        n, m = a.shape[1], b.shape[1]
        wa = (K[a[:, :, None], a[:, None, :]].sum((1, 2)) - K[a, a].sum(1)) / (n * (n - 1))
        wb = (K[b[:, :, None], b[:, None, :]].sum((1, 2)) - K[b, b].sum(1)) / (m * (m - 1))
        out.append(wa + wb - 2 * K[a[:, :, None], b[:, None, :]].mean((1, 2)))
    return np.concatenate(out)


def rejected(values, null):
    """(count,) whether p = (1 + #{null >= value}) / (1 + #null) <= ALPHA."""
    null = np.sort(np.asarray(null))
    return (1 + len(null) - np.searchsorted(null, values, side="left")) / (1 + len(null)) <= ALPHA


def threshold(null):
    """The value a pair must exceed to be rejected."""
    v = np.sort(null)[::-1]
    return float(v[int(np.floor(ALPHA * (1 + len(v)) - 1))])


def wilson(k, n):
    """(k / n, Wilson 95 % interval low, high)."""
    phat, z = k / n, 1.959964
    centre = (phat + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half = z * np.sqrt(phat * (1 - phat) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return phat, max(0.0, centre - half), min(1.0, centre + half)


def collapse_pairs(k, count, key, size, n=N_SET):
    """((count, n, 2) x, y) of (chain, copy) entries: x the first set of pairs(count, size, key, n), each chain in its
    copy 0; y the first k chains of the second set, sample j being chain j mod k in copy j // k."""
    x0, y0 = pairs(count, size, key, n)
    j = np.arange(n)
    x = np.stack([x0, np.zeros_like(x0)], -1)
    y = np.stack([y0[:, j % k], np.broadcast_to(j // k, y0.shape)], -1)
    return x, y


def copy_pairs(count, key, size, n=N_SET):
    """((count, n, 2) x, y): pairs(count, size, key, n) with every chain in its copy 0."""
    x0, y0 = pairs(count, size, key, n)
    return np.stack([x0, np.zeros_like(x0)], -1), np.stack([y0, np.zeros_like(y0)], -1)


def collapse_mmd2(K, copies, x, y):
    """(count,) unbiased MMD² between entry sets x and y, (count, n, 2), on the kernel matrix of a table of copies."""
    rows = np.concatenate([x[..., 0] * copies + x[..., 1], y[..., 0] * copies + y[..., 1]], 1)
    out = []
    for r in rows:
        r_sorted, inverse = np.unique(r, return_inverse=True)
        block = np.asarray(K[r_sorted][:, r_sorted], float)[np.ix_(inverse, inverse)]
        n = x.shape[1]
        out.append(mmd2(block, np.arange(n)[None], np.arange(n, len(r))[None])[0])
    return np.array(out)
