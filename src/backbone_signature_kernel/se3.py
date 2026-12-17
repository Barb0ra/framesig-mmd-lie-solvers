"""SE(3) as 4x4 matrices [[R, t], [0, 1]], acting by x -> R x + t.

A twist tau = (rho, theta) in R^6 has its translation part first. Every function acts on (..., 4, 4) transforms and
(..., 6) twists over any leading axes, so an (N, 4, 4) array is an element of SE(3)^N.
"""

from __future__ import annotations

import numpy as np

_I3 = np.eye(3)
_BOTTOM_ROW = np.array([0.0, 0.0, 0.0, 1.0])

# Below this angle V(theta) uses the Taylor series of (phi - sin phi) / phi^3, whose closed form cancels badly
# (relative error 6e-12 at 1e-3); the three-term series errs by 2e-15 at 3e-2.
_SMALL_ANGLE = 3e-2
# Within this distance of pi the rotation axis is read off the symmetric part of R, where the antisymmetric part
# has vanished; both are accurate to about 5e-12 here.
_NEAR_PI = 3e-6


def _sinc(phi: np.ndarray) -> np.ndarray:
    """sin(phi) / phi, 1 at 0."""
    safe = np.where(phi == 0.0, 1.0, phi)
    return np.where(phi == 0.0, 1.0, np.sin(safe) / safe)


def _skew(theta: np.ndarray) -> np.ndarray:
    """(..., 3, 3) matrices with skew(theta) @ x = theta x x."""
    theta = np.asarray(theta, dtype=float)
    t1, t2, t3 = np.moveaxis(theta, -1, 0)
    zero = np.zeros_like(t1)
    entries = [zero, -t3, t2, t3, zero, -t1, -t2, t1, zero]
    return np.stack(entries, axis=-1).reshape(theta.shape[:-1] + (3, 3))


def _vee(matrix: np.ndarray) -> np.ndarray:
    """(..., 3) vectors of antisymmetric (..., 3, 3) matrices."""
    matrix = np.asarray(matrix, dtype=float)
    return np.stack([matrix[..., 2, 1], matrix[..., 0, 2], matrix[..., 1, 0]], axis=-1)


def _so3_exp(theta: np.ndarray) -> np.ndarray:
    """(..., 3, 3) rotations exp(skew(theta)) by Rodrigues' formula."""
    theta = np.asarray(theta, dtype=float)
    phi = np.linalg.norm(theta, axis=-1)
    Theta = _skew(theta)
    a, b = _sinc(phi), _sinc(phi / 2.0) ** 2 / 2.0  # sin(phi) / phi and (1 - cos phi) / phi^2
    return _I3 + a[..., None, None] * Theta + b[..., None, None] * (Theta @ Theta)


def _so3_log(rotation: np.ndarray) -> np.ndarray:
    """(..., 3) rotation vectors with angle in [0, pi] of (..., 3, 3) rotations."""
    rotation = np.asarray(rotation, dtype=float)
    # vee(R - R^T) = 2 sin(phi) axis, so the angle comes from atan2(sin, cos), which has no domain limit
    axis_vector = _vee(rotation - np.swapaxes(rotation, -1, -2))
    sin_phi = np.linalg.norm(axis_vector, axis=-1) / 2.0
    cos_phi = (np.trace(rotation, axis1=-2, axis2=-1) - 1.0) / 2.0
    phi = np.arctan2(sin_phi, cos_phi)

    near_pi = np.pi - phi < _NEAR_PI
    main = (phi >= 1e-8) & ~near_pi
    scale = np.where(main, phi / (2.0 * np.where(main, sin_phi, 1.0)), 0.5)
    theta = scale[..., None] * axis_vector

    # near pi, sym(R) + I = 2 axis axis^T; its column on the largest diagonal entry gives the axis up to sign
    symmetric = (rotation + np.swapaxes(rotation, -1, -2)) / 2.0 + _I3
    column = np.argmax(np.diagonal(symmetric, axis1=-2, axis2=-1), axis=-1)
    axis = np.take_along_axis(symmetric, column[..., None, None], axis=-1)[..., 0]
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    axis = np.where(np.sum(axis * axis_vector, axis=-1, keepdims=True) < 0.0, -axis, axis)

    return np.where(near_pi[..., None], phi[..., None] * axis, theta)


def _V(theta: np.ndarray) -> np.ndarray:
    """(..., 3, 3) left Jacobian V(theta) of SO(3): exp(rho, theta) translates by V(theta) rho."""
    theta = np.asarray(theta, dtype=float)
    phi = np.linalg.norm(theta, axis=-1)
    Theta = _skew(theta)
    b = _sinc(phi / 2.0) ** 2 / 2.0
    small = phi < _SMALL_ANGLE
    safe = np.where(small, 1.0, phi)
    c = np.where(small, 1.0 / 6.0 - phi**2 / 120.0 + phi**4 / 5040.0, (safe - np.sin(safe)) / safe**3)
    return _I3 + b[..., None, None] * Theta + c[..., None, None] * (Theta @ Theta)


def make_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """(..., 4, 4) transforms [[R, t], [0, 1]] of (..., 3, 3) R and (..., 3) t."""
    rotation = np.asarray(rotation, dtype=float)
    translation = np.asarray(translation, dtype=float)
    shape = np.broadcast_shapes(rotation.shape[:-2], translation.shape[:-1])
    transform = np.zeros(shape + (4, 4))
    transform[..., :3, :3] = rotation
    transform[..., :3, 3] = translation
    transform[..., 3, 3] = 1.0
    return transform


def inverse(transform: np.ndarray) -> np.ndarray:
    """(..., 4, 4) inverses [[R^T, -R^T t], [0, 1]]."""
    transform = np.asarray(transform, dtype=float)
    rotation = np.swapaxes(transform[..., :3, :3], -1, -2)
    return make_transform(rotation, -(rotation @ transform[..., :3, 3, None])[..., 0])


def exp(tau: np.ndarray) -> np.ndarray:
    """(..., 4, 4) exponentials [[exp(theta), V(theta) rho], [0, 1]] of (..., 6) twists (rho, theta)."""
    tau = np.asarray(tau, dtype=float)
    rho, theta = tau[..., :3], tau[..., 3:]
    return make_transform(_so3_exp(theta), (_V(theta) @ rho[..., None])[..., 0])


def log(transform: np.ndarray) -> np.ndarray:
    """(..., 6) twists (V(theta)^-1 t, theta), theta = log(R) with angle in [0, pi], of (..., 4, 4) transforms."""
    transform = np.asarray(transform, dtype=float)
    theta = _so3_log(transform[..., :3, :3])
    # a linear solve, since the closed form of V^-1 has a 1 / sin(phi) term although V stays invertible near pi
    rho = np.linalg.solve(_V(theta), transform[..., :3, 3, None])[..., 0]
    return np.concatenate([rho, theta], axis=-1)


def is_se3n(x: np.ndarray, tol: float = 1e-8) -> bool:
    """Whether every 4x4 block of (..., 4, 4) `x` is a rigid transform, to absolute tolerance `tol`."""
    x = np.asarray(x, dtype=float)
    if x.ndim < 2 or x.shape[-2:] != (4, 4):
        return False
    rotation = x[..., :3, :3]
    if not np.allclose(x[..., 3, :], _BOTTOM_ROW, rtol=0.0, atol=tol):
        return False
    if not np.allclose(rotation @ np.swapaxes(rotation, -1, -2), _I3, rtol=0.0, atol=tol):
        return False
    return bool(np.allclose(np.linalg.det(rotation), 1.0, rtol=0.0, atol=tol))


def check_se3n(x: np.ndarray, name: str = "input", tol: float = 1e-8) -> np.ndarray:
    """`x` as a float array; ValueError if it is not in SE(3)^N."""
    x = np.asarray(x, dtype=float)
    if not is_se3n(x, tol=tol):
        raise ValueError(f"{name} with shape {x.shape} is not an element of SE(3)^N")
    return x


def left_multiply(factor: np.ndarray, x: np.ndarray) -> np.ndarray:
    """(..., 4, 4) products h M of the (4, 4) `factor` h with each of (..., 4, 4) `x`."""
    return np.einsum("ij,...jk->...ik", np.asarray(factor, dtype=float), np.asarray(x, dtype=float))


def steps(x: np.ndarray) -> np.ndarray:
    """(..., N - 1, 4, 4) steps g_n^-1 g_{n+1} of (..., N, 4, 4) frames."""
    x = np.asarray(x, dtype=float)
    return inverse(x[..., :-1, :, :]) @ x[..., 1:, :, :]


def group_mean(transforms: np.ndarray, iterations: int = 100, tol: float = 1e-12) -> np.ndarray:
    """(4, 4) bi-invariant mean m of (..., 4, 4) transforms, the solution of sum log(m^-1 M) = 0.

    Fixed-point iteration m <- m exp(mean log(m^-1 M)) (Pennec and Arsigny), started at the first transform.
    """
    transforms = np.asarray(transforms, dtype=float).reshape(-1, 4, 4)
    mean = transforms[0]
    for _ in range(iterations):
        update = log(inverse(mean) @ transforms).mean(axis=0)
        mean = mean @ exp(update)
        if np.linalg.norm(update) < tol:
            return mean
    raise RuntimeError(f"group mean did not converge in {iterations} iterations")
