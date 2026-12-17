import numpy as np

from backbone_signature_kernel import se3


def random_twists(rng, n, max_angle=np.pi):
    axes = rng.normal(size=(n, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    angles = rng.uniform(0, max_angle, size=(n, 1))
    return np.concatenate([5 * rng.normal(size=(n, 3)), angles * axes], axis=1)


def test_exp_log_round_trip():
    rng = np.random.default_rng(0)
    tau = random_twists(rng, 500)
    tau[:3, 3:] *= [[0.0], [1e-9], [1e-3]]
    assert np.allclose(se3.log(se3.exp(tau)), tau, atol=1e-10)
    assert se3.is_se3n(se3.exp(tau))


def test_log_near_a_half_turn():
    rng = np.random.default_rng(1)
    tau = random_twists(rng, 50)
    for gap in (1e-3, 1e-6, 1e-9):
        tau[:, 3:] *= (np.pi - gap) / np.linalg.norm(tau[:, 3:], axis=1, keepdims=True)
        assert np.allclose(se3.exp(se3.log(se3.exp(tau))), se3.exp(tau), atol=1e-9)


def test_inverse_and_steps():
    rng = np.random.default_rng(2)
    x = se3.exp(random_twists(rng, 20))
    assert np.allclose(se3.inverse(x) @ x, np.eye(4), atol=1e-12)
    assert np.allclose(x[:-1] @ se3.steps(x), x[1:], atol=1e-10)


def test_group_mean_is_bi_invariant():
    rng = np.random.default_rng(3)
    x = se3.exp(random_twists(rng, 200, max_angle=0.5))
    h, k = se3.exp(random_twists(rng, 2))
    assert np.allclose(se3.group_mean(h @ x @ k), h @ se3.group_mean(x) @ k, atol=1e-9)
