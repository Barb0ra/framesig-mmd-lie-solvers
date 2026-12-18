from functools import cache

import numpy as np
import pytest
import torch

from backbone_signature_kernel import solvers

ORDERS = {"euler": 1, "heun": 2, "rk4": 4, "ab2": 2, "ab3": 3, "expheun": 2, "etdrk4": 4}


def problem(rate, n=8):
    g = torch.Generator().manual_seed(0)
    R_a, w_a, T_a, v_a, w_0, T_0 = (torch.randn(n, 3, generator=g, dtype=torch.float64) for _ in range(6))
    R_0 = solvers.so3_exp(R_a) @ solvers.so3_exp(0.8 * torch.nn.functional.normalize(w_0, dim=-1))
    return solvers.moving_target(solvers.so3_exp(R_a), w_a, T_a, v_a, rate), R_0, T_0


def solve(field, R, T, method, steps, rate):
    if method in solvers.EXTRAPOLATION:
        return solvers.integrate_extrapolated(field, R, T, 0.0, 0.9, steps, method, rate)
    return solvers.integrate(field, R, T, 0.0, 0.9, steps, method)


@cache
def reference(rate):
    field, R, T = problem(rate)
    return solvers.integrate(field, R, T, 0.0, 0.9, 4000, "rk4")[:2]


@pytest.mark.parametrize("rate", [None, 10.0])
@pytest.mark.parametrize("method", list(ORDERS))
def test_order_on_the_test_field(method, rate):
    field, R, T = problem(rate)
    R_ref, T_ref = reference(rate)
    errors = []
    for steps in (160, 320):
        R1, T1, calls = solve(field, R, T, method, steps, rate)
        assert calls == solvers.calls(method, steps)
        angle = torch.linalg.norm(solvers.so3_log(R1.transpose(-1, -2) @ R_ref), dim=-1).max()
        errors.append(float(angle + (T1 - T_ref).norm(dim=-1).max()))
    assert abs(np.log2(errors[0] / errors[1]) - ORDERS[method]) < 0.15


class Model:
    def field(self, R, T, s):  # a bound method takes no attributes
        return solvers.so3_log(R.transpose(-1, -2) @ R) + 0.3 * s, -T


@pytest.mark.parametrize("method", ["ab3", "etdrk4"])
def test_bound_method_as_field(method):
    _, R, T = problem(None)
    model = Model()
    if method in solvers.EXTRAPOLATION:
        solvers.integrate_extrapolated(model.field, R, T, 0.0, 0.9, 4, method)
    else:
        solvers.integrate(model.field, R, T, 0.0, 0.9, 4, method)


@pytest.mark.parametrize("method", list(ORDERS))
def test_field_sees_the_dtype_of_the_initial_state(method):
    field, R, T = problem(10.0)
    seen = set()

    def float32_field(R, T, s):
        seen.add(R.dtype)
        assert R.dtype == T.dtype == torch.float32
        return tuple(x.float() for x in field(R.double(), T.double(), s))
    R1, T1, _ = solve(float32_field, R.float(), T.float(), method, 40, 10.0)
    R2, T2, _ = solve(field, R.float().double(), T.float().double(), method, 40, 10.0)
    assert seen == {torch.float32} and R1.dtype == T1.dtype == torch.float64
    assert torch.allclose(R1, R2, atol=1e-4) and torch.allclose(T1, T2, atol=1e-4)


def test_steps_must_fit_the_budget():
    field, R, T = problem(None)
    assert [solvers.steps_for(m, b) for m, b in (("rk4", 3), ("heun", 1), ("ab3", 1), ("ab3", 0))] == [0] * 4
    with pytest.raises(ValueError, match="steps"):
        solvers.integrate(field, R, T, 0.0, 0.9, 0, "euler")
    with pytest.raises(ValueError, match="steps"):
        solvers.integrate(field, R, T, 0.0, 0.9, solvers.steps_for("ab3", 1), "ab3")


@pytest.mark.parametrize("s0, s1", [(0.0, 1.0), (0.9, 0.0)])
def test_exponential_methods_run_forward_to_before_one(s0, s1):
    field, R, T = problem(None)
    with pytest.raises(ValueError, match="s0 < s1 < 1"):
        solvers.integrate_extrapolated(field, R, T, s0, s1, 4, "expheun")


@pytest.mark.parametrize("method", list(ORDERS))
def test_gradients_flow_through_the_solve(method):
    """d loss / d theta, theta scaling the field's angular target, agrees with finite differences."""
    g = torch.Generator().manual_seed(1)
    R_a, w_a, T_a, v_a, T_0 = (torch.randn(6, 3, generator=g, dtype=torch.float64) for _ in range(5))
    R_0 = solvers.so3_exp(0.5 * torch.randn(6, 3, generator=g, dtype=torch.float64))

    def loss(theta):
        field = solvers.moving_target(solvers.so3_exp(0.5 * R_a), w_a * theta, T_a, v_a, 10.0)
        R, T, _ = solve(field, R_0, T_0, method, 12, 10.0)
        return (T ** 2).sum() + solvers.so3_log(R).pow(2).sum()

    theta = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    loss(theta).backward()
    eps = 1e-6
    finite = (loss(torch.tensor(0.7 + eps, dtype=torch.float64)) - loss(torch.tensor(0.7 - eps, dtype=torch.float64))) / (2 * eps)
    assert theta.grad.item() == pytest.approx(finite.item(), rel=1e-6)
