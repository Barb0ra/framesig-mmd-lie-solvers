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
