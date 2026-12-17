"""Errors of the seven methods on the test field `solvers.coupled_target` against RKMK-4
at 80000 field evaluations, at the budgets of BUDGETS: the table behind figure solver_orders. CPU, float64.

    python paper/solvers/orders.py [--data DIR] [--annealed]

Writes orders.csv to DIR/results/solvers (DIR defaults to $BACKBONE_DATA), where orders_figure.py reads it.
"""

import argparse
import os
from pathlib import Path

import pandas as pd
import torch

from backbone_signature_kernel import solvers

METHODS = ("euler", "heun", "rk4", "ab2", "ab3", "expheun", "etdrk4")
N = 8
BUDGETS = (4, 12, 24, 48, 96, 192, 400, 1000, 2000, 4000, 8000)
RATES = {"trained": None, "annealed": 10.0}
S_END = 0.99
REFERENCE = ("rk4", 80000)


def random_state(seed, n=N, dtype=torch.float64):
    """(n, 3, 3) rotations exp of standard normal vectors and (n, 3) standard normal vectors, from one seed."""
    g = torch.Generator().manual_seed(seed)
    R = solvers.so3_exp(torch.randn(n, 3, generator=g, dtype=dtype))
    return R, torch.randn(n, 3, generator=g, dtype=dtype)


def problem(field):
    """(field, R0 (N, 3, 3), T0 (N, 3)) of the test field, trained or annealed."""
    Ra, Ta = random_state(5)
    wa, va = random_state(6)[1], random_state(7)[1]
    R0 = Ra @ solvers.so3_exp(0.8 * torch.nn.functional.normalize(random_state(8)[1], dim=-1))
    return solvers.coupled_target(Ra, wa, Ta, va, RATES[field]), R0, random_state(9)[1]


def errors(R, T, R_ref, T_ref):
    """(rotation error [rad], translation error): rms over residues of the angle and of the distance."""
    angle = torch.linalg.norm(solvers.so3_log(R.transpose(-1, -2) @ R_ref), dim=-1)
    return float(angle.pow(2).mean().sqrt()), float((T - T_ref).norm(dim=-1).pow(2).mean().sqrt())


def solve(f, R, T, method, steps, rate):
    """(R, T, field evaluations) after `steps` steps of `method` from s = 0 to S_END."""
    if method in solvers.EXTRAPOLATION:
        return solvers.integrate_extrapolated(f, R, T, 0.0, S_END, steps, method, rate)
    return solvers.integrate(f, R, T, 0.0, S_END, steps, method)


def run(fields=("trained",)):
    """Rows (method, field, budget, evaluations, steps, rotation_error_rad, translation_error_A)."""
    rows = []
    for field in fields:
        f, R0, T0 = problem(field)
        rate = RATES[field]
        R_ref, T_ref, _ = solve(f, R0, T0, REFERENCE[0], REFERENCE[1] // solvers.calls(REFERENCE[0], 1), rate)
        for method in METHODS:
            for budget in BUDGETS:
                steps = solvers.steps_for(method, budget)
                R, T, made = solve(f, R0, T0, method, steps, rate)
                rot, trans = errors(R, T, R_ref, T_ref)
                rows.append({"method": method, "field": field, "budget": budget, "evaluations": made, "steps": steps,
                             "rotation_error_rad": rot, "translation_error_A": trans})
    return pd.DataFrame(rows)


def data_folder(argument=None):
    """The data folder: the argument, else the environment variable BACKBONE_DATA."""
    folder = argument or os.environ.get("BACKBONE_DATA")
    if not folder:
        raise SystemExit("give the data folder with --data or the environment variable BACKBONE_DATA")
    return Path(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="data folder (default: $BACKBONE_DATA)")
    parser.add_argument("--annealed", action="store_true", help="also the annealed field (rate 10)")
    args = parser.parse_args()
    out = data_folder(args.data) / "results" / "solvers"
    out.mkdir(parents=True, exist_ok=True)
    run(("trained", "annealed") if args.annealed else ("trained",)).to_csv(out / "orders.csv", index=False)


if __name__ == "__main__":
    main()
