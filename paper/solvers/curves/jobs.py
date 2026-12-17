"""Prints the sampling commands of the solver comparison, of table solver-sc and of the model comparison, one line per
set, each to be run with the model's own environment (models/environments.md) from the repository root.

    python paper/solvers/curves/jobs.py [--data DIR] [--part curves|blocks|annealed|sc|models]

DIR is the data folder, written into the commands as given (default: $BACKBONE_DATA, left for the shell to expand).
The solver sets go under DIR/solvers, which score.py and sc_sets.py read, and the sets of the model comparison under
DIR/samples/<model>/<field>/, which paper/model_evaluation/mmd.py reads.

curves: per field, the converged set, its check and every method at every budget on draws 0 to 255. blocks: four more converged sets of 256 other draws each,
the blocks of other draws. annealed: RKMK-4 at 1080 NFE on the remaining 192 draws and AB2 at 1080 NFE on the check
draws, the reference of the Ca distances on the annealed fields. sc: the four self-conditioning sets of 50 chains of
each model of table solver-sc. models: per model of the model comparison, 256 chains of 100 residues as released
(annealed, or FrameDiff's reduced noise) and as trained (setting B; ReQFlow's as QFlow's), at the released step counts.
"""

import argparse

METHODS = ("euler", "heun", "rk4", "ab2", "ab3", "expheun", "etdrk4")
CELLS = tuple((m, "trained") for m in ("ff2", "ff1_ot", "ff1_base", "frameflow", "qflow")) + tuple(
    (m, "annealed") for m in ("ff2", "ff1_ot", "ff1_base", "frameflow", "reqflow"))
BUDGETS = (4, 8, 12, 16, 24, 48, 96, 192)
LENGTH, CONVERGED, CHECK = 100, ("euler", 400), ("rk4", 1080)
N_CONVERGED, N_SOLVER, NULL_BLOCKS = 512, 256, 4
SC_MODELS = [("ff2", "ff2", 50), ("ff1_ot", "ff1_ot", 50), ("ff1_base", "ff1_base", 50), ("frameflow", "frameflow", 100),
             ("reqflow", "qflow", 500)]  # annealed model, trained model, released steps
SC_SEEDS = "10000:10050"
MODEL_SETS = [("ff1_base", "ff1_base", 50), ("ff1_ot", "ff1_ot", 50), ("ff2", "ff2", 50), ("frameflow", "frameflow", 100),
              ("reqflow", "qflow", 500), ("framediff", "framediff", 500)]  # released model, trained model, steps
MODEL_SEEDS = "10000:10256"


def check_seeds(length=LENGTH, n=64, batch=32):
    """The check draws: every k-th batch of draws 0 to 255, k the largest for which they total at least n."""
    size = max(1, min(batch, int(batch * (120 / length) ** 2)))
    block = [list(range(i, min(i + size, N_SOLVER))) for i in range(0, N_SOLVER, size)]
    k = max(k for k in range(1, len(block) + 1) if sum(len(g) for g in block[::k]) >= n)
    return sorted(s for g in block[::k] for s in g)


def ode(model, field, method, evaluations, seeds, out):
    return (f"python models/sample.py ode --model {model} --field {field} --sc fresh --method {method} "
            f"--evaluations {evaluations} --seeds {seeds} --length {LENGTH} --out {out}")


def lines(data, part):
    """The commands of one part."""
    out, sets = [], f"{data}/solvers"
    check = ",".join(map(str, check_seeds()))
    for model, field in CELLS:
        cell = f"{sets}/fidelity/{model}/{field}_fresh/L{LENGTH}"
        if part == "curves":
            out.append(ode(model, field, *CONVERGED, f"0:{N_CONVERGED}", f"{cell}/reference_e{CONVERGED[1]}.npz"))
            out.append(ode(model, field, *CHECK, check, f"{cell}/check_e{CHECK[1]}.npz"))
            out += [ode(model, field, method, " ".join(map(str, BUDGETS)), f"0:{N_SOLVER}",
                        f"{sets}/samplers/{model}/{field}_fresh/L{LENGTH}/{method}_e{{e}}.npz") for method in METHODS]
        elif part == "blocks":
            for k in range(N_CONVERGED // N_SOLVER, N_CONVERGED // N_SOLVER + NULL_BLOCKS):
                a, b = k * N_SOLVER, (k + 1) * N_SOLVER
                out.append(ode(model, field, *CONVERGED, f"{a}:{b}",
                               f"{sets}/null_blocks/{model}/{field}_fresh/euler_e{CONVERGED[1]}_s{a}-{b}.npz"))
        elif part == "annealed" and field == "annealed":
            first, last = 32, 224  # the draws of 0 to 255 outside the check draws
            out.append(ode(model, field, *CHECK, f"{first}:{last}", f"{cell}/check_e{CHECK[1]}_s{first}-{last}.npz"))
            out.append(ode(model, field, "ab2", CHECK[1], check, f"{cell}/ab2_check_e{CHECK[1]}.npz"))
    if part == "sc":
        for ann, tr, steps in SC_MODELS:
            tail = "50" if ann in ("ff1_ot", "ff1_base") else ""
            out.append(f"python models/sample.py released --model {ann} --steps {steps} --seeds {SC_SEEDS} "
                       f"--length {LENGTH} --out {sets}/fidelity/{ann}/papers/released_{steps}_L{LENGTH}.npz")
            for setting, model in (("B", tr), ("C", ann), ("D", tr)):
                out.append(f"python models/sample.py setting --model {model} --setting {setting} --steps {steps} "
                           f"--seeds {SC_SEEDS} --length {LENGTH} "
                           f"--out {sets}/fidelity/{model}/settings/{setting}{tail}_L{LENGTH}.npz")
    if part == "models":
        for ann, tr, steps in MODEL_SETS:
            out.append(f"python models/sample.py released --model {ann} --steps {steps} --seeds {MODEL_SEEDS} "
                       f"--length {LENGTH} --out {data}/samples/{ann}/annealed/released_{steps}_L{LENGTH}.npz")
            out.append(f"python models/sample.py setting --model {tr} --setting B --steps {steps} --seeds {MODEL_SEEDS} "
                       f"--length {LENGTH} --out {data}/samples/{tr}/trained/B_{steps}_L{LENGTH}.npz")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="$BACKBONE_DATA", help="data folder, written into the commands as given")
    parser.add_argument("--part", choices=("curves", "blocks", "annealed", "sc", "models"), default="curves")
    args = parser.parse_args()
    print("\n".join(lines(args.data, args.part)))


if __name__ == "__main__":
    main()
