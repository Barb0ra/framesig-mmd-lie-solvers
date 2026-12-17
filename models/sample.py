"""Samples a set of backbones from one of the adapters in this folder and writes it as one npz file.

    python models/sample.py ode --model M --field F --sc S --method m --evaluations E [E ...] --seeds a:b
        --length N --out FILE
    python models/sample.py released --model M --steps K --seeds a:b --length N --out FILE
    python models/sample.py setting --model M --setting A|B|C|D [--steps K] --seeds a:b --length N --out FILE

ode: each seed's prior drawn on its own and integrated from s = 0 to 1 - MIN_T (s = 1 - t) on a uniform grid of
`solvers.steps_for(method, E)` steps; the sample is the network's prediction at the final state, one more field
evaluation. Several budgets load the model once and write one file each, FILE a template with {e}. released: the
model's own loop (annealed field, self-conditioning on the previous prediction, its own grid). setting: the same loop
with the rotation field and self-conditioning input of one of SETTINGS.

A set holds the samples R (sum N, 3, 3) and T (sum N, 3) in Å (float64, translations centred per protein), the final
states Rs, Ts, `lengths`, `seeds` and `batch` (S,), `model`, `field`, `sc`, `method`, `budget`, `steps`,
`evaluations` (field evaluations per protein, the final prediction included; released: its steps), `calls` (model
calls per protein), `seconds`, `length`, `split`, `t_end` (the final time t reached), `max_stage_angle` (the largest
chart angle of ETDRK4 or AB3, NaN otherwise), `noise_seed` (a stochastic sampler's per-seed noise digest), `prior` and
`prior_seed` (sha256 of the priors), `commit` (of this repository) and `precision` (TF32 and float32 matmul precision).
"""

import argparse
import hashlib
import importlib
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from backbone_signature_kernel.solvers import EXTRAPOLATION, calls, integrate, integrate_extrapolated, steps_for

MODELS = {"ff2": ("foldflow_adapter", 50), "ff1_ot": ("foldflow_adapter", 50),  # adapter, released steps
          "ff1_base": ("foldflow_adapter", 50), "frameflow": ("frameflow", 100), "framediff": ("framediff", 500),
          "qflow": ("reqflow", 500), "reqflow": ("reqflow", 500)}
FIELDS = ("annealed", "trained")
METHODS = ("euler", "heun", "rk4", "ab2", "ab3", "expheun", "etdrk4")
SETTINGS = {"A": ("annealed", "previous"), "B": ("trained", "previous"),
            "C": ("annealed", "fresh"), "D": ("trained", "fresh")}
PER = {"none": 1, "fresh": 2, "previous": 1}  # model calls per field evaluation
N_BLOCK, BATCH = 256, 32


def batch_at(length):
    """The largest batch at `length`: BATCH up to 120 residues, then scaled by (120 / length)^2."""
    return max(1, min(BATCH, int(BATCH * (120 / length) ** 2)))


def batches(seeds, length):
    """[(length, seeds)]: within each block of N_BLOCK seeds, chunks of `batch_at(length)` in seed order."""
    out = []
    for block in sorted({s // N_BLOCK for s in seeds}):
        mine = [s for s in seeds if s // N_BLOCK == block]
        b = batch_at(length)
        out += [(int(length), mine[i:i + b]) for i in range(0, len(mine), b)]
    return out


def parse_seeds(text):
    """[seeds] of "a:b" or "s1,s2,..."."""
    if ":" in text:
        a, b = map(int, text.split(":"))
        return list(range(a, b))
    return [int(s) for s in text.split(",")]


def solve(field, R, T, method, steps, rate, s_end):
    """(R, T, field evaluations, the last s stepped to) after `steps` steps of `method` from s = 0 to `s_end`;
    `rate` the rotation clock of the exponential methods (None: trained)."""
    last = [0.0]
    record = lambda R, T, s: last.__setitem__(0, s)
    if method in EXTRAPOLATION:
        R, T, made = integrate_extrapolated(field, R, T, 0.0, s_end, steps, method, rate, record)
    else:
        R, T, made = integrate(field, R, T, 0.0, s_end, steps, method, record)
    return R, T, made, last[0]


def adapter(model):
    return importlib.import_module(MODELS[model][0])


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _counter(module):
    """[count] of forward passes of `module`, kept by a forward hook."""
    count = [0]
    module.register_forward_hook(lambda *_: count.__setitem__(0, count[0] + 1))
    return count


def ode(model, field_name, sc, method, evaluations, seeds, out, length, precision="tf32"):
    """Writes the set of one field, method and budget for `seeds` to `out`, one per budget of a list (`out` a
    template with {e})."""
    fm = adapter(model)
    s = fm.load(model, field_name, precision)
    field, forward = fm.Field(s, sc), _counter(fm.network(s))
    for e in [int(e) for e in np.atleast_1d(evaluations)]:
        steps = steps_for(method, e)
        per = PER[sc] * (calls(method, steps) + 1)  # model calls of a protein: the solve and the prediction
        done, start = {}, time.time()
        for i, (n, group) in enumerate(batches(seeds, length)):
            R0, T0 = fm.prior(s, group, n)
            before, made_before = forward[0], field.calls
            R, T, made, s_last = solve(field, R0, T0, method, steps, fm.RATE[field_name], 1.0 - fm.MIN_T)
            Rp, Tp = fm.split(field.outputs(R, T, 1.0 - s_last)[-1])
            assert forward[0] - before == per and field.calls - made_before == per, (forward[0] - before, per)
            assert made == calls(method, steps), (made, calls(method, steps))
            for j, seed in enumerate(group):
                done[seed] = [x[j].cpu().numpy() for x in (Rp, Tp, R, T, R0, T0)] + [i]
        _sync()
        save(Path(str(out).replace("{e}", str(e))), done, model=model, field=field_name, sc=sc, method=method,
             budget=e, length=length, split=False, steps=steps, evaluations=calls(method, steps) + 1, calls=per,
             seconds=time.time() - start, t_end=1.0 - s_last,
             max_stage_angle=vars(field).pop("max_stage_angle", float("nan")))


def released(model, field_name, sc, steps, seeds, out, length, precision="tf32"):
    """Writes the set of the model's own loop at `steps` steps with rotation field `field_name` and self-conditioning
    input `sc` for `seeds` to `out`."""
    fm = adapter(model)
    s = fm.load(model, field_name, precision)
    forward = _counter(fm.network(s))
    per = steps + fm.RELEASED_EXTRA if sc == "previous" else PER[sc] * steps
    done, noise, start = {}, {}, time.time()
    for i, (n, group) in enumerate(batches(seeds, length)):
        before = forward[0]
        R, T, R0, T0 = fm.released(s, group, n, steps, sc=sc)
        assert forward[0] - before == per, (forward[0] - before, per)
        digests = getattr(s, "noise_seed", None)
        for j, seed in enumerate(group):
            done[seed] = [x[j].cpu().numpy() for x in (R, T, R, T, R0, T0)] + [i]
            noise[seed] = None if digests is None else digests[j]
    _sync()
    digests = [noise[seed] for seed in sorted(noise)]
    save(out, done, model=model, field=field_name, sc=sc, method="released", budget=steps, steps=steps,
         evaluations=steps, calls=per, seconds=time.time() - start, length=length, split=False, t_end=fm.MIN_T,
         noise_seed=np.array(digests) if None not in digests else None)


def prior_hash(T):
    """sha256 of the priors' translations, a list of (N, 3) arrays, rounded to 1e-6 Å."""
    h = hashlib.sha256()
    for t in T:
        h.update(np.round(np.asarray(t, float), 6).tobytes())
    return h.hexdigest()


def prior_seeds(R, T):
    """(S,) sha256 of each seed's prior rotations (N, 3, 3) and centred translations (N, 3), rounded to 1e-6."""
    def digest(r, t):
        rounded = [np.round(np.asarray(x, float), 6) + 0.0 for x in (r, t)]  # + 0.0: no negative zero
        return hashlib.sha256(rounded[0].tobytes() + rounded[1].tobytes()).hexdigest()
    return np.array([digest(r, t) for r, t in zip(R, T)])


def commit():
    """This repository's HEAD, with `-dirty` if tracked files have uncommitted changes."""
    root = Path(__file__).resolve().parents[1]
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True)
    return git("rev-parse", "HEAD").stdout.strip() + ("-dirty" if git("diff", "--quiet", "HEAD", "--").returncode else "")


def precision():
    """TF32 and float32 matmul precision as torch has them now, e.g. "tf32 True, matmul high"."""
    return f"tf32 {torch.backends.cuda.matmul.allow_tf32}, matmul {torch.get_float32_matmul_precision()}"


def save(out, done, **keys):
    """Writes per-seed [R, T, Rs, Ts, prior R, centred prior T, batch] in seed order, each sample's translations
    centred, through a temporary file renamed at the end."""
    seeds = sorted(done)
    R, T, Rs, Ts, R0, T0, batch = zip(*(done[seed] for seed in seeds))
    T = [t - t.mean(0) for t in T]
    keys = {"commit": commit(), "precision": precision(), "batch": np.array(batch), "prior": prior_hash(T0),
            "prior_seed": prior_seeds(R0, T0), **keys}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            np.savez(f, R=np.concatenate(R), T=np.concatenate(T), Rs=np.concatenate(Rs), Ts=np.concatenate(Ts),
                     lengths=[len(t) for t in T], seeds=np.array(seeds), **keys)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"{out}: {len(seeds)} proteins, {keys['calls']} model calls each, {keys['seconds']:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("ode", "released", "setting"))
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--field", choices=FIELDS)
    parser.add_argument("--sc", choices=("none", "fresh"))
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--evaluations", type=int, nargs="+")
    parser.add_argument("--steps", type=int, help="released, setting (default: the model's released count)")
    parser.add_argument("--setting", choices=tuple(SETTINGS))
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--length", type=int, required=True, help="residues of every protein")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--precision", choices=("tf32", "fp32"), default="tf32")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    out, seeds = args.out.resolve(), parse_seeds(args.seeds)
    if args.stage == "ode":
        ode(args.model, args.field, args.sc, args.method, args.evaluations, seeds, out, args.length, args.precision)
        return
    field, sc = SETTINGS[args.setting] if args.stage == "setting" else SETTINGS["A"]
    released(args.model, field, sc, args.steps or MODELS[args.model][1], seeds, out, args.length, args.precision)


if __name__ == "__main__":
    main()
