# FrameSig-MMD: an SE(3) signature kernel distributional metric for protein backbones <br> and Higher-order Lie group solvers for protein backbone generative models

Welcome to the joint codebase for [FrameSig-MMD: an SE(3) signature kernel distributional metric for protein backbones](LINK_TBD) and [Higher-order Lie group solvers for protein backbone generative models](LINK_TBD).

FrameSig-MMD sees a backbone as a path in $\mathrm{SE}(3)$ made of the relative motions between consecutive residues, and compares two sets of backbones by the maximum mean discrepancy (MMD) of a signature kernel for such paths. The solvers are higher-order Lie group solvers for sampling pretrained flow matching models of protein backbones.

```
pip install .                # FrameSig-MMD: numpy, pysiglib, biotite
pip install ".[solvers]"     # + torch, for the solvers
pip install ".[paper]"       # + what the scripts under paper/ need
```

The kernel runs on the GPU by default when torch sees one, and on the CPU otherwise.

## If you would like to use FrameSig-MMD on your own backbones

A backbone is read from a PDB or mmCIF file into an array of residue frames of shape `(N, 4, 4)`. The kernel takes lists of such arrays, and the chains can have different lengths.

```python
from pathlib import Path

import numpy as np
from backbone_signature_kernel import frames_from_file, mmd2, normalised_gram, paper, permutation_test

x = [frames_from_file(f) for f in sorted(Path("generated").iterdir())]
y = [frames_from_file(f) for f in sorted(Path("reference").iterdir())]

K = normalised_gram(x + y, **paper())
n = len(x)
print(mmd2(K[:n, :n], K[n:, n:], K[:n, n:]))
print(permutation_test(K, np.arange(n), np.arange(n, 2 * n)))   # p-value, sets of equal size
```

All chains of a file are read as one path, so for a PDB entry with several chains pass the chain you want, `frames_from_file(f, chain="A")`; otherwise the jump between the chains can make the kernel NaN or zero (`normalised_gram` then raises an error). `mmd2` is the unbiased estimate of the squared MMD. `permutation_test` gives the p-value of a test of whether the two sets were drawn from the same distribution. On a GPU `normalised_gram` is much faster than on a CPU.

### Hyperparameters and data scaling

FrameSig-MMD normalises and scales the paths before feeding them to the kernel, so you will need a few global constants calibrated on real backbones: mean step between residues, the whitening matrix, and the scale of the path. `paper()` holds the values we used for all of these, fitted on 102 PDB chains of 80 to 120 residues (`paper/data/calibration_chains.csv`). If your dataset at least vaguely resembles protein backbones, using these will yield a very similar result to fitting your own.

If you would like to fit your own:

```python
from backbone_signature_kernel import KernelConfig, fit

kernel, _ = fit(calibration)                          # a list of frames of real backbones
kernel, _ = fit(calibration, KernelConfig(eps=1e-4))
K = normalised_gram(x + y, **kernel)
```

The kernel also contains several other hyperparameter choices which we only tuned on protein backbones of around 100 residues. If you are working with much different backbone lengths, or want a different metric behaviour, you might want to look into adjusting the following hyperparameters. We give a recommended range and, in brackets, the value used in the paper:

- `path_length`, roughly 5 to 25 (13). Acts like the bandwidth of the kernel. A short path gives a smooth kernel that sees broad features of a backbone, so it detects shifts in the composition of a set (helix share, compactness) better. A long path gives a sharper kernel that only counts backbones as similar when they are nearly identical, so it detects repeated proteins better. It also makes the PDE harder to solve, so a longer path may need a higher `dyadic_order`.
- `eps`, 1e-4 to 1e-2 (1e-3). Sets how much the kernel notices unrealistic bond lengths and angles. A larger value makes it more blind to them (at `1e-2` they are detected much less often), a smaller one catches them. You might lower it if you want the kernel to be even more sensitive to small defects in bond lengths and angles.

`path_length` and `eps` enter the calibration, so change them through `fit(calibration, KernelConfig(path_length=20))` as above.

If your chains are much longer or shorter than 100 residues, start by checking, for a few values of `path_length`, that the metric still responds to the perturbations you care about (see `paper/kernel_evaluation/perturbations.py`). If the chain lengths in your sets vary a lot, `length_exponent` (0.5 in the paper) controls how much longer the path of a long chain is than that of a short one. We only tested it on chains of 80 to 120 residues, where it made little difference.

We recommend keeping the remaining hyperparameters the same.

The kernel is computed by solving a PDE on a grid that is refined `dyadic_order` times (2 in the paper). If `K` has non-finite values, or the MMD² changes noticeably when the order is raised, the solution has not converged and the order should be increased. This is needed for backbones with large jumps between residues, such as missing residues or samples of a solver with too few steps, for longer chains, and after raising `path_length` or lowering `eps`.

```python
K = normalised_gram(x + y, **(paper() | {"dyadic_order": 3}))
```

## If you would like to use a higher-order solver on your own Lie group valued ODE model

The solvers are written in torch for the state space of frame-based backbone models, $\mathrm{SO}(3)^N \times \mathbb{R}^{3N}$. All you need is a function that returns the vector field of your model, and the adapters in `models/` show how this is done for the released models:

```python
from backbone_signature_kernel import solvers

def field(R, T, s):
    # R (..., N, 3, 3) rotations, T (..., N, 3) translations, s the time
    # omega is the angular velocity in the body frame, dR/ds = R hat(omega), and v = dT/ds
    return omega, v

R1, T1, calls = solvers.integrate(field, R0, T0, 0.0, 1.0, steps=25, method="ab2")
```

The methods are `euler` (Lie–Euler), `heun` (RKMK-2), `rk4` (RKMK-4), `ab2` and `ab3` (Lie Adams–Bashforth). `calls` is the number of evaluations of the field, and `solvers.steps_for(method, budget)` gives the number of steps that fit into a given number of evaluations. `record(R, T, s)`, if given, is called after every step. Translations are not re-centred. Gradients flow through the solve, so call it under `torch.no_grad()` unless you need them. The state is held in float64 and returned in float64. `field` is called with the dtype of `R0` and `T0`, so a float32 network takes float32 initial states, and its outputs are cast to float64.

If your field points towards a prediction of the clean sample, as in flow matching, the exponential methods `expheun` and `etdrk4` integrate its linear part exactly. The rotation part of such a field is $c(s) \log(R^\top \hat R)$ and the translation part is $(\hat T - T)/(1 - s)$, with $c(s) = 1/(1 - s)$ for the trained field and a constant rate $c$ under inference annealing, which you pass as `rate` (`None` means $1/(1 - s)$). The methods run forward, $s_0 < s_1 < 1$:

```python
R1, T1, calls = solvers.integrate_extrapolated(field, R0, T0, 0.0, 0.99, steps=10, method="etdrk4")
R1, T1, calls = solvers.integrate_extrapolated(field, R0, T0, 0.0, 0.99, steps=10, method="etdrk4", rate=10.0)
```

The test field of the solver paper, `solvers.coupled_target`, is a complete field of this form to try the solvers on:

```python
import torch
from backbone_signature_kernel import solvers

kw = dict(dtype=torch.float64)
R_a, R0 = (solvers.so3_exp(torch.randn(8, 3, **kw)) for _ in range(2))
w_a, T_a, v_a, T0 = (torch.randn(8, 3, **kw) for _ in range(4))

field = solvers.coupled_target(R_a, w_a, T_a, v_a, rate=10.0)
R1, T1, calls = solvers.integrate_extrapolated(field, R0, T0, 0.0, 0.99, steps=10, method="etdrk4", rate=10.0)
```

## If you would like to reproduce the results from either of the papers

The repository contains the code and the lists of PDB chains, which `fetch.py` downloads. `paper/solvers/curves/jobs.py` prints one sampling command per set, and each command runs in the environment of its model. How to set these up is described in [models/environments.md](models/environments.md). The models themselves are not part of this repository and come with their own licences.

The scripts are in `paper/` and all of them take `--data DIR`, a folder where everything they download and compute is stored (or set the environment variable `BACKBONE_DATA`).

### FrameSig-MMD paper

Perturbations of real backbones and the hyperparameter ablation.

```
python paper/kernel_evaluation/fetch.py --data DIR
python paper/kernel_evaluation/perturbations.py --data DIR
python paper/kernel_evaluation/kernels.py --data DIR
python paper/kernel_evaluation/kernels.py --data DIR --ablation
python paper/kernel_evaluation/results.py --data DIR
python paper/kernel_evaluation/table_hyperparameters.py --data DIR
```

`results.py` writes the rejection rates of the kernel behind the perturbation and sample size figures into `DIR/results/kernel_evaluation`. The other metrics in these figures come from their public implementations and are not recomputed here. `table_hyperparameters.py` prints its table and writes it to `DIR/figures/kernel_hyperparameters.csv`.

Model comparison. `mmd.py` reads the reference backbones that `fetch.py` wrote, and needs all 12 sets, 256 chains each:

```
python paper/solvers/curves/jobs.py --data DIR --part models     # 12 sampling commands
python paper/model_evaluation/mmd.py --data DIR
python paper/model_evaluation/mmd.py --data DIR --scaling coordinate identity
python paper/model_evaluation/table_model_sets.py --data DIR
python paper/model_evaluation/table_scaling.py --data DIR
```

### Solver paper

Order of the methods on the test field.

```
python paper/solvers/orders.py --data DIR --annealed
python paper/solvers/orders_figure.py --data DIR
```

Solver comparison on the models. `score.py` needs the sets at full size, as the commands print them, and uses the GPU if there is one.

```
python paper/solvers/curves/jobs.py --data DIR --part curves
python paper/solvers/curves/jobs.py --data DIR --part blocks
python paper/solvers/curves/jobs.py --data DIR --part annealed
python paper/solvers/curves/score.py --data DIR
python paper/solvers/curves/figures.py --data DIR
```

Self-conditioning table (`sc_sets.py mmd` also reads the reference backbones of `fetch.py`):

```
python paper/solvers/curves/jobs.py --data DIR --part sc
python paper/solvers/sc_sets.py mmd --data DIR
python paper/solvers/sc_sets.py table --data DIR
```

## Citation

```
BIBTEX_TBD
```
