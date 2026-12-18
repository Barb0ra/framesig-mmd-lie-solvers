# FrameSig-MMD and higher-order Lie group solvers for protein backbones

Welcome to the joint codebase for [FrameSig-MMD: an SE(3) signature kernel distributional metric for protein backbones](LINK_TBD) and [Higher-order Lie group solvers for protein backbone generative models](LINK_TBD).

FrameSig-MMD sees a backbone as a path in $\mathrm{SE}(3)$ made of the relative motions between consecutive residues, and compares two sets of backbones by the maximum mean discrepancy (MMD) of a signature kernel for such paths. The solvers sample pretrained flow matching models of protein backbones with higher-order Lie group integrators.

<p align="center">
  <img src="media/backbone_path.gif" alt="A residue frame moving along a protein backbone from one residue to the next" width="720">
</p>

*An example input path to FrameSig-MMD. The rotations and translations of the green triangle follow the exponential interpolation (a screw motion) between the consecutive residue triangles (N, CA, C) of a backbone. Shown on residues 10–59 of PDB entry 8KC0 (helices red, strand blue, loops grey).*

```
pip install .                # FrameSig-MMD: numpy, pysiglib, biotite
pip install ".[solvers]"     # + torch, for the solvers
pip install ".[paper]"       # + what the scripts under paper/ need
```

The kernel runs on the GPU when pysiglib is built with CUDA (the default install on Linux x86-64 and Windows) and torch sees a GPU, and on the CPU otherwise.

## Using FrameSig-MMD on your own backbones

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
print(permutation_test(K, np.arange(n), np.arange(n, 2 * n)))   # p-value; assumes len(y) == n
```

`mmd2` is the unbiased estimate of the squared MMD. `permutation_test` gives the p-value of a test of whether the two sets were drawn from the same distribution.

All chains of a file are read as one path. For a PDB entry with several chains, pass the chain you want: `frames_from_file(f, chain="A")`. Otherwise the jump between chains can make the kernel NaN or zero, and `normalised_gram` raises an error.

### Hyperparameters and data scaling

FrameSig-MMD normalises and scales the paths before they reach the kernel, using a few global constants calibrated on real backbones: the mean step between residues, a whitening matrix and the scale of the path. `paper()` holds the values we used, fitted on 102 PDB chains of 80 to 120 residues (`paper/data/calibration_chains.csv`). Fitting your own on other natural backbones gives nearly the same result.

If you do want to fit your own:

```python
from backbone_signature_kernel import KernelConfig, fit

kernel, _ = fit(calibration)                          # calibration: a list of frames of real backbones
kernel, _ = fit(calibration, KernelConfig(eps=1e-3))  # or with a different eps
K = normalised_gram(x + y, **kernel)
```

The kernel has a few more hyperparameters, which we only tuned on these chains of around 100 residues. If your backbones are much longer or shorter, or you want the metric to respond to different things, consider adjusting the ones below. Each has a recommended range and, in brackets, the value used in the paper. We recommend keeping all other hyperparameters at their defaults.

- `path_length`, roughly 5 to 25 (13). Acts like the bandwidth of the kernel. A short path gives a smooth kernel that sees the broad features of a backbone, so it is better at detecting shifts in the composition of a set (helix share, compactness). A long path gives a sharp kernel that only counts backbones as similar when they are nearly identical. A long path also makes the kernel harder to compute accurately, and may need a higher `dyadic_order`.
- `eps`, 1e-4 to 1e-2 (1e-3). Sets how much the kernel notices unrealistic bond lengths and angles. A larger value makes it more blind to them (at `1e-2` they are detected much less often); a smaller one makes it more sensitive to small defects.
- `length_exponent` (0.5). Controls how path length grows with chain length. It only matters when the chain lengths in your sets vary a lot; on chains of 80 to 120 residues it made little difference.
- `dyadic_order` (2; 3 for the paper's chains with missing residues). The kernel is computed by solving a PDE on a grid that is refined `dyadic_order` times. Raise it for backbones with large jumps between residues, such as missing residues or samples of a solver with too few steps, and after raising `path_length` or lowering `eps`. Increase it until the MMD² stops changing noticeably.

`path_length`, `eps` and `length_exponent` enter the calibration, so change them through `fit`, e.g. `fit(calibration, KernelConfig(path_length=20))`. `dyadic_order` can be changed directly:

```python
K = normalised_gram(x + y, **(paper() | {"dyadic_order": 3}))
```

When changing `path_length` for chains of a very different length, check for a few values that the metric still responds to the perturbations you care about (see `paper/kernel_evaluation/perturbations.py`).

## Using a higher-order solver on your own frame-based model

The solvers are written in torch for the state space of frame-based backbone models, $\mathrm{SO}(3)^N \times \mathbb{R}^{3N}$. All you need is a function that returns the vector field of your model. The adapters in `models/` show how this is done for FrameDiff, FrameFlow, FoldFlow and ReQFlow.

```python
from backbone_signature_kernel import solvers

def field(R, T, s):
    # R (..., N, 3, 3) rotations, T (..., N, 3) translations, s the time
    # omega is the angular velocity in the body frame, dR/ds = R hat(omega), and v = dT/ds
    return omega, v

R1, T1, calls = solvers.integrate(field, R0, T0, 0.0, 1.0, steps=25, method="ab2")
```

- The methods are `euler` (Lie–Euler), `heun` (RKMK-2), `rk4` (RKMK-4), `ab2` and `ab3` (Lie Adams–Bashforth).
- `calls` is the number of evaluations of the field. `solvers.steps_for(method, budget)` gives the number of steps that fit into a given number of evaluations.
- `record(R, T, s)`, if given, is called after every step.
- Translations are not re-centred between steps.
- Gradients flow through the solve, so call it under `torch.no_grad()` unless you need them.
- The state is kept and returned in float64. `field` is called with the dtype of `R0` and `T0` (so pass float32 initial states to a float32 network), and its outputs are cast to float64.

If your field points towards a prediction of the clean sample, as in flow matching, the exponential methods `expheun` and `etdrk4` integrate its linear part exactly. The rotation part of such a field is $c(s) \log(R^\top \hat R)$ and the translation part is $(\hat T - T)/(1 - s)$. For the trained field $c(s) = 1/(1 - s)$; under inference annealing $c$ is a constant rate, which you pass as `rate` (the default `None` means the trained field). These methods only integrate forward in time, with $s_0 < s_1 < 1$:

```python
R1, T1, calls = solvers.integrate_extrapolated(field, R0, T0, 0.0, 0.99, steps=10, method="etdrk4")
R1, T1, calls = solvers.integrate_extrapolated(field, R0, T0, 0.0, 0.99, steps=10, method="etdrk4", rate=10.0)
```

To try the solvers without a model, use `solvers.coupled_target`, the test field from the solver paper:

```python
import torch
from backbone_signature_kernel import solvers

kw = dict(dtype=torch.float64)
R_a, R0 = (solvers.so3_exp(torch.randn(8, 3, **kw)) for _ in range(2))
w_a, T_a, v_a, T0 = (torch.randn(8, 3, **kw) for _ in range(4))

field = solvers.coupled_target(R_a, w_a, T_a, v_a, rate=10.0)
R1, T1, calls = solvers.integrate_extrapolated(field, R0, T0, 0.0, 0.99, steps=10, method="etdrk4", rate=10.0)
```

## Reproducing the results of the papers

The scripts are in `paper/`. All of them take `--data DIR`, a folder where everything they download and compute is stored (or set the environment variable `BACKBONE_DATA`). The repository holds the lists of PDB chains, and `paper/kernel_evaluation/fetch.py` downloads the chains themselves.

The model samples come from `paper/solvers/curves/jobs.py`, which prints one sampling command per set. Run each command in the environment of its model; [models/environments.md](models/environments.md) describes how to set these up. The models are not part of this repository and come with their own licences.

### FrameSig-MMD paper

**Perturbations of real backbones and the hyperparameter ablation.**

```
python paper/kernel_evaluation/fetch.py --data DIR
python paper/kernel_evaluation/perturbations.py --data DIR
python paper/kernel_evaluation/kernels.py --data DIR
python paper/kernel_evaluation/kernels.py --data DIR --ablation
python paper/kernel_evaluation/results.py --data DIR
python paper/kernel_evaluation/table_hyperparameters.py --data DIR
```

`results.py` writes the kernel's rejection rates, which the perturbation and sample-size figures are built from, to `DIR/results/kernel_evaluation`. The other metrics in these figures come from their public implementations and are not recomputed here. `table_hyperparameters.py` prints its table and writes it to `DIR/figures/kernel_hyperparameters.csv`.

**Model comparison.**

```
python paper/solvers/curves/jobs.py --data DIR --part models     # prints 12 sampling commands
python paper/model_evaluation/mmd.py --data DIR
python paper/model_evaluation/mmd.py --data DIR --scaling coordinate identity
python paper/model_evaluation/table_model_sets.py --data DIR
python paper/model_evaluation/table_scaling.py --data DIR
```

`mmd.py` needs all 12 sets of 256 chains (each model as released and as trained) and the reference backbones that `fetch.py` downloaded.

### Solver paper

**Convergence order of the methods on the test field.**

```
python paper/solvers/orders.py --data DIR --annealed
python paper/solvers/orders_figure.py --data DIR
```

**Solver comparison on the models.**

```
python paper/solvers/curves/jobs.py --data DIR --part curves
python paper/solvers/curves/jobs.py --data DIR --part blocks
python paper/solvers/curves/jobs.py --data DIR --part annealed
python paper/solvers/curves/score.py --data DIR
python paper/solvers/curves/figures.py --data DIR
```

`score.py` needs the sets exactly as the printed commands write them, so don't lower the number of draws.

**Self-conditioning table.**

```
python paper/solvers/curves/jobs.py --data DIR --part sc
python paper/solvers/sc_sets.py mmd --data DIR
python paper/solvers/sc_sets.py table --data DIR
```

`sc_sets.py mmd` also reads the reference backbones that `fetch.py` downloaded.

## Citation

```
BIBTEX_TBD
```
