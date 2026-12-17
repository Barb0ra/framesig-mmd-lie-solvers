"""FrameFlow's released PDB checkpoint (microsoft/protein-frame-flow) as a field on SO(3)^N x R^{3N}, for sample.py.

FrameFlow's time u runs from its min_t = 0.01 at the prior to 1 at the data. The interface's s maps onto it by
u = 0.01 + 0.99 s (SCALE = 0.99), so the ODE runs from u = 0.01 to 0.99 (s = 1 - MIN_T) and no field evaluation reaches u = 1. The annealed field, the
release's exponential schedule (10 log(R^T R^) per unit u), is RATE["annealed"] = 9.9 log(R^T R^) per unit s.
"""

import copy
import hashlib
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch

from backbone_signature_kernel.solvers import so3_exp, so3_log

SHA256 = "7d0906e0184e87d1101a2be4c24c530d434e9fac01c1d777d65a63fccd1c958a"  # weights/pdb/published.ckpt
PACKAGES = ("analysis", "data", "experiments", "models", "motif_scaffolding", "openfold")  # the release's top level
RELEASE_MIN_T = 0.01  # FrameFlow's time u of the prior
SCALE = 1.0 - RELEASE_MIN_T  # du / ds
MIN_T = RELEASE_MIN_T / SCALE  # the interface's final t, FrameFlow's u = 0.99
EXP_RATE = 10.0  # the release's rotation schedule "exp": omega = 10 log(R^T R^) per unit u
RATE = {"annealed": EXP_RATE * SCALE, "trained": None}
SCHEDULE = {"annealed": "exp", "trained": "linear"}  # the release's rots.sample_schedule of each field
NM = 10.0  # the prior's translations are N(0, 1 nm^2) per coordinate, in Å
RELEASED_EXTRA = 0  # model calls of the released loop beyond one a step


def clone():
    """The clone of microsoft/protein-frame-flow under $MODELS_DIR."""
    return Path(os.environ["MODELS_DIR"]) / "protein-frame-flow"


def checkpoint():
    return clone() / "weights" / "pdb" / "published.ckpt"


def time(t):
    """FrameFlow's time u of the interface's time t = 1 - s."""
    return 1.0 - SCALE * t


def _release_imports():
    """(data.interpolant, models.flow_module) of the clone, whose top-level folders have no __init__.py and are
    registered as packages of the clone's folders."""
    for name in PACKAGES:
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
            sys.modules[name].__path__ = [str(clone() / name)]
    import data.interpolant
    import models.flow_module
    return data.interpolant, models.flow_module


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def set_precision(precision):
    """TF32 matrix products on ("tf32", as the release's inference script sets them) or off ("fp32")."""
    assert precision in ("tf32", "fp32"), precision
    tf32 = precision == "tf32"
    torch.set_float32_matmul_precision("high" if tf32 else "highest")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = tf32


def load(model="frameflow", field="annealed", precision="tf32", device="cuda"):
    """The release's FlowModule (eval) with the inference config merged as its `EvalRunner` merges it, as a namespace
    (module, net, field, device, release = data.interpolant, cfg)."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    assert model == "frameflow" and field in SCHEDULE, (model, field)
    assert _sha256(checkpoint()) == SHA256, checkpoint()
    interpolant, flow_module = _release_imports()
    with initialize_config_dir(config_dir=str(clone() / "configs"), version_base=None):
        cfg = compose("inference_unconditional", overrides=[f"inference.ckpt_path={checkpoint()}"])
    OmegaConf.set_struct(cfg, False)
    cfg = OmegaConf.merge(cfg, OmegaConf.load(checkpoint().parent / "config.yaml"))
    m = flow_module.FlowModule.load_from_checkpoint(checkpoint_path=str(checkpoint()), cfg=cfg,
                                                    map_location=device).eval()
    it = cfg.inference.interpolant
    assert it.min_t == RELEASE_MIN_T and it.rots.exp_rate == EXP_RATE and it.rots.sample_schedule == "exp", it
    set_precision(precision)
    return types.SimpleNamespace(module=m, net=m.model, field=field, device=m.device, release=interpolant, cfg=cfg)


def network(s):
    """The network module whose forward pass is one model call."""
    return s.net


def prior(s, seeds, length):
    """(B, N, 3, 3), (B, N, 3) float64 prior of each seed on the model's device, drawn on the CPU by the release's
    `_centered_gaussian` (times 10 Å) and `_uniform_so3` after torch.manual_seed(seed) and np.random.seed(seed), as
    `Interpolant.sample` draws a batch of one; translations centred."""
    R, T = [], []
    for seed in seeds:
        torch.manual_seed(seed), np.random.seed(seed)
        T.append(s.release._centered_gaussian(1, length, "cpu").double() * NM)
        R.append(s.release._uniform_so3(1, length, "cpu").double())
    T = torch.cat(T)
    return torch.cat(R).to(s.device), (T - T.mean(-2, keepdim=True)).to(s.device)


def predict(s, R, T, u, sc=None):
    """The network's output dict (pred_rotmats, pred_trans) at (R, T) and FrameFlow time u, inputs built as
    `Interpolant.sample` builds them; `sc` the self-conditioning translations (B, N, 3), None read as zeros."""
    b, n = T.shape[:2]
    ones = torch.ones(b, n, device=s.device)
    t = torch.full((b, 1), float(u), device=s.device)
    batch = {"res_mask": ones, "diffuse_mask": ones, "rotmats_t": R.float(), "trans_t": T.float(),
             "res_idx": torch.arange(n, device=s.device, dtype=torch.float32)[None].repeat(b, 1),
             "t": t, "so3_t": t, "r3_t": t}
    if sc is not None:
        batch["trans_sc"] = sc.float()
    with torch.no_grad():
        return s.net(batch)


def split(out):
    """(B, N, 3, 3), (B, N, 3) float64 prediction (R^, T^) of the network's output dict."""
    return out["pred_rotmats"].double(), out["pred_trans"].double()


def velocity(field, R, T, s, R_hat, T_hat):
    """(omega, v) per unit s at s toward the prediction (R^, T^), body frame, Å, not centred."""
    rate = RATE[field] or 1.0 / (1.0 - s)
    return rate * so3_log(R.transpose(-1, -2) @ R_hat), (T_hat - T) / (1.0 - s)


class Field:
    """f(R, T, s) -> (omega, v) of a loaded model with self-conditioning `sc` ("none" or "fresh"); counts model calls
    in `calls`. omega is the body-frame angular velocity (dR/ds = R hat(omega)), v the translation velocity in Å per
    unit s with its mean over residues removed, both float64 on the model's device."""

    def __init__(self, s, sc="none"):
        assert sc in ("none", "fresh"), "sc previous is not a vector field"
        self.s, self.sc, self.calls = s, sc, 0

    def outputs(self, R, T, t):
        """(the network's output dict at the interface's time t, i.e. FrameFlow's `time(t)`,) under this sc."""
        u = time(t)
        sc = predict(self.s, R, T, u)["pred_trans"] if self.sc == "fresh" else None
        self.calls += 1 + (sc is not None)
        return (predict(self.s, R, T, u, sc),)

    def __call__(self, R, T, s):
        omega, v = velocity(self.s.field, R, T, s, *split(self.outputs(R, T, 1.0 - s)[-1]))
        return omega, v - v.mean(-2, keepdim=True)


def release_sampler(s, sc="previous"):
    """The release's inference `Interpolant` with the loaded field's rotation schedule, self-conditioning on the
    previous prediction ("previous") or off ("none")."""
    c = copy.deepcopy(s.cfg.inference.interpolant)
    c.rots.sample_schedule = SCHEDULE[s.field]
    c.self_condition = sc == "previous"
    it = s.release.Interpolant(c)
    it.set_device(s.device)
    return it


def release_sample(s, R, T, steps, sc="previous"):
    """(B, N, 3, 3), (B, N, 3) float64 sample of the release's `Interpolant.sample` from the prior (R, T) with `steps`
    time points: its last prediction, made at the last state with the time input of the time point before; not
    centred."""
    with torch.no_grad():
        _, _, traj = release_sampler(s, sc).sample(T.shape[0], T.shape[1], s.net, num_timesteps=steps,
                                                   trans_0=T.float(), rotmats_0=R.float())
    T_hat, R_hat = traj[-1]
    return R_hat.double().to(s.device), T_hat.double().to(s.device)


def released(s, seeds, length, steps, sc="previous"):
    """R, T, R0, T0: the sample at `steps` time points from each seed's prior (its translations centred), and that
    prior, (B, N, 3, 3) and (B, N, 3) float64."""
    R0, T0 = prior(s, seeds, length)
    # the release's sampler has no fresh self-conditioning input (its False passes zeros), so "fresh" runs `loop`
    R, T = loop(s, R0, T0, steps, sc) if sc == "fresh" else release_sample(s, R0, T0, steps, sc)
    return R, T - T.mean(-2, keepdim=True), R0, T0


def loop(s, R, T, steps, sc="previous"):
    """(B, N, 3, 3), (B, N, 3) float64 sample of `Interpolant.sample` written on `velocity`: Lie-Euler over the
    release's float32 time points, the state rounded to float32 as the release keeps it, not centred; then the
    prediction at the last state with time input u = the time point before the last. sc "previous" feeds each
    prediction's translations to the next call, "none" none, "fresh" the prediction at the current state from a zero
    input (one more call per time point)."""
    u = [float(x) for x in torch.linspace(RELEASE_MIN_T, 1.0, steps)]

    def call(R, T, u0, last):
        return predict(s, R, T, u0, predict(s, R, T, u0)["pred_trans"] if sc == "fresh" else last)

    R, T, last = R.float().double(), T.float().double(), None
    for u0, u1 in zip(u[:-1], u[1:]):
        out = call(R, T, u0, last)
        last = out["pred_trans"] if sc == "previous" else None
        omega, v = velocity(s.field, R, T, 1.0 - (1.0 - u0) / SCALE, *split(out))
        h = (u1 - u0) / SCALE
        R, T = (R @ so3_exp(h * omega)).float().double(), (T + h * v).float().double()
    return split(call(R, T, u[-2], last))
