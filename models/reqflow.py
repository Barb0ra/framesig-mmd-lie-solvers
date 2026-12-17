"""ReQFlow's two released PDB checkpoints (AngxiaoYue/ReQFlow) as fields on SO(3)^N x R^{3N}, for sample.py.

"qflow" is `qflow_pdb`, the model before rectification (QFlow), and "reqflow" is `reqflow_pdb_rectify`, the one the
release's inference config points at. Time is FrameFlow's
(frameflow.py): u = 0.01 + 0.99 s, MIN_T = 0.01 / 0.99, RATE["annealed"] = 9.9 per unit s. "Trained" is the linear
schedule, the field the loss trained.
"""

import copy
import hashlib
import importlib.util
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch

from backbone_signature_kernel.solvers import so3_log

CHECKPOINTS = {"qflow": Path("qflow_pdb", "qflow_pdb.ckpt"),
               "reqflow": Path("reqflow_pdb_rectify", "reqflow_pdb_rectify.ckpt")}  # under ckpts/
SHA256 = {"qflow": "db617f19a92e929a06b46a9194f04110cdb5f86e6ca09d28141833fb18fb380b",
          "reqflow": "4044dd79283228cde045ee903659430289e14b78cbe031865b5f94949ff30a0e"}
CONFIG_SHA256 = {"qflow": "5099ef2c856f08da7457ccb7597f9d0b1298bc2deebe3c7d968f3d6d798a9402",
                 "reqflow": "b44007a35b10827c8e2fe9a4a9afc7c7e42aef24632a42037bf0495347ec4203"}
PACKAGES = ("analysis", "data", "models", "motif_scaffolding", "openfold")  # the release's top level this imports
# imported by the release at module level for functions sampling never calls (motif scaffolding); where it is
# missing a module whose functions raise stands in for it
STAND_INS = {"torch_scatter": ("scatter", "scatter_add")}
RELEASE_MIN_T = 0.01  # ReQFlow's time u of the prior
SCALE = 1.0 - RELEASE_MIN_T  # du / ds
MIN_T = RELEASE_MIN_T / SCALE  # the interface's final t, ReQFlow's u = 0.99
EXP_RATE = 10.0  # the release's rotation schedule "exp": slerp at fraction 10 du toward the prediction
RATE = {"annealed": EXP_RATE * SCALE, "trained": None}
SCHEDULE = {"annealed": "exp", "trained": "linear"}  # the release's rots.sample_schedule of each field
RELEASED_STEPS = 500  # inference.interpolant.sampling.num_timesteps, its time points
NM = 10.0  # the prior's translations are N(0, 1 nm^2) per coordinate, in Å
RELEASED_EXTRA = 0  # model calls of the released loop beyond one a step


def clone():
    """The clone of AngxiaoYue/ReQFlow under $MODELS_DIR, with the Hugging Face weights in its folder ckpts/."""
    return Path(os.environ["MODELS_DIR"]) / "ReQFlow"


def checkpoint(model):
    return clone() / "ckpts" / CHECKPOINTS[model]


def time(t):
    """ReQFlow's time u of the interface's time t = 1 - s."""
    return 1.0 - SCALE * t


def _stand_in(name, functions):
    """A module `name` whose `functions` raise when called."""
    def refuse(*args, **keys):
        raise RuntimeError(f"{name} is a stand-in here: sampling never calls it")
    module = types.ModuleType(name)
    for f in functions:
        setattr(module, f, refuse)
    return module


def _release_imports():
    """(data.interpolant, models.flow_model) of the clone, whose top-level folders have no __init__.py and are
    registered as packages of the clone's folders. No bytecode is written: the release tracks some of openfold's .pyc
    files, which an import would rewrite."""
    for name, functions in STAND_INS.items():
        if name not in sys.modules and importlib.util.find_spec(name) is None:
            sys.modules[name] = _stand_in(name, functions)
    for name in PACKAGES:
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
            sys.modules[name].__path__ = [str(clone() / name)]
    write, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        import data.interpolant
        import models.flow_model
    finally:
        sys.dont_write_bytecode = write
    return data.interpolant, models.flow_model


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


def config(model):
    """The inference config with the checkpoint's config.yaml merged over it, as `EvalRunner.__init__` merges it."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    with initialize_config_dir(config_dir=str(clone() / "configs"), version_base=None):
        cfg = compose("inference_unconditional", overrides=[f"inference.ckpt_path={checkpoint(model)}"])
    OmegaConf.set_struct(cfg, False)
    return OmegaConf.merge(cfg, OmegaConf.load(checkpoint(model).parent / "config.yaml"))


def load(model="reqflow", field="annealed", precision="tf32", device="cuda"):
    """The release's `FlowModel` (eval) with the checkpoint's weights loaded strictly, as a namespace (net, model,
    field, device, release = data.interpolant, cfg). The release's `FlowModule` is not built: outside training it
    also loads ESMFold."""
    assert model in CHECKPOINTS and field in SCHEDULE, (model, field)
    assert _sha256(checkpoint(model)) == SHA256[model], checkpoint(model)
    assert _sha256(checkpoint(model).parent / "config.yaml") == CONFIG_SHA256[model], checkpoint(model)
    interpolant, flow_model = _release_imports()
    cfg = config(model)
    weights = torch.load(checkpoint(model), map_location="cpu")["state_dict"]
    assert all(k.startswith("model.") for k in weights), sorted({k.split(".")[0] for k in weights})
    net = flow_model.FlowModel(cfg.model)
    net.load_state_dict({k[len("model."):]: v for k, v in weights.items()}, strict=True)
    net = net.to(device).eval()
    it = cfg.inference.interpolant
    assert (it.min_t, it.rots.exp_rate, it.rots.sample_schedule, it.trans.sample_schedule) == (
        RELEASE_MIN_T, EXP_RATE, "exp", "linear"), it
    assert it.sampling.num_timesteps == RELEASED_STEPS and it.self_condition and not it.twisting.use, it
    set_precision(precision)
    return types.SimpleNamespace(net=net, model=model, field=field, device=torch.device(device), release=interpolant,
                                 cfg=cfg)


def network(s):
    """The network module whose forward pass is one model call."""
    return s.net


def quaternions(R):
    """(..., 4) unit quaternions (w, x, y, z) with w >= 0 of (..., 3, 3) rotations, in R's dtype, by the half angle
    of `so3_log`'s axis-angle."""
    w = so3_log(R)
    phi = w.norm(dim=-1, keepdim=True)
    big = phi > 1e-8
    half = torch.where(big, torch.sin(phi / 2) / torch.where(big, phi, torch.ones_like(phi)), 0.5 - phi ** 2 / 48)
    return torch.cat([torch.cos(phi / 2), half * w], -1)


def rotations(q):
    """(..., 3, 3) float64 rotations of (..., 4) quaternions (w, x, y, z), normalised first, as openfold's
    `quat_to_rot` turns them into matrices."""
    q = q.double()
    w, x, y, z = (q / q.norm(dim=-1, keepdim=True)).unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).unflatten(-1, (3, 3))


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
    """The network's output dict (pred_trans, pred_rotmats, pred_rotquats) at (R, T) and ReQFlow time u, inputs built
    as `Interpolant.sample` builds them; `sc` the self-conditioning translations (B, N, 3), None left out (read as
    zeros)."""
    b, n = T.shape[:2]
    ones = torch.ones(b, n, device=s.device)
    t = torch.full((b, 1), float(u), device=s.device)
    batch = {"res_mask": ones, "diffuse_mask": ones,
             "res_idx": torch.arange(n, device=s.device, dtype=torch.float32)[None].repeat(b, 1),
             "trans_t": T.float(), "rotquats_t": quaternions(R).float(), "t": t, "so3_t": t, "r3_t": t}
    if sc is not None:
        batch["trans_sc"] = sc.float()
    with torch.no_grad():
        return s.net(batch)


def split(out):
    """(B, N, 3, 3), (B, N, 3) float64 prediction (R^, T^) of the network's output dict: the rotations of its
    predicted quaternions, toward which the release's slerp steps."""
    return rotations(out["pred_rotquats"]), out["pred_trans"].double()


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
        """(the network's output dict at the interface's time t, i.e. ReQFlow's `time(t)`,) under this sc."""
        u = time(t)
        sc = predict(self.s, R, T, u)["pred_trans"] if self.sc == "fresh" else None
        self.calls += 1 + (sc is not None)
        return (predict(self.s, R, T, u, sc),)

    def __call__(self, R, T, s):
        omega, v = velocity(self.s.field, R, T, s, *split(self.outputs(R, T, 1.0 - s)[-1]))
        return omega, v - v.mean(-2, keepdim=True)


def fresh(net):
    """The network as the release's loop calls it, with a fresh self-conditioning input: a call with no input, then
    a call at the same state and time whose input is that call's predicted translations. Two model calls."""
    def call(batch):
        first = net({k: v for k, v in batch.items() if k != "trans_sc"})
        return net({**batch, "trans_sc": first["pred_trans"]})
    return call


def release_sampler(s, sc="previous"):
    """The release's inference `Interpolant` with the loaded field's rotation schedule, its own self-conditioning on
    the previous prediction for sc "previous" and off otherwise."""
    c = copy.deepcopy(s.cfg.inference.interpolant)
    c.rots.sample_schedule = SCHEDULE[s.field]
    c.self_condition = sc == "previous"
    it = s.release.Interpolant(c)
    it.set_device(s.device)
    return it


def release_sample(s, R, T, steps, sc="previous"):
    """(B, N, 3, 3), (B, N, 3) float64 sample of the release's `Interpolant.sample` from the prior (R, T) with `steps`
    time points under self-conditioning `sc`: its last prediction, not centred. The release takes no prior rotations,
    so its `_uniform_so3` returns R for the duration of the call."""
    draw, b, n = s.release._uniform_so3, *T.shape[:2]

    def given(num_batch, num_res, device):
        assert (num_batch, num_res) == (b, n), (num_batch, num_res, b, n)
        return R.float().to(device)

    s.release._uniform_so3 = given
    try:
        with torch.no_grad():
            traj, _, _, _ = release_sampler(s, sc).sample(b, n, fresh(s.net) if sc == "fresh" else s.net,
                                                          num_timesteps=steps, trans_0=T.float())
    finally:
        s.release._uniform_so3 = draw
    T_hat, R_hat = traj[-1]
    return R_hat.double().to(s.device), T_hat.double().to(s.device)


def released(s, seeds, length, steps, sc="previous"):
    """R, T, R0, T0: the release's sample at `steps` time points from each seed's prior under `sc` (its translations
    centred), and that prior, (B, N, 3, 3) and (B, N, 3) float64."""
    R0, T0 = prior(s, seeds, length)
    R, T = release_sample(s, R0, T0, steps, sc)
    return R, T - T.mean(-2, keepdim=True), R0, T0
