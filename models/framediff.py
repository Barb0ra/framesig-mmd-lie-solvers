"""FrameDiff's released checkpoint (jasonkyuyim/se3_diffusion) for the released and setting stages of sample.py.

The sampling modification of
its paper is a noise scale on the Brownian term alone: NOISE["trained"] = 1 is the reverse process as trained and
NOISE["annealed"] the released 0.1, under the field names of the other models. The self-conditioning input is the
previous step's prediction ("previous", the release's loop) or a prediction at the current state from a zero input
("fresh", two model calls a step). The Brownian draws come from one stream per seed (`noise`), so a protein's noise
does not depend on its batch or the setting. There is no `Field`: the reverse process is not an ODE.
"""

import contextlib
import functools
import hashlib
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

SHA256 = "b9837036e673e9e4b1e3091e88b300e0f9bef5ac961d4aa08e77e5b75c9eb081"  # weights/paper_weights.pth
PACKAGES = ("data", "model", "openfold")  # the release's top-level folders this adapter imports
NOISE = {"annealed": 0.1, "trained": 1.0}  # the reverse SDE's noise scale: as released, as trained
SC = ("previous", "fresh")
RELEASED_STEPS = 500  # inference.diffusion.num_t
MIN_T = 0.01  # inference.diffusion.min_t, the final time t of the reverse process (its prior is t = 1)
RELEASED_EXTRA = 1  # the released loop's call before its first step
PER = {"fresh": 2, "previous": 1}  # model calls a step
NOISE_SALT = 20261006  # the noise streams' namespace, apart from the priors' np.random.seed(seed)
# the dtype of the release's own process: its index embedding and `_assemble_rigid` take torch's default dtype, so
# every computation here runs with that default set to float32 (`_as_released`) whatever the caller's is
DTYPE = torch.float32


def clone():
    """The clone of jasonkyuyim/se3_diffusion under $MODELS_DIR, with the paper's weights in weights/."""
    return Path(os.environ["MODELS_DIR"]) / "se3_diffusion"


def cache():
    """The folder of the IGSO3 tables, which the clone would otherwise write inside itself."""
    return Path(os.environ["MODELS_DIR"]) / "framediff_igso3"


def checkpoint():
    return clone() / "weights" / "paper_weights.pth"


def _clone_imports():
    """Registers the release's top-level folders (no __init__.py) as packages of the clone's folders."""
    for name in PACKAGES:
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
            sys.modules[name].__path__ = [str(clone() / name)]
    import data.se3_diffuser
    import model.score_network


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def set_precision(precision):
    """The release's own precision ("tf32": torch's defaults, TF32 off for matmul and on for cuDNN) or float32
    everywhere ("fp32")."""
    assert precision in ("tf32", "fp32"), precision
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = precision == "tf32"


def config(device="cuda"):
    """The inference config with the checkpoint's model config merged into it as `Sampler._load_ckpt` merges it, and
    the checkpoint's weights."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    with initialize_config_dir(config_dir=str(clone() / "config"), version_base=None):
        cfg = compose("inference", overrides=[f"inference.weights_path={checkpoint()}",
                                              f"diffuser.so3.cache_dir={cache()}"])
    OmegaConf.set_struct(cfg, False)
    weights = torch.load(checkpoint(), map_location=device, weights_only=False)
    cfg.model = OmegaConf.merge(cfg.model, weights["conf"].model)
    return cfg, weights


def load(model="framediff", field="annealed", precision="tf32", device="cuda"):
    """The release's `ScoreNetwork` (eval) and `SE3Diffuser` built as `Experiment.__init__` builds them, as a
    namespace (net, diffuser, field, device, cfg)."""
    assert model == "framediff" and field in NOISE, (model, field)
    assert _sha256(checkpoint()) == SHA256, checkpoint()
    _clone_imports()
    from data import se3_diffuser
    from model import score_network

    cache().mkdir(parents=True, exist_ok=True)
    cfg, weights = config(device)
    with _default_dtype():
        diffuser = se3_diffuser.SE3Diffuser(cfg.diffuser)
        net = score_network.ScoreNetwork(cfg.model, diffuser)
        net.load_state_dict({k.replace("module.", ""): v for k, v in weights["model"].items()})
        net = net.to(device).eval()
    assert next(net.parameters()).dtype == DTYPE, next(net.parameters()).dtype
    d = cfg.inference.diffusion
    assert (d.num_t, d.min_t, d.noise_scale) == (RELEASED_STEPS, MIN_T, NOISE["annealed"]), d
    assert cfg.model.embed.embed_self_conditioning
    set_precision(precision)
    return types.SimpleNamespace(net=net, diffuser=diffuser, field=field, device=torch.device(device), cfg=cfg)


@contextlib.contextmanager
def _default_dtype():
    """torch's default dtype set to DTYPE while the block runs, and put back after."""
    before = torch.get_default_dtype()
    torch.set_default_dtype(DTYPE)
    try:
        yield
    finally:
        torch.set_default_dtype(before)


def _as_released(fn):
    """`fn` run at DTYPE, whatever torch's default dtype is where it is called from."""
    @functools.wraps(fn)
    def run(*args, **keys):
        with _default_dtype():
            return fn(*args, **keys)
    return run


def network(s):
    """The network module whose forward pass is one model call."""
    return s.net


def split(rigids):
    """(B, N, 3, 3) rotations and (B, N, 3) translations (Å, float64) of (B, N, 7) tensor-7 rigids."""
    from openfold.utils import rigid_utils as ru

    r = ru.Rigid.from_tensor_7(rigids)
    return r.get_rots().get_rot_mats().double(), r.get_trans().double()


@_as_released
def prior_rigids(s, seeds, length):
    """(B, N, 7) prior rigids of each seed as `sample_ref` returns them (float32, on the CPU), numpy's global
    generator seeded per seed."""
    out = []
    for seed in seeds:
        np.random.seed(seed)
        out.append(s.diffuser.sample_ref(n_samples=length, as_tensor_7=True)["rigids_t"])
    return torch.stack(out)


def prior(s, seeds, length, centre=True):
    """(B, N, 3, 3), (B, N, 3) float64 prior of each seed on the model's device; translations centred if `centre`."""
    R, T = split(prior_rigids(s, seeds, length))
    if centre:
        T = T - T.mean(-2, keepdim=True)
    return R.to(s.device), T.to(s.device)


def noise(seeds, length, steps):
    """(B, steps - 1, N, 3) rotation and (B, steps - 1, N, 3) translation Brownian draws of the reverse steps, one
    stream per seed."""
    z = np.stack([np.random.default_rng([NOISE_SALT, int(seed)]).standard_normal((steps - 1, 2, length, 3))
                  for seed in seeds])
    return z[:, :, 0], z[:, :, 1]


def noise_seeds(z_rot, z_trans):
    """(S,) sha256 of each seed's rotation and translation noise stream."""
    return np.array([hashlib.sha256(r.tobytes() + t.tobytes()).hexdigest() for r, t in zip(z_rot, z_trans)])


def feats(s, rigids):
    """The model's input dictionary for (B, N, 7) tensor-7 rigids, as `Sampler.sample` builds it (sc_ca_t zero)."""
    b, n = rigids.shape[:2]
    f = {"res_mask": torch.ones(b, n, dtype=DTYPE), "fixed_mask": torch.zeros(b, n, dtype=DTYPE),
         "seq_idx": torch.arange(1, n + 1).expand(b, n),
         "torsion_angles_sin_cos": torch.zeros(b, n, 7, 2, dtype=DTYPE), "sc_ca_t": torch.zeros(b, n, 3, dtype=DTYPE)}
    f = {k: v.to(s.device) for k, v in f.items()}
    f["rigids_t"] = rigids.to(s.device)
    return f


def set_t(s, f, t):
    """`Experiment._set_t_feats` on the input dictionary: the time and the diffuser's two score scalings at t."""
    ones = torch.ones(f["rigids_t"].shape[0], device=s.device, dtype=DTYPE)
    rot, trans = s.diffuser.score_scaling(t)
    f["t"], f["rot_score_scaling"], f["trans_score_scaling"] = t * ones, rot * ones, trans * ones
    return f


@_as_released
def predict(s, f):
    """The network's output dict (rigids, rot_score, trans_score, psi) for an input dictionary; one model call."""
    with torch.no_grad():
        return s.net(f)


def _np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def coefficients(s, t):
    """(g_rot, g_trans, b_t, coordinate scaling) of the release's diffusers at time t."""
    so3, r3 = s.diffuser._so3_diffuser, s.diffuser._r3_diffuser
    return (float(so3.diffusion_coef(t)), float(r3.diffusion_coef(t)), float(r3.b_t(t)),
            float(r3._r3_conf.coordinate_scaling))


def reverse_arrays(rot, trans, rot_score, trans_score, t, dt, noise_scale, z_rot, z_trans, coef):
    """(B, N, 3) rotation vectors and (B, N, 3) translations in Å after one reverse step of `so3_diffuser.reverse`
    and `r3_diffuser.reverse` (centred), with the Brownian draws `z_rot`, `z_trans` given; the noise scale multiplies
    the Brownian term alone."""
    g_rot, g_trans, b_t, scaling = coef
    perturb = g_rot ** 2 * rot_score * dt + g_rot * np.sqrt(dt) * (noise_scale * z_rot)
    rot = (Rotation.from_rotvec(rot.reshape(-1, 3)) * Rotation.from_rotvec(perturb.reshape(-1, 3))
           ).as_rotvec().reshape(rot.shape)
    x = trans * scaling
    f_t = -1 / 2 * b_t * x
    x = x - ((f_t - g_trans ** 2 * trans_score) * dt + g_trans * np.sqrt(dt) * (noise_scale * z_trans))
    return rot, (x - x.mean(-2, keepdims=True)) / scaling


@_as_released
def reverse_step(s, rigids, rot_score, trans_score, t, dt, noise_scale, z_rot, z_trans):
    """(B, N, 7) state after one reverse step from (B, N, 7) `rigids`: `se3_diffuser.reverse` with the Brownian
    draws given, through the release's own conversions, so the state is its tensor-7 float32 at every step."""
    from data.se3_diffuser import _assemble_rigid, _extract_trans_rots
    from openfold.utils import rigid_utils as ru

    trans, rot = _extract_trans_rots(ru.Rigid.from_tensor_7(rigids))
    rot, trans = reverse_arrays(rot, trans, _np(rot_score), _np(trans_score), t, dt, noise_scale, _np(z_rot),
                                _np(z_trans), coefficients(s, t))
    return _assemble_rigid(rot, trans).to_tensor_7().to(rigids.device)


def loop(s, rigids, steps, sc, z_rot, z_trans):
    """(B, N, 7) sample and the model calls of `Experiment.inference_fn` from (B, N, 7) prior `rigids`: its grid
    (`steps` times from 1 down to MIN_T, stepped by its own dt = 1 / steps), the noise scale NOISE[s.field] on the
    Brownian term, self-conditioning `sc` and the reverse steps' draws `z_rot`, `z_trans` (B, steps - 1, N, 3). The
    sample is the prediction at the last state, made with the time input of the time point before."""
    assert sc in SC, sc
    noise_scale = NOISE[s.field]
    times = np.linspace(MIN_T, 1.0, steps)[::-1]
    dt = 1.0 / steps  # the release's dt, which is not the grid's spacing (1 - MIN_T) / (steps - 1)
    f, calls = feats(s, rigids), 0
    if sc == "previous":
        f = set_t(s, f, times[0])
        f["sc_ca_t"] = predict(s, f)["rigids"][..., 4:]
        calls += 1
    for i, t in enumerate(times):
        if t > MIN_T:
            f = set_t(s, f, t)
        if sc == "fresh":
            f["sc_ca_t"] = torch.zeros_like(f["sc_ca_t"])
            f["sc_ca_t"] = predict(s, f)["rigids"][..., 4:]
            calls += 1
        out = predict(s, f)
        calls += 1
        if t <= MIN_T:
            return out["rigids"], calls
        if sc == "previous":
            f["sc_ca_t"] = out["rigids"][..., 4:]
        f["rigids_t"] = reverse_step(s, f["rigids_t"], out["rot_score"], out["trans_score"], float(t), dt,
                                     noise_scale, z_rot[:, i], z_trans[:, i])
    raise ValueError(f"the grid of {steps} steps never reached MIN_T = {MIN_T}")


def released(s, seeds, length, steps, sc="previous"):
    """R, T, R0, T0: the sample of `loop` under the loaded field and `sc` from each seed's prior, and that prior
    (translations centred), (B, N, 3, 3) and (B, N, 3) float64. Each seed's noise digest is left on `s.noise_seed`."""
    rigids = prior_rigids(s, seeds, length)
    z_rot, z_trans = noise(seeds, length, steps)
    sample, _ = loop(s, rigids.to(s.device), steps, sc, z_rot, z_trans)
    R, T = split(sample)
    R0, T0 = split(rigids)
    s.noise_seed = noise_seeds(z_rot, z_trans)
    return R, T, R0.to(s.device), (T0 - T0.mean(-2, keepdim=True)).to(s.device)
