"""FoldFlow's released checkpoints (DreamFold/FoldFlow at tag 0.2.0: FoldFlow-2, FoldFlow-1 OT and base) as fields on
SO(3)^N x R^{3N}, for sample.py. The clone must be importable (on PYTHONPATH); FoldFlow's `Experiment` makes its
checkpoint folders (`ckpt/` or `None/`) in the working directory.

s = 1 - t is the forward time; the field is FoldFlow's own vector field with the sign of its reverse step, and the
annealed rotation field is the release's inference scaling 10 (RATE["annealed"]).
"""

import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

SHA256 = {"ff2_base.pth": "2d19aa3624cb9f34081ae028745cfcfc4142dd634635c226d4104d9298637666",
          "foldflow-ot.pth": "3f495e3720a74d8abf78188abc342720150eba9c7a0d285d265b5b92cd4dcb9d",
          "foldflow-base.pth": "64112606837e246cd8649ab94ff4d8b6e6bfefca127a82d07db08d5615591c4a"}
MODELS = {  # weights, inference_scaling (None: the inference config's 10, the release's annealing)
    "ff2": ("ff2_base.pth", None),
    "ff2_trained_rot": ("ff2_base.pth", -0.01),
    "ff1_ot": ("foldflow-ot.pth", -0.01),
    "ff1_ot_rot10": ("foldflow-ot.pth", None),
    "ff1_base": ("foldflow-base.pth", -0.01),
    "ff1_base_rot10": ("foldflow-base.pth", None),
}
VARIANTS = {("ff2", "annealed"): "ff2", ("ff2", "trained"): "ff2_trained_rot",  # (model, field): MODELS key
            ("ff1_ot", "annealed"): "ff1_ot_rot10", ("ff1_ot", "trained"): "ff1_ot",
            ("ff1_base", "annealed"): "ff1_base_rot10", ("ff1_base", "trained"): "ff1_base"}
RATE = {"annealed": 10.0, "trained": None}  # rotation clock of the exponential methods
MIN_T = 0.01
RELEASED_EXTRA = 1  # the released loop's call before its first step
PER = {"fresh": 2, "previous": 1}  # model calls a step


def clone():
    """The clone of DreamFold/FoldFlow under $MODELS_DIR, with the checkpoints in its folder ckpt/."""
    return Path(os.environ["MODELS_DIR"]) / "FoldFlow"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load(model="ff2", field=None, precision="tf32"):
    """FoldFlow's `Sampler` for MODELS[model], or VARIANTS[model, field] if `field` is given, with the inference
    config; ESMFold replaced by a stub (not needed). `precision` "tf32" keeps TF32 as the release's `Experiment` sets
    it, "fp32" turns it off after the Sampler is built."""
    if field is not None:
        model = VARIANTS[model, field]
    weights, inference_scaling = MODELS[model]
    import esm
    from hydra import compose, initialize_config_dir
    from runner.inference import Sampler

    assert _sha256(clone() / "ckpt" / weights) == SHA256[weights], weights
    esm.pretrained.esmfold_v1 = lambda: torch.nn.Identity()
    with initialize_config_dir(config_dir=str(clone() / "runner" / "config"), version_base=None):
        conf = compose("inference", overrides=[
            f"inference.weights_path={clone() / 'ckpt' / weights}",
            f"inference.pt_hub_dir={Path(os.environ['MODELS_DIR']) / 'hub'}",
            f"inference.output_dir={tempfile.mkdtemp()}",
            *([] if weights.startswith("ff2") else ["model=benchmark"]),
            *([] if inference_scaling is None else [f"flow_matcher.so3.inference_scaling={inference_scaling}"])])
    s = Sampler(conf)
    assert s._fm_conf.min_t == MIN_T, s._fm_conf.min_t
    assert torch.backends.cuda.matmul.allow_tf32  # set by train.Experiment, as the release runs
    if precision == "fp32":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    else:
        assert precision == "tf32", precision
    s.model_name = model
    return s


def network(s):
    """The network module whose forward pass is one model call."""
    return s.exp.model


def split(rigids):
    """(B, N, 3, 3) rotations and (B, N, 3) translations (Å, float64) of (B, N, 7) tensor-7 rigids."""
    from openfold.utils import rigid_utils as ru

    r = ru.Rigid.from_tensor_7(rigids)
    return r.get_rots().get_rot_mats().double(), r.get_trans().double()


def join(R, T):
    """(B, N, 7) tensor-7 rigids of (B, N, 3, 3) rotations and (B, N, 3) translations."""
    from openfold.utils import rigid_utils as ru

    return ru.Rigid(ru.Rotation(rot_mats=R.float()), T.float()).to_tensor_7()


def prior_rigids(s, seeds, length):
    """(B, N, 7) prior rigids of each seed as `sample_ref` returns them (float64, on the CPU), numpy's global generator
    and torch's seeded per seed, so a seed's prior does not depend on the others."""
    out = []
    for seed in seeds:
        np.random.seed(seed), torch.manual_seed(seed)
        out.append(torch.as_tensor(np.asarray(s.flow_matcher.sample_ref(n_samples=length, as_tensor_7=True)["rigids_t"])))
    return torch.stack(out)


def prior(s, seeds, length, centre=True):
    """(B, N, 3, 3), (B, N, 3) prior of each seed; translations centred if `centre` (FoldFlow centres them at its
    first step)."""
    R, T = split(prior_rigids(s, seeds, length))
    if centre:
        T = T - T.mean(-2, keepdim=True)
    return R.to(s.device), T.to(s.device)


class Field:
    """f(R, T, s) -> (omega, v) of a loaded Sampler with self-conditioning `sc` ("none" or "fresh"); counts model
    calls in `calls`. omega is the body-frame angular velocity (dR/ds = R hat(omega)), v the translation velocity in
    Å per unit s with its mean over residues removed, both float64 on the sampler's device."""

    def __init__(self, s, sc="none"):
        assert sc in ("none", "fresh"), "sc previous is not a vector field"
        self.s, self.sc, self.calls = s, sc, 0
        self.scaling = float(s.flow_matcher._r3_fm._r3_conf.coordinate_scaling)

    def feats(self, R, T):
        """The model's input dictionary for (B, N, 3, 3), (B, N, 3)."""
        b, n = T.shape[:2]
        f = {"res_mask": torch.ones(b, n), "seq_idx": torch.arange(1, n + 1).expand(b, n), "fixed_mask": torch.zeros(b, n),
             "torsion_angles_sin_cos": torch.zeros(b, n, 7, 2), "sc_ca_t": torch.zeros(b, n, 3),
             "aatype": torch.zeros(b, n, dtype=torch.int32), "chain_idx": torch.zeros(b, n, dtype=torch.int32)}
        f = {k: v.to(self.s.device) for k, v in f.items()}
        f["rigids_t"] = join(R, T).to(self.s.device)
        return f

    def outputs(self, R, T, t):
        """The model's rot_vectorfield (B, N, 3, 3), trans_vectorfield (B, N, 3) and predicted rigids (B, N, 7) at t."""
        exp = self.s.exp
        f = exp._set_t_feats(self.feats(R, T), float(t), torch.ones((T.shape[0],), device=self.s.device))
        with torch.no_grad():
            if self.sc == "fresh":
                f["sc_ca_t"] = exp.model(f)["rigids"][..., 4:]
                self.calls += 1
            out = exp.model(f)
            self.calls += 1
        return out["rot_vectorfield"], out["trans_vectorfield"], out["rigids"]

    def __call__(self, R, T, s):
        u, w, _ = self.outputs(R, T, 1.0 - s)
        # FoldFlow's step is R exp(dt R^T (-u)) and T + (-w dt) / coordinate_scaling, then centring
        omega = _vee(-(R.transpose(-1, -2) @ u.double()))
        v = -w.double() / self.scaling
        return omega, v - v.mean(-2, keepdim=True)


def _vee(w):
    return torch.stack([w[..., 2, 1], w[..., 0, 2], w[..., 1, 0]], -1)


def released(s, seeds, length, steps, sc="previous"):
    """R, T, R0, T0: the final state of `loop` at `steps` steps from each seed's prior, and that prior (translations
    centred), (B, N, 3, 3) and (B, N, 3) float64."""
    rigids = prior_rigids(s, seeds, length)
    R, T, _ = loop(s, rigids, steps, sc)
    R0, T0 = split(rigids)
    return R, T, R0.to(s.device), (T0 - T0.mean(-2, keepdim=True)).to(s.device)


def loop(s, rigids, steps, sc="previous"):
    """(B, N, 3, 3), (B, N, 3) final state and the model calls of FoldFlow's `inference_fn` from (B, N, 7) prior
    `rigids`: its grid (`steps` times from 1 to min_t, each stepped by their spacing), the rotation field as loaded,
    inputs built as `Sampler.sample` builds them. sc "previous" is the release's own self-conditioning, the previous
    step's prediction with one call before the first step; "fresh" instead makes one call at the current state from
    a zero input at every step and feeds that prediction in, as training does it."""
    from foldflow.data import utils as du
    from openfold.utils import rigid_utils as ru

    b, n = rigids.shape[:2]
    feats = {"res_mask": np.ones((b, n)), "seq_idx": torch.arange(1, n + 1).expand(b, n), "fixed_mask": np.zeros((b, n)),
             "torsion_angles_sin_cos": np.zeros((b, n, 7, 2)), "sc_ca_t": np.zeros((b, n, 3)),
             "aatype": torch.zeros(b, n, dtype=torch.int32), "chain_idx": torch.zeros(b, n, dtype=torch.int32),
             "rigids_t": rigids}
    feats = {k: torch.as_tensor(v).to(s.device) for k, v in feats.items()}
    exp, fm = s.exp, s._fm_conf
    assert exp._model_conf.embed.embed_self_conditioning
    assert sc in ("previous", "fresh"), sc
    times = np.linspace(fm.min_t, 1.0, steps)[::-1]
    dt, ones, flow_mask = times[0] - times[1], torch.ones((b,), device=s.device), np.ones((b, n))
    zeros = feats["sc_ca_t"]
    with torch.no_grad():
        if sc == "previous":
            feats["sc_ca_t"] = exp.model(exp._set_t_feats(feats, times[0], ones))["rigids"][..., 4:]
        for t in times:
            if sc == "fresh":
                feats["sc_ca_t"] = exp.model(
                    exp._set_t_feats({**feats, "sc_ca_t": zeros}, t, ones))["rigids"][..., 4:]
            out = exp.model(exp._set_t_feats(feats, t, ones))
            if sc == "previous":
                feats["sc_ca_t"] = out["rigids"][..., 4:]
            _, _, rigid = s.flow_matcher.reverse(
                rigid_t=ru.Rigid.from_tensor_7(feats["rigids_t"]), rot_vectorfield=du.move_to_np(out["rot_vectorfield"]),
                trans_vectorfield=du.move_to_np(out["trans_vectorfield"]), flow_mask=flow_mask, t=t, dt=dt, center=True,
                noise_scale=fm.noise_scale)
            feats["rigids_t"] = rigid.to_tensor_7().to(s.device)
    R, T = split(feats["rigids_t"])
    return R, T, (steps + RELEASED_EXTRA if sc == "previous" else PER[sc] * steps)
