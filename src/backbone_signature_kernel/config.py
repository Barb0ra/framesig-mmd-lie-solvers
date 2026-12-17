"""Kernel configurations: the fitted configuration of the paper, and fitting one on a calibration set of backbones."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from importlib import resources

import numpy as np

from .kernel import contact_channel, contacts, kernel_pairs, step_twists
from .se3 import group_mean, log, steps

SCALINGS = ("identity", "coordinate", "whitening")
NORMALISATIONS = ("cosine", "tensor")


def _eps_name(eps: float) -> str:
    """'1e-3' for 0.001."""
    return f"{eps:.0e}".replace("e-0", "e-")


@dataclass(frozen=True)
class KernelConfig:
    """Centring, inner product W, path length L, time step, length exponent, contact weight, normalisation and
    dyadic order; the defaults are the paper's."""

    centre: bool = True
    scaling: str = "whitening"
    eps: float = 1e-3
    path_length: float = 13.0
    time: float | None = 0.25
    length_exponent: float = 0.5
    radial: float | None = 0.5
    normalisation: str = "cosine"
    dyadic_order: int = 2

    def __post_init__(self):
        if self.scaling not in SCALINGS:
            raise ValueError(f"scaling must be one of {SCALINGS}, got {self.scaling!r}")
        if self.normalisation not in NORMALISATIONS:
            raise ValueError(f"normalisation must be one of {NORMALISATIONS}, got {self.normalisation!r}")
        if self.scaling == "whitening" and float(_eps_name(self.eps)) != self.eps:
            raise ValueError(f"eps must have one significant digit, got {self.eps}")
        if not (isinstance(self.dyadic_order, int) and self.dyadic_order >= 0):
            raise ValueError(f"dyadic_order must be a non-negative integer, got {self.dyadic_order!r}")

    @property
    def name(self) -> str:
        """Name such as 'centred-whitening1e-3-L13-t0.25-a0.5-rcc0.5-order2', settings that are off omitted."""
        scaling = self.scaling + (_eps_name(self.eps) if self.scaling == "whitening" else "")
        parts = ["centred" if self.centre else "raw", scaling, f"L{self.path_length:g}"]
        if self.time is not None:
            parts.append(f"t{self.time:g}")
        if self.length_exponent != 0:
            parts.append(f"a{self.length_exponent:g}")
        if self.radial is not None:
            parts.append(f"rcc{self.radial:g}")
        if self.normalisation != "cosine":
            parts.append(self.normalisation)
        parts.append(f"order{self.dyadic_order}")
        return "-".join(parts)


PAPER = KernelConfig()


def path_scale(twists: np.ndarray, path_length: float, factors: np.ndarray | None = None) -> float:
    """lambda with which (B, N - 1, 6) increments, each path multiplied by its entry of (B,) `factors`, have mean
    path length sum_n |lambda xi_n| equal to `path_length`."""
    lengths = np.linalg.norm(twists, axis=-1).sum(axis=-1)
    return float(path_length / (lengths if factors is None else np.asarray(factors) * lengths).mean())


def coordinate_scaling(twists: np.ndarray) -> np.ndarray:
    """(6, 6) diagonal W giving each coordinate of (..., 6) twists unit variance."""
    return np.diag(np.var(np.reshape(twists, (-1, 6)), axis=0, ddof=1) ** -0.5)


def whitening(twists: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """(6, 6) W = (Sigma + eps mu_max I)^(-1/2), Sigma the covariance of (..., 6) twists and mu_max its largest
    eigenvalue."""
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(np.reshape(twists, (-1, 6)), rowvar=False))
    return eigenvectors @ np.diag((eigenvalues + eps * eigenvalues.max()) ** -0.5) @ eigenvectors.T


def fit(frames: list[np.ndarray], config: KernelConfig = PAPER) -> tuple[dict, dict]:
    """(keyword arguments of the kernel functions, fitted numbers) of `config` on a list of (N_i, 4, 4) frames."""
    frames = list(frames)
    mean = group_mean(np.concatenate([steps(f) for f in frames])) if config.centre else None
    per_protein = [step_twists(f, mean) for f in frames]
    twists = np.concatenate(per_protein)
    padded = np.zeros((len(per_protein), max(map(len, per_protein)), 6))  # zero rows add nothing to a path length
    for i, protein in enumerate(per_protein):
        padded[i, :len(protein)] = protein
    lengths = np.array([len(f) for f in frames])
    if config.scaling == "coordinate":
        w = coordinate_scaling(twists)
    elif config.scaling == "whitening":
        w = whitening(twists, config.eps)
    else:
        w = np.eye(6)
    scale = path_scale(padded @ w.T, config.path_length, factors=lengths ** -float(config.length_exponent))

    # the time and contact channels are set relative to the mean scaled twist, before the length exponent
    twist_step = float(np.linalg.norm(scale * twists @ w.T, axis=-1).mean())
    time_step = None if config.time is None else config.time * twist_step
    radial = radial_centre = radial_step = None
    if config.radial is not None:
        radial_centre = float(np.concatenate([contacts(f) for f in frames]).mean())
        radial_step = float(np.concatenate([np.abs(np.diff(contact_channel(f, radial_centre), axis=-1))
                                            for f in frames]).mean())
        if radial_step == 0:
            raise ValueError("the contact channel does not move on the calibration frames")
        radial = config.radial * twist_step / radial_step

    kernel = {"mean": mean, "scaling": scale * w, "time_step": time_step, "length_exponent": config.length_exponent,
              "radial": radial, "radial_centre": radial_centre, "dyadic_order": config.dyadic_order}
    tensor_c = None
    if config.normalisation == "tensor":
        # C is the median self-kernel of the calibration set, solved at dyadic order 4 whatever the kernel's order
        tensor_c = float(np.median(kernel_pairs(frames, frames, **(kernel | {"dyadic_order": 4}))))
    fitted = {
        "lambda": scale,
        "eigenvalues": np.linalg.eigvalsh(np.cov(np.reshape(twists, (-1, 6)), rowvar=False)).tolist(),
        "mean_twist": None if mean is None else log(mean).tolist(),
        "mean_step_norm": float(np.linalg.norm(twists, axis=-1).mean()),
        "mean_twist_step": twist_step,
        "mean_radial_step": radial_step,
        "radial_scale": radial,
        "radial_centre": radial_centre,
        "tensor_c": tensor_c,
        "w_diagonal": (np.diag(kernel["scaling"]) / scale).tolist(),
        "time_step": time_step,
    }
    return kernel, fitted


def save(path, config: KernelConfig, kernel: dict, fitted: dict) -> None:
    """Writes a fitted configuration to a JSON file that `load` reads."""
    arrays = {key: (value.tolist() if isinstance(value, np.ndarray) else value) for key, value in kernel.items()}
    with open(path, "w") as f:
        json.dump({"name": config.name, "config": asdict(config), "kernel": arrays, "fitted": fitted}, f, indent=1)


def load(path) -> dict:
    """Keyword arguments of the kernel functions stored by `save`."""
    with open(path) as f:
        return _kernel(json.load(f))


def _kernel(stored: dict) -> dict:
    kernel = dict(stored["kernel"])
    for key in ("mean", "scaling"):
        if kernel[key] is not None:
            kernel[key] = np.array(kernel[key])
    return kernel


def paper() -> dict:
    """Keyword arguments of the kernel functions for the paper's configuration, fitted on its calibration set."""
    return _kernel(json.loads(resources.files(__package__).joinpath("paper.json").read_text()))
