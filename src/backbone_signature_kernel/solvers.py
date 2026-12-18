"""Lie group integrators on SO(3)^N x R^{3N} in torch float64: Lie-Euler, RKMK-2 (Heun), RKMK-4, Lie Adams-Bashforth
(ab2, ab3) and the exponential methods toward a flow-matching prediction (expheun, etdrk4).

The state is (R, T) with R (..., N, 3, 3) rotations and T (..., N, 3). A field is `f(R, T, s) -> (omega, v)` with
omega the body-frame angular velocity, dR/ds = R hat(omega), and v = dT/ds. Translations are not
re-centred, so they stay mean-free only if v is. The state is held in float64 and returned in float64; the field is
called with the dtype of the initial state (a float32 network takes a float32 initial state) and its outputs are cast
to float64.
"""

import math

import torch

TABLEAUX = {  # a (stage coefficients), b (weights), c (stage times), order
    "euler": ([[0.0]], [1.0], [0.0], 1),
    "heun": ([[0.0, 0.0], [1.0, 0.0]], [0.5, 0.5], [0.0, 1.0], 2),
    "rk4": ([[0.0, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0], [0.0, 0.5, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            [1 / 6, 1 / 3, 1 / 3, 1 / 6], [0.0, 0.5, 0.5, 1.0], 4),
}
ADAMS_BASHFORTH = {1: [1.0], 2: [1.5, -0.5], 3: [23 / 12, -16 / 12, 5 / 12]}  # weights of f_n, f_{n-1}, ...
MULTISTEP = {"ab2": 2, "ab3": 3}  # order
EXTRAPOLATION = ("expheun", "etdrk4")
STAGES = {"expheun": 2, "etdrk4": 4}  # field calls a step
_SMALL = 1e-8


def hat(w):
    """(..., 3, 3) skew matrices of (..., 3) vectors."""
    x, y, z = w[..., 0], w[..., 1], w[..., 2]
    o = torch.zeros_like(x)
    return torch.stack([torch.stack([o, -z, y], -1), torch.stack([z, o, -x], -1), torch.stack([-y, x, o], -1)], -2)


def vee(w):
    """(..., 3) vectors of (..., 3, 3) skew matrices."""
    return torch.stack([w[..., 2, 1], w[..., 0, 2], w[..., 1, 0]], -1)


def so3_exp(w):
    """(..., 3, 3) exp(hat(w)) of (..., 3) by Rodrigues' formula."""
    phi = torch.linalg.norm(w, dim=-1, keepdim=True)[..., None]
    small = phi < _SMALL
    a = torch.where(small, 1 - phi ** 2 / 6, torch.sin(phi) / torch.where(small, torch.ones_like(phi), phi))
    b = torch.where(small, 0.5 - phi ** 2 / 24, (1 - torch.cos(phi)) / torch.where(small, torch.ones_like(phi), phi) ** 2)
    k = hat(w)
    eye = torch.eye(3, dtype=w.dtype, device=w.device).expand(k.shape)
    return eye + a * k + b * (k @ k)


def so3_log(r):
    """(..., 3) logs of (..., 3, 3) rotations, angle in [0, pi]."""
    w = vee(r - r.transpose(-1, -2)) / 2  # sin(phi) * axis
    s = torch.linalg.norm(w, dim=-1, keepdim=True)
    c = ((r[..., 0, 0] + r[..., 1, 1] + r[..., 2, 2] - 1) / 2)[..., None]
    phi = torch.atan2(s, c)
    small = phi < _SMALL
    antisymmetric = w * torch.where(small, 1 + phi ** 2 / 6, phi / torch.where(small, torch.ones_like(s), s))
    # past a quarter turn the axis comes from sym(R) - cos(phi) I = (1 - cos(phi)) a a^T, its sign from w
    eye = torch.eye(3, dtype=r.dtype, device=r.device)
    b = (r + r.transpose(-1, -2)) / 2 - c[..., None] * eye
    column = torch.diagonal(b, dim1=-2, dim2=-1).argmax(-1)
    a = torch.nn.functional.normalize(torch.take_along_dim(b, column[..., None, None], -1)[..., 0], dim=-1)
    a = torch.where((a * w).sum(-1, keepdim=True) < 0, -a, a)
    return torch.where(c < 0, phi * a, antisymmetric)


def dexpinv(u, k, order):
    """dexp^{-1}_{-u}(k) on so(3), truncated for a method of `order`: k + u x k / 2 + u x (u x k) / 12."""
    if order <= 2:
        return k
    out = k + torch.cross(u, k, dim=-1) / 2
    if order >= 4:
        out = out + torch.cross(u, torch.cross(u, k, dim=-1), dim=-1) / 12
    return out


def step(field, R, T, s, h, method):
    """(R, T) at s + h after one step of an RKMK `method` from (R, T) at s, and the number of field calls."""
    a, b, c, order = TABLEAUX[method]
    ks = []
    for i, (ai, ci) in enumerate(zip(a, c)):
        u_w = sum((h * aij * kj[0] for aij, kj in zip(ai[:i], ks)), torch.zeros_like(T))
        u_v = sum((h * aij * kj[1] for aij, kj in zip(ai[:i], ks)), torch.zeros_like(T))
        omega, v = field(R @ so3_exp(u_w), T + u_v, s + ci * h)
        ks.append((dexpinv(u_w, omega, order), v))
    w = sum((h * bi * k[0] for bi, k in zip(b, ks)), torch.zeros_like(T))
    v = sum((h * bi * k[1] for bi, k in zip(b, ks)), torch.zeros_like(T))
    return R @ so3_exp(w), T + v, len(ks)


def _in(field, dtype):
    """`field` called with states of `dtype`, the dtype of the initial state, its outputs cast to float64."""
    if dtype == torch.float64:
        return field
    return lambda R, T, s: tuple(x.double() for x in field(R.to(dtype), T.to(dtype), s))


def _check_steps(steps):
    if steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}; steps_for gives 0 if the budget fits no step")


def integrate(field, R, T, s0, s1, steps, method, record=None):
    """(R, T) at s1 after `steps` equal steps of an RKMK or multistep `method` from s0, and the field calls made;
    `record(R, T, s)` is called after every step if given."""
    _check_steps(steps)
    if method in MULTISTEP:
        return integrate_multistep(field, R, T, s0, s1, steps, method, record)
    call = _in(field, R.dtype)
    R, T = R.double(), T.double()
    h, calls = (s1 - s0) / steps, 0
    for i in range(steps):
        R, T, n = step(call, R, T, s0 + i * h, h, method)
        calls += n
        if record is not None:
            record(R, T, s0 + (i + 1) * h)
    return R, T, calls


def _per_step(method):
    """Field calls a step of an RKMK or exponential method, None for a multistep one; KeyError for an unknown name."""
    if method in TABLEAUX:
        return len(TABLEAUX[method][1])
    if method in STAGES:
        return STAGES[method]
    MULTISTEP[method]


def calls(method, steps):
    """Field calls of `steps` steps of `method`; ab3 makes one more, in its Heun start."""
    per = _per_step(method)
    return steps * per if per else steps + (method == "ab3")


def steps_for(method, budget):
    """The largest number of steps of `method` within `budget` field calls, 0 if not even one step fits."""
    per = _per_step(method)
    return budget // per if per else max(0, budget - (method == "ab3"))


def _note_angle(field, angle):
    """Keeps the largest chart angle seen (a tensor) as `field.max_stage_angle`, unless the callable, such as a bound
    method, takes no attributes."""
    try:
        field.max_stage_angle = max(getattr(field, "max_stage_angle", 0.0), float(angle.detach()))
    except AttributeError:
        pass


def _branch(u, guess):
    """(..., N, 3) the vector of the rotation exp(u), |u| <= pi, nearest to `guess` among (|u| + 2 pi k) u / |u|;
    u itself below a half turn, and a zero u takes the axis of `guess`."""
    phi = torch.linalg.norm(u, dim=-1, keepdim=True)
    axis = torch.where(phi > _SMALL, u / phi.clamp_min(_SMALL), torch.nn.functional.normalize(guess, dim=-1))
    k = torch.arange(-6, 7, dtype=u.dtype, device=u.device)
    cand = (phi[..., None, :] + 2 * math.pi * k[:, None]) * axis[..., None, :]  # (..., N, 13, 3)
    best = (cand - guess[..., None, :]).norm(dim=-1).argmin(-1)
    return torch.where((best == 6)[..., None], u, torch.take_along_dim(cand, best[..., None, None], -2)[..., 0, :])


def integrate_multistep(field, R, T, s0, s1, steps, method, record=None):
    """`integrate` for ab2 (started by a Lie-Euler step) or ab3 (started by a Heun step, then ab2).

    ab3 takes u_{n-j} as the logs of R_n^T R_{n-j}, continued past a half turn
    to the vectors nearest -a and -(a + b) + a x b / 2, with a and b the last two step vectors.
    """
    _check_steps(steps)
    order = MULTISTEP[method]
    call = _in(field, R.dtype)
    R, T = R.double(), T.double()
    h, history, n_calls = (s1 - s0) / steps, [], 0  # history: (R, T, omega, v) of past points, newest first
    ws = []  # the last two step vectors, newest first
    for i in range(steps):
        s = s0 + i * h
        omega, v = call(R, T, s)
        n_calls += 1
        history = [(R, T, omega, v)] + history[:order - 1]
        if order == 3 and i == 0:
            o2, v2 = call(R @ so3_exp(h * omega), T + h * v, s + h)
            n_calls += 1
            w = h * (omega + o2) / 2
            R, T = R @ so3_exp(w), T + h * (v + v2) / 2
        else:
            w, dv = torch.zeros_like(T), torch.zeros_like(T)
            if order == 3:
                us = [so3_log(R.transpose(-1, -2) @ Rj) for Rj, _, _, _ in history]
                us[1] = _branch(us[1], -ws[0])
                if len(history) > 2:
                    us[2] = _branch(us[2], -(ws[0] + ws[1]) + torch.cross(ws[0], ws[1], dim=-1) / 2)
                _note_angle(field, max(torch.linalg.norm(u, dim=-1).max() for u in us))
            for j, (b, (Rj, Tj, oj, vj)) in enumerate(zip(ADAMS_BASHFORTH[len(history)], history)):
                w = w + h * b * (oj if order == 2 else dexpinv(us[j], oj, order))
                dv = dv + h * b * vj
            R, T = R @ so3_exp(w), T + dv
        ws = [w] + ws[:1]
        if record is not None:
            record(R, T, s + h)
    return R, T, n_calls


# The exponential methods take a field of the flow-matching form omega = rate(s) log(R^T R^), v = (T^ - T) / (1 - s).
# "expheun" is exponential Heun (Cox and Matthews' ETD2RK per component), order 2. "etdrk4" is
# Cox and Matthews' ETDRK4 on zeta' = rate (-zeta + N), N = zeta + dexpinv_{-zeta}(log(R^T R^)), with R = R_n exp(zeta).


def _phi(z, k):
    """phi_k(z) = sum_j z^j / (j + k)!, by its series for |z| < 0.1."""
    if abs(z) < 0.1:
        return sum(z ** j / math.factorial(j + k) for j in range(12))
    head = sum(z ** j / math.factorial(j) for j in range(k))
    return (math.exp(z) - head) / z ** k


def _dexpinv_full(u, k):
    """dexp^{-1}_{-u}(k) on so(3) in closed form, k + u x k / 2 + c(|u|) u x (u x k), for any u; singular at
    |u| = 2 pi m, m >= 1."""
    phi = torch.linalg.norm(u, dim=-1, keepdim=True)
    small = phi < 1e-3
    safe = torch.where(small, torch.ones_like(phi), phi)
    c = torch.where(small, 1 / 12 + phi ** 2 / 720, (1 - safe / 2 / torch.tan(safe / 2)) / safe ** 2)
    ux = torch.cross(u, k, dim=-1)
    return k + ux / 2 + c * torch.cross(u, ux, dim=-1)


def _etdrk4(R, T, s, h, offsets, clocks):
    """(R, T) after one ETDRK4 step from (R, T) at s; `offsets(zeta, tau, s)` -> (N_R, N_T) at R exp(zeta), T + tau
    costs one field call; `clocks` are the rotation and translation clocks."""
    s_mid = 1 - math.sqrt((1 - s) * (1 - s - h))
    H = [c(s + h) - c(s) for c in clocks]
    th = [(c(s_mid) - c(s)) / Hc for c, Hc in zip(clocks, H)]
    e = [-math.expm1(-t * Hc) for t, Hc in zip(th, H)]
    e2 = [-math.expm1(-(1 - t) * Hc) for t, Hc in zip(th, H)]
    zero = torch.zeros_like(T)
    Nn = offsets(zero, zero, s)
    a = [ek * x for ek, x in zip(e, Nn)]
    Na = offsets(*a, s_mid)
    Nb = offsets(*[ek * x for ek, x in zip(e, Na)], s_mid)
    c =[(1 - ek) * xa + ek * ((1 - 0.5 / t - t) * xn + 0.5 / t * xb) / (1 - t)
         for ek, t, xa, xb, xn in zip(e2, th, a, Nb, Nn)]
    Nc = offsets(*c, s + h)
    out = []
    for Hc, t, xn, xa, xb, xc in zip(H, th, Nn, Na, Nb, Nc):
        p1, p2, p3 = (_phi(-Hc, k) for k in (1, 2, 3))
        b0, bm, b1 = (2 * p3 - (1 + t) * p2 + t * p1) / t, (2 * p3 - p2) / (t * (t - 1)), (2 * p3 - t * p2) / (1 - t)
        out.append(Hc * (b0 * xn + bm * (xa + xb) / 2 + b1 * xc))
    return R @ so3_exp(out[0]), T + out[1]


def _extrapolated_offset(y, H):
    """(..., 3) the line P with P(0) = 0 and P(H) = y averaged over the step with weights exp(-(H - x)): P's slope
    times I_1 / I_0, I_m = int_0^H exp(-(H - x)) x^m dx."""
    I0 = -math.expm1(-H)
    return y / H * (H - I0) / I0


def integrate_extrapolated(field, R, T, s0, s1, steps, method, rate=None, record=None):
    """`integrate` for an exponential method on a field of the flow-matching form; `rate` None for the trained
    rotation clock 1 / (1 - s), a number for the annealed constant rate. These methods run forward, s0 < s1 < 1."""
    _check_steps(steps)
    if not s0 < s1 < 1:
        raise ValueError(f"the exponential methods need s0 < s1 < 1, got s0 = {s0} and s1 = {s1}")
    call = _in(field, R.dtype)
    R, T = R.double(), T.double()
    h, n_calls = (s1 - s0) / steps, steps
    clock_T = lambda s: -math.log1p(-s)
    clock_R = clock_T if rate is None else (lambda s: rate * s)

    def offsets(zeta, tau, s):
        _note_angle(field, torch.linalg.norm(zeta, dim=-1).max())
        omega, v = call(R @ so3_exp(zeta), T + tau, s)
        return zeta + _dexpinv_full(zeta, omega * (1 - s if rate is None else 1 / rate)), tau + (1 - s) * v
    for i in range(steps):
        s = s0 + i * h
        if method == "etdrk4":
            R, T = _etdrk4(R, T, s, h, offsets, (clock_R, clock_T))
            n_calls += 3
            if record is not None:
                record(R, T, s + h)
            continue
        if method != "expheun":
            raise KeyError(method)
        omega, v = call(R, T, s)
        R_hat = R @ so3_exp(omega * (1 - s if rate is None else 1 / rate))
        T_hat = T + (1 - s) * v
        H_R, H_T = clock_R(s + h) - clock_R(s), clock_T(s + h) - clock_T(s)
        # the prediction at the end of the frozen step, then a step toward the prediction linear in the clock
        R1 = R @ so3_exp(-math.expm1(-H_R) * so3_log(R.transpose(-1, -2) @ R_hat))
        T1 = T - math.expm1(-H_T) * (T_hat - T)
        o1, v1 = call(R1, T1, s + h)
        n_calls += 1
        R_hat1 = R1 @ so3_exp(o1 * (1 - s - h if rate is None else 1 / rate))
        R_d = R_hat @ so3_exp(_extrapolated_offset(so3_log(R_hat.transpose(-1, -2) @ R_hat1), H_R))
        T_d = T_hat + _extrapolated_offset(T1 + (1 - s - h) * v1 - T_hat, H_T)
        R = R @ so3_exp(-math.expm1(-H_R) * so3_log(R.transpose(-1, -2) @ R_d))
        T = T - math.expm1(-H_T) * (T_d - T)
        if record is not None:
            record(R, T, s + h)
    return R, T, n_calls


def moving_target(R_a, w_a, T_a, v_a, rate=None):
    """Test field of the flow-matching form toward R^(s) = R_a exp(hat(s w_a + s^2 w_a x e_z)), T^(s) = T_a +
    sin(3 s) v_a; `rate` None for the trained clock 1 / (1 - s), a number for an annealed constant."""
    ez = torch.tensor([0.0, 0.0, 1.0], dtype=w_a.dtype, device=w_a.device)

    def f(R, T, s):
        R_hat = R_a @ so3_exp(s * w_a + s ** 2 * torch.cross(w_a, ez.expand_as(w_a), dim=-1))
        k = 1 / (1 - s) if rate is None else rate
        return k * so3_log(R.transpose(-1, -2) @ R_hat), (T_a + math.sin(3 * s) * v_a - T) / (1 - s)
    return f


COUPLING = 0.3  # strength of the state dependence of `coupled_target`


def coupled_target(R_a, w_a, T_a, v_a, rate=None):
    """`moving_target` with a prediction that also depends on the state (residue i + 1 taken cyclically):
    R^_i = R_a,i exp(hat(s w_i + s^2 w_i x e_z + c tanh(T_i) + c vee(R_{i+1} - R_{i+1}^T) / 2)) and
    T^_i = T_a,i + sin(3 s) v_i + c tanh(T_{i+1}) + c R_i e_z, with c = COUPLING."""
    ez = torch.tensor([0.0, 0.0, 1.0], dtype=w_a.dtype, device=w_a.device)

    def f(R, T, s):
        R_next = torch.roll(R, -1, dims=-3)
        skew = vee(R_next - R_next.transpose(-1, -2)) / 2
        R_hat = R_a @ so3_exp(s * w_a + s ** 2 * torch.cross(w_a, ez.expand_as(w_a), dim=-1)
                              + COUPLING * torch.tanh(T) + COUPLING * skew)
        T_hat = T_a + math.sin(3 * s) * v_a + COUPLING * torch.tanh(torch.roll(T, -1, dims=-2)) + COUPLING * R[..., :, 2]
        k = 1 / (1 - s) if rate is None else rate
        return k * so3_log(R.transpose(-1, -2) @ R_hat), (T_hat - T) / (1 - s)
    return f
