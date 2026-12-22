"""Posterior Cramer-Rao Lower Bound (PCRLB) for the position. Owner: D.

Reference: Tichavsky, Muravchik, Nehorai, "Posterior Cramer-Rao bounds for discrete-time
nonlinear filtering", IEEE Trans. Signal Processing 46(5), 1998.

    bound = pcrlb(trajectories, scenario="S0_nominal")      # (T,) metres
    bound[k] = sqrt( mean_n [ J_k^(n) ]^-1[0,0] + [ J_k^(n) ]^-1[1,1] )

Every estimator that uses z[0..k] and u[1..k] has E||p_hat_k - p_k||^2 >= bound[k]^2, so
sqrt(mean_k bound[k]^2) is the floor for the pooled position RMSE of Table III.

Model of the TRUE system (what the bound is about)
--------------------------------------------------
Given the measured control u_k (known input), the simulator moves the robot with
    x_k = f(x_{k-1}, D (u_k - n_k)),   n_k ~ N(0, diag(sigma_v^2, sigma_w^2))
D = I except in S3, where D = diag(r_true/r_nom, r_true b_nom / (r_nom b_true)) converts the
nominal encoder reading to the true body motion. f is linear in the control, so this is
exactly additive Gaussian noise
    x_k = f(x_{k-1}, D u_k) + w_k,   w_k ~ N(0, Q_k),   Q_k = G_k D Qu D G_k^T,
with G_k = df/du at theta_{k-1}. Q_k has rank 2 (the position noise is always along the
heading), so Q_k^-1 does not exist.
Measurements z_k,i = h_i(x_k) + e_k,i for the landmarks in visible_mask[k] only (occlusion,
range limit and dropout remove information). For additive noise with density p_e the
measurement information is H_i^T I_e H_i, with I_e the Fisher information of p_e:
    gaussian   I_e = diag(1/sigma_r^2, 1/sigma_b^2)
    mixture    (S2) exact Fisher information of the Gaussian mixture used by the simulator
               (outlier flag shared by range and bearing): I_e = c * diag(1/sr^2, 1/sb^2),
               c computed by numerical integration (c = 0.877 for p = 0.1, scale = 10; the
               "equivalent covariance" approach would give 1/10.9 = 0.09, a much looser bound).
    student_t  I_e = (nu+1)/(nu+3) / scale^2 per component (not used by any config).
    NLOS       (S7) a reflected landmark has range error  b + sigma_r n,  b ~ U(bias_range):
               its range information is the Fisher information of that density (15 1/m^2,
               vs 100 1/m^2 for a LOS range); bearing is unaffected. Which measurements are NLOS is
               taken from nlos_mask (a function of the true pose and the map); see below.
The noise is read from configs/<scenario>.yaml, i.e. the TRUE noise. obs.meta is not used
for the noise (it is wrong on purpose in S1).

Recursion (method="trajectory", default)
----------------------------------------
Tichavsky's recursion for additive Gaussian process noise is
    J_k = D22 - D21 (J_{k-1} + D11)^-1 D12,
    D11 = E[F^T Q^-1 F], D12 = D21^T = -E[F^T] Q^-1, D22 = Q^-1 + E[H^T I_e H],
with the expectations over the true states. We evaluate the expectations along each test
trajectory separately (Jacobians at the TRUE states) and average at the very end. For one
trajectory the matrix inversion lemma turns the recursion into the information form of the
Kalman Riccati equation, which needs no Q^-1 and so handles the rank-2 Q exactly:
    J_0 = P0^-1 + sum_i H_i(x_0)^T I_e H_i(x_0)
    J_k = (Q_k + F_k J_{k-1}^-1 F_k^T)^-1 + sum_{i visible} H_i(x_k)^T I_e H_i(x_k)
F_k = df/dx at (x_{k-1}, true control); its only non-trivial entries are -dy and +dx of the
true displacement, so they are read directly from x_true. The bound for step k is then the
average of the per-trajectory MSE bounds J_k^-1 over the N test trajectories, because the
pooled RMSE averages squared errors over the same trajectories.

method="expected" is the literal Monte Carlo version: D11, D12, D22 are averaged over the N
trajectories first and the recursion is run once. It needs Q^-1, so Q is regularised as
Q + q_eps I. With a singular, heading-dependent Q this version depends strongly on q_eps
(the averaged D11 ~ 1/q_eps does not cancel against D12), which is why it is not the default.
It is kept for the report's comparison only.

Approximations (state them in the report)
-----------------------------------------
- Bearing wrap-around and the information carried by WHETHER a landmark is visible are ignored
  (standard).
- The control is treated as a known input. In the simulator it comes from a controller that
  sees the true pose; that feedback is ignored, as in every filter of this project.
- S7: the bound knows which measurements are reflections. Given the true pose and the map that
  is a fact, not extra information, but our estimators do not know the map, so for them the
  bound is optimistic (lower). It does NOT assume the nominal R for reflected ranges.
- S3: the bound is for the true system (true wheel radius and wheelbase). The mismatch is an
  error of the estimator's model, not a loss of information; the only change in the bound is
  that the encoder noise is scaled by D.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from common.interfaces import Trajectory
from common.models import measurement_jacobian

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


# ------------------------------------------------------------------ config
def scenario_config(scenario: str) -> dict:
    """base.yaml + configs/<scenario>.yaml. Accepts 'S0_nominal' or just 'S0'."""
    from sim.generate import load_config  # needs pyyaml; imported here so the rest stays light

    sid = str(scenario).split("_")[0]
    exact = CONFIG_DIR / f"{scenario}.yaml"
    matches = [exact] if exact.exists() else sorted(CONFIG_DIR.glob(f"{sid}_*.yaml"))
    if not matches:
        raise FileNotFoundError(f"no config for scenario {scenario!r} in {CONFIG_DIR}")
    return load_config(matches[0])


def noise_model_from_config(cfg: dict) -> dict:
    """True noise of the scenario in the form used below."""
    n, rob = cfg["noise"], cfg["robot"]
    r_t, b_t = rob["wheel_radius"], rob["wheelbase"]
    r_n, b_n = rob["nominal_wheel_radius"], rob["nominal_wheelbase"]
    d = np.array([r_t / r_n, r_t * b_n / (r_n * b_t)])
    return {
        "sigma_v": float(n["sigma_v"]), "sigma_w": float(n["sigma_w"]),
        "sigma_r": float(n["sigma_r"]), "sigma_b": float(n["sigma_b"]),
        "distribution": n.get("distribution", "gaussian"),
        "outlier_prob": float(n.get("outlier_prob", 0.0)),
        "outlier_scale": float(n.get("outlier_scale", 10.0)),
        "student_dof": float(n.get("student_dof", 3.0)),
        "control_scale": d,
        "nlos_bias_range": tuple(cfg["nlos"]["bias_range"]) if cfg["nlos"].get("enabled") else None,
    }


# ------------------------------------------------- Fisher information of the noise
@lru_cache(maxsize=None)
def mixture_fisher_factor(p: float, s: float) -> float:
    """c in I_e = c * diag(1/sr^2, 1/sb^2) for the 2-D mixture (1-p) N(0, S) + p N(0, s^2 S),
    S = diag(sr^2, sb^2), one outlier flag for both components (as in sim/generate.py).

    In normalised units g(n) = (1-p) phi2(n) + p phi2(n/s)/s^2. By symmetry I is diagonal and
    c = E[(d log g / d n1)^2] = int_0^inf pi r^3 N(r)^2 / g(r) dr,
    N(r) = (1-p) phi2(r) + p phi2(r/s)/s^4. c = 1 for p = 0.
    """
    if p <= 0.0:
        return 1.0
    r = np.linspace(0.0, 12.0 * max(s, 1.0), 400_001)
    phi = lambda q: np.exp(-0.5 * q ** 2) / (2.0 * np.pi)  # noqa: E731
    g = (1 - p) * phi(r) + p * phi(r / s) / s ** 2
    num = (1 - p) * phi(r) + p * phi(r / s) / s ** 4
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(g > 0, np.pi * r ** 3 * num ** 2 / g, 0.0)
    return float(np.trapezoid(f, r) if hasattr(np, "trapezoid") else np.trapz(f, r))


@lru_cache(maxsize=None)
def nlos_range_fisher(sigma: float, a: float, b: float) -> float:
    """Fisher information (1/m^2) of the range error  U(a, b) + N(0, sigma^2)  (S7 reflection)."""
    w = b - a
    e = np.linspace(a - 10 * sigma, b + 10 * sigma, 400_001)
    erf = np.frompyfunc(math.erf, 1, 1)
    cdf = lambda q: 0.5 * (1.0 + erf(q / math.sqrt(2.0)).astype(float))  # noqa: E731
    pdf = lambda q: np.exp(-0.5 * q ** 2) / math.sqrt(2 * math.pi)  # noqa: E731
    p = (cdf((e - a) / sigma) - cdf((e - b) / sigma)) / w
    dp = (pdf((e - a) / sigma) - pdf((e - b) / sigma)) / (sigma * w)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(p > 1e-300, dp ** 2 / p, 0.0)
    return float(np.trapezoid(f, e) if hasattr(np, "trapezoid") else np.trapz(f, e))


def measurement_fisher(noise: dict) -> tuple[np.ndarray, np.ndarray | None]:
    """(I_los (2, 2), I_nlos (2, 2) or None) Fisher information of one range-bearing measurement."""
    sr, sb = noise["sigma_r"], noise["sigma_b"]
    dist = noise["distribution"]
    if dist == "gaussian":
        c_r = c_b = 1.0
    elif dist == "mixture":
        c_r = c_b = mixture_fisher_factor(noise["outlier_prob"], noise["outlier_scale"])
    elif dist == "student_t":
        nu = noise["student_dof"]
        if nu <= 2:
            raise ValueError("student_t with dof <= 2 has no unit-variance scaling in sim/generate.py")
        c_r = c_b = (nu + 1) / (nu + 3) * nu / (nu - 2)
    else:
        raise ValueError(f"unknown noise distribution: {dist}")
    I_los = np.diag([c_r / sr ** 2, c_b / sb ** 2])
    I_nlos = None
    if noise.get("nlos_bias_range") is not None:
        if dist != "gaussian":
            raise NotImplementedError("NLOS with non-Gaussian base noise")
        a, b = noise["nlos_bias_range"]
        I_nlos = np.diag([nlos_range_fisher(sr, a, b), c_b / sb ** 2])
    return I_los, I_nlos


# ------------------------------------------------------------- the bound
def _stack(trajectories: list[Trajectory]):
    x = np.stack([t.x_true for t in trajectories]).astype(float)           # (N, T, 3)
    vis = np.stack([t.obs.visible_mask for t in trajectories]).astype(bool)  # (N, T, m)
    nlos = np.stack([t.nlos_mask for t in trajectories]).astype(bool)        # (N, T, m)
    o = trajectories[0].obs
    return x, vis, nlos & vis, np.asarray(o.landmarks, float), np.asarray(o.P0, float), float(o.dt)


def _meas_info(x, vis, nlos, L, I_los, I_nlos):
    """sum over measured landmarks of H_i^T I_e H_i at the true states.  x (N, 3) -> (N, 3, 3)."""
    out = np.zeros((x.shape[0], 3, 3))
    for n in range(x.shape[0]):
        if not vis[n].any():
            continue
        H = measurement_jacobian(x[n], L)                         # (m, 2, 3)
        I = np.where(nlos[n][:, None, None], I_nlos if I_nlos is not None else I_los, I_los)
        I = np.where(vis[n][:, None, None], I, 0.0)               # (m, 2, 2)
        out[n] = np.einsum("mai,mab,mbj->ij", H, I, H)
    return out


def _process(x_prev, x_now, dt, noise):
    """F_k (N, 3, 3) and Q_k (N, 3, 3) at the true states, step k-1 -> k."""
    N = x_prev.shape[0]
    th = x_prev[:, 2]
    dpos = x_now[:, :2] - x_prev[:, :2]
    F = np.tile(np.eye(3), (N, 1, 1))
    F[:, 0, 2] = -dpos[:, 1]                                   # -dt v sin(theta)
    F[:, 1, 2] = dpos[:, 0]                                    # +dt v cos(theta)
    G = np.zeros((N, 3, 2))
    G[:, 0, 0] = dt * np.cos(th)
    G[:, 1, 0] = dt * np.sin(th)
    G[:, 2, 1] = dt
    d = noise["control_scale"]
    Qu = np.diag((d * [noise["sigma_v"], noise["sigma_w"]]) ** 2)
    Q = G @ Qu @ np.swapaxes(G, 1, 2)
    return F, Q


def pcrlb_matrices(trajectories: list[Trajectory], scenario: str | None = None, noise: dict | None = None,
                   method: str = "trajectory", q_eps: float = 1e-6) -> np.ndarray:
    """Bound on the MSE matrix. method="trajectory": (N, T, 3, 3) per-trajectory J_k^-1;
    method="expected": (T, 3, 3) from the literal Monte Carlo recursion (see module docstring).

    noise: dict as returned by noise_model_from_config; by default read from configs/<scenario>.yaml
    (scenario defaults to trajectories[0].obs.meta['scenario']).
    """
    if noise is None:
        scenario = scenario or trajectories[0].obs.meta.get("scenario")
        noise = noise_model_from_config(scenario_config(scenario))
    x, vis, nlos, L, P0, dt = _stack(trajectories)
    N, T, _ = x.shape
    I_los, I_nlos = measurement_fisher(noise)
    inv = np.linalg.inv
    sym = lambda A: 0.5 * (A + np.swapaxes(A, -1, -2))  # noqa: E731

    if method == "trajectory":
        out = np.zeros((N, T, 3, 3))
        J = inv(P0)[None] + _meas_info(x[:, 0], vis[:, 0], nlos[:, 0], L, I_los, I_nlos)
        out[:, 0] = sym(inv(J))
        for k in range(1, T):
            F, Q = _process(x[:, k - 1], x[:, k], dt, noise)
            P_pred = F @ out[:, k - 1] @ np.swapaxes(F, 1, 2) + Q
            J = inv(sym(P_pred)) + _meas_info(x[:, k], vis[:, k], nlos[:, k], L, I_los, I_nlos)
            out[:, k] = sym(inv(sym(J)))
        return out

    if method == "expected":
        out = np.zeros((T, 3, 3))
        Hm = _meas_info(x[:, 0], vis[:, 0], nlos[:, 0], L, I_los, I_nlos).mean(axis=0)
        J = inv(P0) + Hm
        out[0] = sym(inv(J))
        for k in range(1, T):
            F, Q = _process(x[:, k - 1], x[:, k], dt, noise)
            Qi = inv(Q + q_eps * np.eye(3))
            Ft = np.swapaxes(F, 1, 2)
            D11 = (Ft @ Qi @ F).mean(axis=0)
            D12 = -(Ft @ Qi).mean(axis=0)
            D22 = Qi.mean(axis=0) + _meas_info(x[:, k], vis[:, k], nlos[:, k], L, I_los, I_nlos).mean(axis=0)
            J = sym(D22 - D12.T @ np.linalg.solve(J + D11, D12))
            out[k] = sym(inv(J))
        return out

    raise ValueError(f"unknown method {method!r} (use 'trajectory' or 'expected')")


def pcrlb(trajectories: list[Trajectory], scenario: str | None = None, *, noise: dict | None = None,
          method: str = "trajectory", q_eps: float = 1e-6) -> np.ndarray:
    """Position PCRLB per step, (T,) in metres: sqrt(J^-1[0,0] + J^-1[1,1]) averaged as MSE
    over the trajectories. This is the contract used by eval/run_experiment.py and eval/plots.py."""
    if not trajectories:
        raise ValueError("pcrlb needs at least one trajectory")
    P = pcrlb_matrices(trajectories, scenario, noise=noise, method=method, q_eps=q_eps)
    pos = P[..., 0, 0] + P[..., 1, 1]
    if method == "trajectory":
        pos = pos.mean(axis=0)
    return np.sqrt(pos)


def pcrlb_heading(trajectories: list[Trajectory], scenario: str | None = None, **kw) -> np.ndarray:
    """Heading PCRLB per step, (T,) in radians (same averaging as pcrlb)."""
    P = pcrlb_matrices(trajectories, scenario, **kw)
    h = P[..., 2, 2]
    return np.sqrt(h.mean(axis=0) if h.ndim == 2 else h)
