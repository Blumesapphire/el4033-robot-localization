"""Shared predict/update loop for the EKF and UKF. Owner: B.

Repository conventions (common/models.py, common/interfaces.py):
    x[k] = f(x[k-1], u[k]) for k >= 1, u[0] = 0, z[k] = h(x[k]).
    Step k = 0: the prior (x0_guess, P0) is corrected with z[0].
    Step k >= 1: predict with u[k], then correct with z[k].

Noise: the nominal values come from obs.meta (sigma_v, sigma_w, sigma_r, sigma_b).
In S1 the simulator already writes the WRONG values there. noise_override replaces
any of them (used by EKFTuned).

    P- = F P F^T + G Qu G^T + eps*I,   Qu = diag(sigma_v^2, sigma_w^2)
eps*I keeps Q positive definite (G has rank 2), as the stability result of
Reif et al. (1999) requires; eps = 1e-8 is below 0.1% of the smallest entry of G Qu G^T.

EstimatorOutput.info holds per-step diagnostics:
    nis (T,)        NIS of the accepted measurements, nan if no update
    nis_dof (T,)    its degrees of freedom, 2 * accepted landmarks
    n_visible (T,)  landmarks in visible_mask
    n_rejected (T,) landmarks rejected by the chi-square gate (0 without gating)
"""
from __future__ import annotations

import numpy as np

from common.interfaces import Estimator, EstimatorOutput, Observation
from common.models import motion_jacobian_u, wrap_angle

NOISE_KEYS = ("sigma_v", "sigma_w", "sigma_r", "sigma_b")


def chi2_ppf_2dof(p: float) -> float:
    """Quantile of chi-square with 2 dof (exponential with mean 2)."""
    return float(-2.0 * np.log1p(-p))


class KalmanBase(Estimator):
    """Loop, noise set-up and gating shared by EKF and UKF.
    Subclasses implement _predict(x, P, u) and _update(x, P, z_vis, L_vis, k)."""

    name = "kalman_base"

    def __init__(self, noise_override: dict | None = None, gate_prob: float | None = None,
                 q_eps: float = 1e-8):
        self.noise_override = dict(noise_override or {})
        self.gate_prob = gate_prob
        self.gate = None if gate_prob is None else chi2_ppf_2dof(gate_prob)
        self.q_eps = q_eps

    # ------------------------------------------------------------------ setup
    def noise(self, obs: Observation) -> dict:
        """Noise standard deviations the filter assumes for this trajectory."""
        nz = {k: float(obs.meta[k]) for k in NOISE_KEYS if k in obs.meta}
        nz.update({k: float(v) for k, v in self.noise_override.items() if k in NOISE_KEYS})
        missing = [k for k in NOISE_KEYS if k not in nz]
        if missing:
            raise KeyError(f"noise values missing from obs.meta and noise_override: {missing}")
        return nz

    def _setup(self, obs: Observation):
        nz = self.noise(obs)
        self.dt = float(obs.dt)
        self.Qu = np.diag([nz["sigma_v"] ** 2, nz["sigma_w"] ** 2])
        self.R1 = np.diag([nz["sigma_r"] ** 2, nz["sigma_b"] ** 2])
        self.landmarks = np.asarray(obs.landmarks, dtype=float)

    def _process_cov(self, x, u):
        G = motion_jacobian_u(x, u, self.dt)
        return G @ self.Qu @ G.T + self.q_eps * np.eye(3)

    def _gate_mask(self, nu, S):
        """Per-landmark chi-square test on the 2x2 diagonal blocks of S."""
        v = nu.size // 2
        keep = np.ones(v, dtype=bool)
        for j in range(v):
            s = S[2 * j:2 * j + 2, 2 * j:2 * j + 2]
            n = nu[2 * j:2 * j + 2]
            keep[j] = float(n @ np.linalg.solve(s, n)) <= self.gate
        return keep

    @staticmethod
    def _sym(P):
        return 0.5 * (P + P.T)

    # ------------------------------------------------------------------- main
    def run(self, obs: Observation) -> EstimatorOutput:
        self._setup(obs)
        u = np.asarray(obs.u, dtype=float)
        z = np.asarray(obs.z, dtype=float)
        mask = np.asarray(obs.visible_mask, dtype=bool)
        T = obs.T

        x = np.asarray(obs.x0_guess, dtype=float).copy()
        x[2] = wrap_angle(x[2])
        P = np.asarray(obs.P0, dtype=float).copy()

        x_hat = np.zeros((T, 3))
        P_hist = np.zeros((T, 3, 3))
        nis = np.full(T, np.nan)
        nis_dof = np.zeros(T, dtype=int)
        n_rej = np.zeros(T, dtype=int)

        for k in range(T):
            if k > 0:
                x, P = self._predict(x, P, u[k])          # u[k] drives k-1 -> k
            idx = np.flatnonzero(mask[k])
            if idx.size:
                out = self._update(x, P, z[k, idx].reshape(-1), self.landmarks[idx], k)
                x, P, nu, S, rejected = out
                n_rej[k] = rejected
                if nu is not None:
                    nis[k] = float(nu @ np.linalg.solve(S, nu))
                    nis_dof[k] = nu.size
            x_hat[k] = x
            P_hist[k] = P

        info = {"nis": nis, "nis_dof": nis_dof, "n_visible": mask.sum(axis=1),
                "n_rejected": n_rej, "noise": self.noise(obs)}
        return EstimatorOutput(x_hat=x_hat, P=P_hist, info=info)

    def _predict(self, x, P, u):
        raise NotImplementedError

    def _update(self, x, P, z_vis, L_vis, k):
        """Return (x, P, nu, S, n_rejected); nu and S are None if every landmark was rejected."""
        raise NotImplementedError
