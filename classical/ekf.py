"""Extended Kalman Filter. Owner: B.

Per step k >= 1 (u[k] drives k-1 -> k):
    predict:  x- = f(x, u[k]);  P- = F P F^T + G Qu G^T + eps*I
Every step, only landmarks with visible_mask[k] == True:
    nu = innovation(z_vis, h_vis(x-))            bearing wrapped
    S  = H P- H^T + R,  K = P- H^T S^-1          (S applied by a linear solve)
    x  = x- + K nu  (heading wrapped)
    P  = (I - K H) P- (I - K H)^T + K R K^T      Joseph form
Step k = 0: the prior (x0_guess, P0) is corrected with z[0].

Variants (registered in eval/registry.py):
    EKF       nominal noise from obs.meta (wrong in S1 by design)
    EKFGate   + chi-square gate: drop landmark i if nu_i^T S_ii^-1 nu_i > chi2_2(0.99) = 9.21
    EKFTuned  noise identified from the training split (classical/tuned/<scenario>.json,
              made by `python -m classical.tune`)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common.models import (innovation, measurement_jacobian, measurement_model,
                           motion_jacobian_x, motion_model, wrap_angle)

from .base import KalmanBase

TUNED_DIR = Path(__file__).resolve().parent / "tuned"
# Test-only scenarios use the noise tuned on the scenario their models were trained on.
TUNED_SOURCE = {"S5": "S0"}


class EKF(KalmanBase):
    name = "ekf"

    def _predict(self, x, P, u):
        F = motion_jacobian_x(x, u, self.dt)
        Q = self._process_cov(x, u)
        return motion_model(x, u, self.dt), self._sym(F @ P @ F.T + Q)

    def _update(self, x, P, z_vis, L, k):
        v = len(L)
        H = measurement_jacobian(x, L).reshape(2 * v, 3)
        nu = innovation(z_vis.reshape(v, 2), measurement_model(x, L)).reshape(-1)
        R = np.kron(np.eye(v), self.R1)
        S = H @ P @ H.T + R

        rejected = 0
        if self.gate is not None:
            keep = self._gate_mask(nu, S)
            rejected = int((~keep).sum())
            if not keep.any():
                return x, P, None, None, rejected
            rows = np.repeat(keep, 2)
            H, nu = H[rows], nu[rows]
            R, S = R[np.ix_(rows, rows)], S[np.ix_(rows, rows)]

        K = np.linalg.solve(S, H @ P).T            # = P H^T S^-1
        x = x + K @ nu
        x[2] = wrap_angle(x[2])
        IKH = np.eye(3) - K @ H
        P = IKH @ P @ IKH.T + K @ R @ K.T
        return x, self._sym(P), nu, S, rejected


class EKFGate(EKF):
    name = "ekf_gate"

    def __init__(self, noise_override: dict | None = None, gate_prob: float = 0.99, q_eps: float = 1e-8):
        super().__init__(noise_override=noise_override, gate_prob=gate_prob, q_eps=q_eps)


def load_tuned(scenario: str, tuned_dir: Path | str = TUNED_DIR) -> dict:
    """Tuned noise for a scenario name such as 'S1_wrong_cov' (or just 'S1')."""
    sid = scenario.split("_")[0]
    sid = TUNED_SOURCE.get(sid, sid)
    path = Path(tuned_dir) / f"{sid}.json"
    if not path.exists():
        raise NotImplementedError(
            f"no tuned noise for {sid}: run `python -m classical.tune --data data/{sid}` first")
    with open(path) as fh:
        return json.load(fh)


class EKFTuned(EKF):
    """EKF whose noise comes from the training split of the same scenario, i.e. the
    classical filter gets the same data as KalmanNet."""
    name = "ekf_tuned"

    def __init__(self, tuned_dir: Path | str = TUNED_DIR, q_eps: float = 1e-8):
        super().__init__(q_eps=q_eps)
        self.tuned_dir = tuned_dir

    def run(self, obs):
        self.noise_override = load_tuned(obs.meta.get("scenario", ""), self.tuned_dir)["noise_override"]
        return super().run(obs)
