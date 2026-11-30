"""Extended Kalman Filter. Owner: B.

Use from common.models: motion_model, motion_jacobian_x, motion_jacobian_u,
measurement_model, measurement_jacobian, innovation, wrap_angle.

Per step k >= 1:
    predict:  x- = f(x, u[k]);  P- = F P F^T + G Qu G^T,  Qu = diag(sv^2, sw^2)
    update:   only landmarks with visible_mask[k] == True
              stack H_i and innovations, R = blockdiag(diag(sr^2, sb^2))
              S = H P- H^T + R;  K = P- H^T S^-1;  x = x- + K nu;  P = (I - K H) P-
              (Joseph form recommended for numerical stability)
Step k = 0: update the prior (x0_guess, P0) with z[0].

Nominal noise values: obs.meta["sigma_v"], ["sigma_w"], ["sigma_r"], ["sigma_b"].
Return P so eval/ can compute NEES.
"""
from __future__ import annotations

from common.interfaces import Estimator, EstimatorOutput, Observation


class EKF(Estimator):
    name = "ekf"

    def __init__(self, noise_override: dict | None = None):
        self.noise_override = noise_override or {}

    def run(self, obs: Observation) -> EstimatorOutput:
        raise NotImplementedError("TODO (B)")
