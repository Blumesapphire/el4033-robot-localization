"""KalmanNet. Owner: C.

Reference: Revach et al., "KalmanNet: Neural Network Aided Kalman Filtering for
Partially Known Dynamics", IEEE Trans. Signal Processing, 2022.

Structure (same predict/update as the EKF, but the gain comes from a GRU):
    x- = f(x_{k-1}, u_k)                      (common.models.motion_model)
    z- = h(x-)                                (common.models.measurement_model)
    nu = innovation(z_k, z-)                  (common.models.innovation), shape (m, 2)
    nu[~visible] = 0                          <-- MASKING for occluded landmarks
    K_k = GRU(features)                       shape (3, 2m)
    x_k = x- + K_k @ nu.flatten()

Input features (normalise them!): innovation, observation difference z_k - z_{k-1},
state-evolution difference x_{k-1} - x_{k-2}, update difference x_{k-1} - x-_{k-1}.
Also feed visible_mask so the network knows which landmarks are missing.

Training (kalmannet/train.py): loss = MSE of common.models.state_error (heading wrapped),
BPTT over the trajectory, gradient clipping, several seeds.
Start on data/mock before the real simulator is ready.
"""
from __future__ import annotations

from common.interfaces import Estimator, EstimatorOutput, Observation


class KalmanNetEstimator(Estimator):
    """Wraps a trained KalmanNet so eval/ can call .run(obs) like any other estimator."""
    name = "kalmannet"

    def __init__(self, checkpoint: str | None = None):
        self.checkpoint = checkpoint  # TODO (C): load torch model lazily here

    def run(self, obs: Observation) -> EstimatorOutput:
        raise NotImplementedError("TODO (C)")
