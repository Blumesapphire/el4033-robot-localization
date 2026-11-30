"""End-to-end LSTM baseline (no physical model). Owner: E.

Purpose in the report: show what is lost when the model structure is thrown away
(compare with KalmanNet, which keeps f and h).

Input per step: u_k, z_k with NaN -> 0, visible_mask_k (and x0_guess as initial input).
Output: x_hat_k, represent heading as (cos, sin) and convert back with atan2.
Train with the same splits and the same loss as KalmanNet for a fair comparison.
"""
from __future__ import annotations

from common.interfaces import Estimator, EstimatorOutput, Observation


class LSTMEstimator(Estimator):
    name = "lstm"

    def __init__(self, checkpoint: str | None = None):
        self.checkpoint = checkpoint

    def run(self, obs: Observation) -> EstimatorOutput:
        raise NotImplementedError("TODO (E)")
