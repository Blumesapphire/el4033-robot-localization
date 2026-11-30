"""Unscented Kalman Filter. Owner: B.

Sigma points (alpha, beta, kappa) instead of Jacobians. Careful with angles:
the mean of sigma points for theta and for bearings must be computed as a circular
mean (atan2 of mean sin/cos), and residuals must be wrapped.
"""
from __future__ import annotations

from common.interfaces import Estimator, EstimatorOutput, Observation


class UKF(Estimator):
    name = "ukf"

    def __init__(self, alpha=1e-3, beta=2.0, kappa=0.0):
        self.alpha, self.beta, self.kappa = alpha, beta, kappa

    def run(self, obs: Observation) -> EstimatorOutput:
        raise NotImplementedError("TODO (B)")
