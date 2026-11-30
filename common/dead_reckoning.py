"""Odometry-only estimator (integrates u, ignores z).

Two uses:
  1. Placeholder for eval/ while EKF/UKF/KalmanNet are not ready.
  2. A real lower-bound baseline in the report ("what if we ignore the landmarks?").
"""
from __future__ import annotations

import numpy as np

from .interfaces import Estimator, EstimatorOutput, Observation
from .models import motion_model


class DeadReckoning(Estimator):
    name = "dead_reckoning"

    def run(self, obs: Observation) -> EstimatorOutput:
        x_hat = np.zeros((obs.T, 3))
        x_hat[0] = obs.x0_guess
        for k in range(1, obs.T):
            x_hat[k] = motion_model(x_hat[k - 1], obs.u[k], obs.dt)
        return EstimatorOutput(x_hat=x_hat)
