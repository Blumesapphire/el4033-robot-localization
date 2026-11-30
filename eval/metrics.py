"""Metrics. Owner: D. Minimal working version; extend (runtime per step, NIS, ...)."""
from __future__ import annotations

import numpy as np

from common.models import state_error


def position_rmse(x_hat, x_true) -> float:
    e = state_error(x_hat, x_true)
    return float(np.sqrt(np.mean(np.sum(e[..., :2] ** 2, axis=-1))))


def heading_rmse(x_hat, x_true) -> float:
    e = state_error(x_hat, x_true)
    return float(np.sqrt(np.mean(e[..., 2] ** 2)))


def nees(x_hat, P, x_true) -> np.ndarray:
    """Normalised estimation error squared per step, (T,). Consistent filter: mean ~ 3 (chi-square, 3 dof)."""
    e = state_error(x_hat, x_true)
    return np.einsum("ti,tij,tj->t", e, np.linalg.inv(P), e)
