"""Metrics for the Monte Carlo evaluation. Owner: D.

All errors use common.models.state_error, so the heading error is wrapped to [-pi, pi).

Per-step quantities (arrays over time, used for plots):
    position_error(x_hat, x_true)   ||p_hat - p_true||          (T,)  m
    heading_error(x_hat, x_true)    wrapped theta_hat - theta    (T,)  rad
    nees(x_hat, P, x_true)          e^T P^-1 e                   (T,)  dimensionless

Per-trajectory scalars (one number per test trajectory):
    position_rmse, heading_rmse     RMSE over the T steps of one trajectory

Over all N test trajectories (Table III, report eq. in Sec. II-E):
    pooled_rmse(errors)             sqrt of the mean squared error over all N trajectories
                                    and all T steps. This is the quantity the PCRLB bounds:
                                    E||e_k||^2 >= tr J_k^-1, so pooled RMSE >= sqrt(mean_k bound_k^2).
                                    The average of per-trajectory RMSEs is always <= the pooled
                                    RMSE (Jensen) and can fall below the bound without any bug.
    sample_std(values)              standard deviation with ddof = 1 (NaN for fewer than 2 values)

Consistency over N Monte Carlo runs (Bar-Shalom et al., 2001, Sec. 5.4):
    anees(nees_runs)                average NEES over the N runs at every step   (T,)
    anees_bounds(N)                 95% interval for that average if the filter is consistent:
                                    N * ANEES_k ~ chi2(3N)  ->  [chi2(0.025, 3N), chi2(0.975, 3N)] / N
"""
from __future__ import annotations

import numpy as np

from common.models import STATE_DIM, state_error

try:  # scipy is in requirements.txt; the fallback only keeps this file importable without it
    from scipy.stats import chi2 as _chi2
except ImportError:  # pragma: no cover
    _chi2 = None


# ------------------------------------------------------------ per step
def position_error(x_hat, x_true) -> np.ndarray:
    """Euclidean position error at every step, shape (..., T)."""
    e = state_error(x_hat, x_true)
    return np.linalg.norm(e[..., :2], axis=-1)


def heading_error(x_hat, x_true) -> np.ndarray:
    """Wrapped heading error at every step (rad), shape (..., T)."""
    return state_error(x_hat, x_true)[..., 2]


def nees(x_hat, P, x_true) -> np.ndarray:
    """Normalised estimation error squared per step, (T,). Consistent filter: mean ~ 3."""
    e = state_error(x_hat, x_true)
    return np.einsum("ti,tij,tj->t", e, np.linalg.inv(P), e)


# ------------------------------------------------------ per trajectory
def position_rmse(x_hat, x_true) -> float:
    return float(np.sqrt(np.mean(position_error(x_hat, x_true) ** 2)))


def heading_rmse(x_hat, x_true) -> float:
    return float(np.sqrt(np.mean(heading_error(x_hat, x_true) ** 2)))


# ------------------------------------------------ over N trajectories
def pooled_rmse(errors) -> float:
    """sqrt(mean(e^2)) over every trajectory and step. errors: (N, T) array of e_pos or e_theta."""
    return float(np.sqrt(np.mean(np.square(errors))))


def sample_std(values) -> float:
    """Sample standard deviation (ddof = 1); NaN when there are fewer than 2 values."""
    v = np.asarray(values, dtype=float).ravel()
    return float(np.std(v, ddof=1)) if v.size > 1 else float("nan")


def anees(nees_runs: np.ndarray) -> np.ndarray:
    """Average NEES over runs at every step. nees_runs: (N, T) -> (T,)."""
    return np.mean(nees_runs, axis=0)


def anees_bounds(n_runs: int, dim: int = STATE_DIM, prob: float = 0.95) -> tuple[float, float]:
    """Two-sided `prob` interval for the per-step ANEES of a consistent filter."""
    dof = dim * n_runs
    a = (1.0 - prob) / 2.0
    if _chi2 is not None:
        lo, hi = _chi2.ppf(a, dof), _chi2.ppf(1.0 - a, dof)
    else:  # Wilson-Hilferty approximation of the chi-square quantiles
        zq = 1.959963984540054 if np.isclose(prob, 0.95) else _normal_quantile(1.0 - a)
        c = 2.0 / (9.0 * dof)
        lo = dof * (1.0 - c - zq * np.sqrt(c)) ** 3
        hi = dof * (1.0 - c + zq * np.sqrt(c)) ** 3
    return float(lo / n_runs), float(hi / n_runs)


def _normal_quantile(p: float) -> float:
    from statistics import NormalDist
    return NormalDist().inv_cdf(p)
