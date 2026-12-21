"""Consistency tests (NEES / NIS) with chi-square bounds. Owner: B.

NEES_k = e_k^T P_k^-1 e_k  ~ chi2(3) for a consistent filter (eval/metrics.nees gives it per step).
Over N Monte Carlo runs, N * ANEES_k ~ chi2(3N), so the two-sided 95% region of the
average NEES is [chi2_0.025(3N)/N, chi2_0.975(3N)/N]  (N = 100: [2.54, 3.50]).
Above the region: over-confident (P too small). Below: too conservative.
NIS_k = nu_k^T S_k^-1 nu_k ~ chi2(2 v_k); its dimension changes with the visible set,
so the pooled sum is tested against chi2(sum of dofs).
Reference: Bar-Shalom, Li, Kirubarajan (2001), Sec. 5.4.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2


def anees_bounds(n_runs: int, dof: int = 3, conf: float = 0.95) -> tuple[float, float]:
    a = 1.0 - conf
    return (float(chi2.ppf(a / 2, dof * n_runs) / n_runs),
            float(chi2.ppf(1 - a / 2, dof * n_runs) / n_runs))


def nees_summary(nees_runs, dof: int = 3, conf: float = 0.95) -> dict:
    """nees_runs: (N, T) NEES of N runs. ANEES curve, its bounds, share of steps inside."""
    nees_runs = np.asarray(nees_runs, dtype=float)
    an = nees_runs.mean(axis=0)
    lo, hi = anees_bounds(nees_runs.shape[0], dof, conf)
    return {"anees_t": an, "bounds": (lo, hi),
            "frac_inside": float(np.mean((an >= lo) & (an <= hi))),
            "anees_mean": float(an.mean())}


def nis_summary(nis, nis_dof, conf: float = 0.95) -> dict:
    """Pooled NIS test over every step that had an update (pass info['nis'], info['nis_dof'],
    one run or several runs stacked)."""
    nis = np.asarray(nis, dtype=float).ravel()
    dof = np.asarray(nis_dof, dtype=int).ravel()
    ok = np.isfinite(nis) & (dof > 0)
    if not ok.any():
        return {"nis_norm_mean": float("nan"), "inside": False}
    total, total_dof = float(nis[ok].sum()), int(dof[ok].sum())
    a = 1.0 - conf
    lo, hi = float(chi2.ppf(a / 2, total_dof)), float(chi2.ppf(1 - a / 2, total_dof))
    return {"nis_norm_mean": float(np.mean(nis[ok] / dof[ok])), "total": total,
            "total_dof": total_dof, "bounds": (lo, hi), "inside": bool(lo <= total <= hi)}
