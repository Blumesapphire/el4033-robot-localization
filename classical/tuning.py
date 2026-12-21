"""Noise identification for EKF-tuned. Owner: B.

KalmanNet learns from the training split, so the classical filter may use the same data.
1. identify_noise(train): the odometry and measurement noise implied by the ground truth.
   Odometry: for k >= 1, r = x_true[k] - f(x_true[k-1], u[k]) ~ -G n with n = u_meas - u_true, so
       n_v = -(r_x cos(theta) + r_y sin(theta)) / dt,   n_w = -wrap(r_theta) / dt.
   Measurement: e = innovation(z, h(x_true)) for every visible landmark.
   Each sigma is the RMS of its residuals (the filter assumes zero-mean noise, so a bias,
   e.g. the wheel mismatch of S3, is folded into the variance); the means are reported
   separately because they reveal biases that no covariance can remove.
2. tune_scales(val): multiply the identified variances by a (odometry) and b (measurement).
   The gain depends mostly on the RATIO of the two, so RMSE fixes a/b but not the scale.
   Rule: keep every (a, b) within one paired standard error (or 2% RMSE) of the best,
   then pick the one whose average NEES is closest to 3.
"""
from __future__ import annotations

import itertools

import numpy as np

from common.models import innovation, state_error, wrap_angle

from .base import NOISE_KEYS


def _f_batch(X, U, dt):
    th = X[:, 2]
    return np.stack([X[:, 0] + dt * U[:, 0] * np.cos(th),
                     X[:, 1] + dt * U[:, 0] * np.sin(th),
                     wrap_angle(th + dt * U[:, 1])], axis=1)


def _h_batch(X, L):
    d = L[None, :, :] - X[:, None, :2]
    rng = np.hypot(d[..., 0], d[..., 1])
    brg = wrap_angle(np.arctan2(d[..., 1], d[..., 0]) - X[:, 2:3])
    return np.stack([rng, brg], axis=-1)


def odometry_residuals(trajs) -> np.ndarray:
    """Estimated odometry noise n = u_meas - u_true, (M, 2), from Trajectory objects."""
    out = []
    for tr in trajs:
        x, u, dt = tr.x_true, tr.obs.u, float(tr.obs.dt)
        r = x[1:] - _f_batch(x[:-1], u[1:], dt)
        r[:, 2] = wrap_angle(r[:, 2])
        th = x[:-1, 2]
        out.append(np.stack([-(r[:, 0] * np.cos(th) + r[:, 1] * np.sin(th)) / dt,
                             -r[:, 2] / dt], axis=1))
    return np.concatenate(out)


def measurement_residuals(trajs) -> np.ndarray:
    """z - h(x_true) for every visible measurement, (M, 2), bearing wrapped."""
    out = []
    for tr in trajs:
        vis = tr.obs.visible_mask
        zhat = _h_batch(tr.x_true, np.asarray(tr.obs.landmarks, dtype=float))
        out.append(innovation(tr.obs.z[vis], zhat[vis]))
    return np.concatenate(out)


def identify_noise(trajs) -> dict:
    n = odometry_residuals(trajs)
    e = measurement_residuals(trajs)
    rms = lambda a: float(np.sqrt(np.mean(a ** 2)))
    sig = {"sigma_v": rms(n[:, 0]), "sigma_w": rms(n[:, 1]),
           "sigma_r": rms(e[:, 0]), "sigma_b": rms(e[:, 1])}
    mean = {"v": float(n[:, 0].mean()), "w": float(n[:, 1].mean()),
            "r": float(e[:, 0].mean()), "b": float(e[:, 1].mean())}
    return {"noise_override": sig, "residual_mean": mean,
            "n_odometry": len(n), "n_meas": len(e)}


def evaluate(estimator, trajs):
    """Pooled position RMSE, average NEES and per-trajectory position MSE.
    The estimator starts from obs.x0_guess and obs.P0, as in eval/."""
    mse, ne = [], []
    for tr in trajs:
        try:
            out = estimator.run(tr.obs)
            e = state_error(out.x_hat, tr.x_true)
            ok = bool(np.all(np.isfinite(out.x_hat)))
            if ok:
                ne.append(np.mean(np.einsum("ti,ti->t", e,
                                            np.linalg.solve(out.P, e[..., None])[..., 0])))
        except np.linalg.LinAlgError:
            ok = False
        mse.append(float(np.mean(np.sum(e[:, :2] ** 2, axis=1))) if ok else np.inf)
    mse = np.array(mse)
    if not np.all(np.isfinite(mse)):
        return np.inf, np.inf, mse
    return float(np.sqrt(mse.mean())), float(np.mean(ne)), mse


def tune_scales(make_estimator, val_trajs, noise: dict,
                odo_scales=(0.1, 0.3, 1, 3, 10), meas_scales=(0.1, 0.3, 1, 3, 10),
                mse_rel_tol: float = 0.04):
    """make_estimator(noise_override) -> Estimator. Returns (best dict, table of (a, b, rmse, anees))."""
    rows = []
    for a, b in itertools.product(odo_scales, meas_scales):
        nz = {"sigma_v": noise["sigma_v"] * np.sqrt(a), "sigma_w": noise["sigma_w"] * np.sqrt(a),
              "sigma_r": noise["sigma_r"] * np.sqrt(b), "sigma_b": noise["sigma_b"] * np.sqrt(b)}
        rows.append((a, b, nz, *evaluate(make_estimator(nz), val_trajs)))
    best_mse = rows[int(np.argmin([r[3] for r in rows]))][5]
    near = []
    for r in rows:
        d = r[5] - best_mse
        if not np.all(np.isfinite(d)):
            continue
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
        if d.mean() <= max(se, mse_rel_tol * best_mse.mean()):
            near.append(r)
    a, b, nz, rmse, anees, _ = min(near, key=lambda r: abs(np.log(max(r[4], 1e-12) / 3.0)))
    table = [(r[0], r[1], r[3], r[4]) for r in rows]
    return {"odo_scale": a, "meas_scale": b, "noise_override": {k: float(nz[k]) for k in NOISE_KEYS},
            "val_pos_rmse": rmse, "val_anees": anees}, table
