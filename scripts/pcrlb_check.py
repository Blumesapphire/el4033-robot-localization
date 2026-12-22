"""Check that the EKF reaches (but does not beat) the PCRLB. Owner: D. Optional, for Sec. V.

Keeps the true paths and the visibility of a test split, redraws the odometry, measurement and
prior noise `--repeats` times per path, runs the EKF and compares its pooled position RMSE with
eval.pcrlb. Only for scenarios with Gaussian noise and no NLOS (S0, S1, S3*, S4, S5, S6).
(*S3: the redrawn odometry uses the true wheel parameters, so the EKF has no mismatch here.)

    python scripts/pcrlb_check.py --data data/S0/test.npz --repeats 10
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.interfaces import Observation, load_split  # noqa: E402
from common.models import measurement_model, state_error, wrap_angle  # noqa: E402
from eval.pcrlb import pcrlb_matrices, scenario_config  # noqa: E402
from eval.registry import make  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--estimator", default="ekf")
    ap.add_argument("--seed", type=int, default=123)
    a = ap.parse_args()

    trajs = load_split(a.data)
    cfg = scenario_config(trajs[0].obs.meta["scenario"])
    nz = cfg["noise"]
    if nz["distribution"] != "gaussian" or cfg["nlos"].get("enabled"):
        sys.exit("only for Gaussian scenarios without NLOS")
    P = pcrlb_matrices(trajs)
    bpos = P[..., 0, 0] + P[..., 1, 1]                      # (N, T)
    rng = np.random.default_rng(a.seed)
    est = make(a.estimator)
    mse = np.zeros_like(bpos)
    p0_std = np.array(cfg["P0_std"])
    for n, t in enumerate(trajs):
        x, dt, vis, L = t.x_true, t.obs.dt, t.obs.visible_mask, t.obs.landmarks
        dp = x[1:, :2] - x[:-1, :2]
        u_true = np.zeros((len(x), 2))
        u_true[1:, 0] = (dp[:, 0] * np.cos(x[:-1, 2]) + dp[:, 1] * np.sin(x[:-1, 2])) / dt
        u_true[1:, 1] = wrap_angle(x[1:, 2] - x[:-1, 2]) / dt
        for _ in range(a.repeats):
            u = u_true.copy()
            u[1:] += rng.normal(0, 1, (len(x) - 1, 2)) * [nz["sigma_v"], nz["sigma_w"]]
            z = np.full(t.obs.z.shape, np.nan)
            for k in range(len(x)):
                zk = measurement_model(x[k], L) + rng.normal(0, 1, (L.shape[0], 2)) * [nz["sigma_r"], nz["sigma_b"]]
                zk[:, 1] = wrap_angle(zk[:, 1])
                z[k, vis[k]] = zk[vis[k]]
            x0 = x[0] + rng.normal(0, 1, 3) * p0_std
            x0[2] = wrap_angle(x0[2])
            obs = Observation(u=u, z=z, visible_mask=vis, x0_guess=x0, P0=t.obs.P0, landmarks=L, dt=dt,
                              meta={**t.obs.meta, "nominal_wheel_radius": cfg["robot"]["wheel_radius"],
                                    "nominal_wheelbase": cfg["robot"]["wheelbase"]})
            e = state_error(est.run(obs).x_hat, x)
            mse[n] += (e[:, 0] ** 2 + e[:, 1] ** 2) / a.repeats
    ratio = np.sqrt(mse.mean() / bpos.mean())
    idx = [rng.integers(0, len(trajs), len(trajs)) for _ in range(2000)]
    boot = [np.sqrt(mse[i].mean() / bpos[i].mean()) for i in idx]
    print(f"{a.data}: {a.estimator} pooled RMSE {np.sqrt(mse.mean()):.5f} m, PCRLB {np.sqrt(bpos.mean()):.5f} m, "
          f"ratio {ratio:.4f} (95% bootstrap {np.percentile(boot, 2.5):.4f} to {np.percentile(boot, 97.5):.4f})")


if __name__ == "__main__":
    main()
