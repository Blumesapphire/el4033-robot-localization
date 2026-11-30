"""Simple mock dataset in the FINAL format, so B/C/D/E can start before sim/ is ready.

Nominal scenario only (Gaussian noise, all landmarks visible, no obstacles, no NLOS).
Replace with data from sim/ as soon as A releases a version; no code change needed.

    python -m common.mock_data --out data/mock
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .interfaces import Observation, Trajectory, save_split
from .models import measurement_model, motion_model, wrap_angle

LANDMARKS = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [5.0, -2.0], [5.0, 12.0]])
NOISE = {"sigma_v": 0.05, "sigma_w": 0.03, "sigma_r": 0.10, "sigma_b": 0.02}
P0 = np.diag([0.2 ** 2, 0.2 ** 2, 0.05 ** 2])


def make_trajectory(rng: np.random.Generator, T=200, dt=0.1) -> Trajectory:
    m = LANDMARKS.shape[0]
    x_true = np.zeros((T, 3))
    x_true[0] = [5.0 + rng.normal(0, 0.5), 2.0 + rng.normal(0, 0.5), rng.uniform(-np.pi, np.pi)]

    # smooth random control: wandering around the landmark field
    v_true = 0.5 + 0.2 * np.sin(np.linspace(0, rng.uniform(2, 6), T) + rng.uniform(0, 2 * np.pi))
    w_true = 0.25 * np.sin(np.linspace(0, rng.uniform(2, 8), T) + rng.uniform(0, 2 * np.pi))
    u_true = np.stack([v_true, w_true], axis=1)
    u_true[0] = 0.0

    for k in range(1, T):
        x_true[k] = motion_model(x_true[k - 1], u_true[k], dt)

    u_meas = u_true + rng.normal(0, [NOISE["sigma_v"], NOISE["sigma_w"]], size=u_true.shape)
    u_meas[0] = 0.0

    z = np.zeros((T, m, 2))
    for k in range(T):
        z[k] = measurement_model(x_true[k], LANDMARKS)
    z += rng.normal(0, [NOISE["sigma_r"], NOISE["sigma_b"]], size=z.shape)
    z[..., 1] = wrap_angle(z[..., 1])

    visible = np.ones((T, m), dtype=bool)
    nlos = np.zeros((T, m), dtype=bool)
    x0_guess = x_true[0] + rng.multivariate_normal(np.zeros(3), P0)
    x0_guess[2] = wrap_angle(x0_guess[2])

    obs = Observation(u=u_meas, z=z, visible_mask=visible, x0_guess=x0_guess, P0=P0,
                      landmarks=LANDMARKS, dt=dt, meta={"scenario": "mock", **NOISE})
    return Trajectory(obs=obs, x_true=x_true, nlos_mask=nlos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/mock")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, nargs=3, default=[200, 50, 50], metavar=("TRAIN", "VAL", "TEST"))
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    for split, n in zip(("train", "val", "test"), args.n):
        save_split(Path(args.out) / f"{split}.npz", [make_trajectory(rng) for _ in range(n)])
        print(f"wrote {args.out}/{split}.npz  ({n} trajectories)")


if __name__ == "__main__":
    main()
