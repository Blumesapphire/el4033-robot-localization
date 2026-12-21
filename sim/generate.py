"""Dataset generator for scenarios S0-S7. Owner: A1.

    python -m sim.generate --all                                  # every scenario in configs/
    python -m sim.generate --config configs/S0_nominal.yaml       # one scenario
    python -m sim.generate --all --seed 0 --out-root data --small # quick check (20/5/5 trajectories)

Writes data/<S#>/{train,val,test}.npz in the format of common/interfaces.py
(test-only scenarios such as S5 write test.npz only).

How one trajectory is made
--------------------------
1. Waypoints are drawn in `area` (or a figure-eight for S5).
2. A pure-pursuit controller, which sees the TRUE pose, commands (v_cmd, w_cmd).
3. The robot converts the command to wheel speeds with its NOMINAL wheel radius and
   wheelbase; the body then moves with the TRUE ones (they differ only in S3).
4. The control given to the estimator is the encoder reading converted with the
   NOMINAL parameters, plus odometry noise (sigma_v, sigma_w).
5. Range-bearing measurements of the true pose get measurement noise
   (gaussian, mixture or student_t); landmarks out of range, dropped out, or
   occluded (S6-S7, sim/world.py) are NaN in z. In S7 a blocked landmark may
   still be measured through a reflection, with a positive range bias (nlos_mask).
With obstacles, waypoints and the driven path are kept collision-free.
"""
from __future__ import annotations

import argparse
import copy
import zlib
from pathlib import Path

import numpy as np
import yaml

from common.interfaces import Observation, Trajectory, save_split
from common.models import measurement_model, motion_model, wheel_to_unicycle, wrap_angle
from sim import world

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
SPLITS = ("train", "val", "test")


# ----------------------------------------------------------------- config
def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path) -> dict:
    """base.yaml overridden by the scenario file."""
    with open(CONFIG_DIR / "base.yaml") as f:
        base = yaml.safe_load(f)
    with open(path) as f:
        scen = yaml.safe_load(f) or {}
    cfg = deep_merge(base, scen)
    cfg["landmarks"] = np.asarray(cfg["landmarks"], dtype=float)
    return cfg


def nominal_noise(cfg) -> dict:
    """Noise the filter is allowed to assume (written to meta)."""
    keys = ("sigma_v", "sigma_w", "sigma_r", "sigma_b")
    fn = cfg["filter_noise"]
    src = cfg["noise"] if fn == "same_as_true" else fn
    return {k: float(src[k]) for k in keys}


# ------------------------------------------------------------- trajectory
def random_waypoints(cfg, rng) -> np.ndarray:
    """Random waypoints; with obstacles, every point and leg keeps `clearance` from them."""
    (x0, y0), (x1, y1) = cfg["area"]
    tcfg, obstacles = cfg["trajectory"], cfg["obstacles"]
    pts = []
    for _ in range(10_000):
        p = rng.uniform([x0, y0], [x1, y1])
        if pts and np.linalg.norm(p - pts[-1]) < tcfg["min_spacing"]:
            continue
        if obstacles and not world.path_is_free([pts[-1] if pts else p, p], obstacles, tcfg["clearance"]):
            continue
        pts.append(p)
        if len(pts) == tcfg["n_waypoints"]:
            return np.array(pts)
    raise RuntimeError("no collision-free waypoints found; check obstacles / clearance")


def figure_eight_waypoints(cfg, rng, n=40) -> np.ndarray:
    (x0, y0), (x1, y1) = cfg["area"]
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    a = rng.uniform(0.6, 0.9) * (x1 - x0) / 2
    b = rng.uniform(0.6, 0.9) * (y1 - y0) / 2
    phase = rng.uniform(0, 2 * np.pi)
    s = np.linspace(0, 2 * np.pi, n, endpoint=False) + phase
    pts = np.stack([c[0] + a * np.sin(s), c[1] + b * np.sin(s) * np.cos(s)], axis=1)
    return np.vstack([pts, pts])  # two laps so the path never runs out


def pure_pursuit(x, target, tcfg):
    """(v_cmd, w_cmd) that steers the TRUE pose x toward target."""
    dx, dy = target[0] - x[0], target[1] - x[1]
    alpha = wrap_angle(np.arctan2(dy, dx) - x[2])
    dist = max(np.hypot(dx, dy), 1e-6)
    v = tcfg["v_ref"] * max(np.cos(alpha), 0.2)  # slow down for sharp turns
    w = 2.0 * v * np.sin(alpha) / dist
    return v, float(np.clip(w, -tcfg["w_max"], tcfg["w_max"]))


# ------------------------------------------------------------ measurement
def measurement_noise(cfg, rng, shape) -> np.ndarray:
    """Noise for z of shape (..., 2): columns [range, bearing]."""
    n = cfg["noise"]
    sigma = np.array([n["sigma_r"], n["sigma_b"]])
    dist = n["distribution"]
    if dist == "gaussian":
        return rng.normal(0.0, 1.0, size=shape) * sigma
    if dist == "mixture":
        e = rng.normal(0.0, 1.0, size=shape) * sigma
        outlier = rng.random(shape[:-1]) < n["outlier_prob"]
        e[outlier] *= n["outlier_scale"]
        return e
    if dist == "student_t":
        nu = n["student_dof"]
        scale = np.sqrt((nu - 2) / nu) if nu > 2 else 1.0  # unit variance before scaling
        return rng.standard_t(nu, size=shape) * scale * sigma
    raise ValueError(f"unknown noise distribution: {dist}")


def visibility(cfg, x, landmarks, rng):
    """(measured, nlos, bias) for one pose, each (m,).

    measured: the landmark gives a measurement (line of sight, or a reflection in S7)
    nlos:     that measurement is a reflection; bias is added to its range
    """
    m = landmarks.shape[0]
    in_range = world.within_range(x, landmarks, cfg["max_range"])
    blocked = world.occluded_landmarks(x, landmarks, cfg["obstacles"])
    measured = in_range & ~blocked
    nlos, bias = np.zeros(m, dtype=bool), np.zeros(m)
    ncfg = cfg["nlos"]
    if ncfg.get("enabled"):
        nlos, bias = world.nlos_bias(blocked & in_range, ncfg["prob_reflected"], ncfg["bias_range"], rng)
        measured = measured | nlos
    if cfg["dropout_prob"] > 0:
        keep = rng.random(m) >= cfg["dropout_prob"]
        measured, nlos = measured & keep, nlos & keep
        bias = np.where(nlos, bias, 0.0)
    return measured, nlos, bias


# ------------------------------------------------------------- one sample
def drive(cfg, rng):
    """Follow random (or figure-eight) waypoints. Returns x_true (T, 3), u_meas (T, 2)."""
    dt, T = cfg["dt"], cfg["T"]
    tcfg, rob = cfg["trajectory"], cfg["robot"]
    wps = figure_eight_waypoints(cfg, rng) if tcfg["style"] == "figure_eight" else random_waypoints(cfg, rng)
    x_true = np.zeros((T, 3))
    d = wps[1] - wps[0]
    x_true[0] = [*wps[0], wrap_angle(np.arctan2(d[1], d[0]) + rng.normal(0, 0.2))]
    idx = 1

    u_meas = np.zeros((T, 2))
    for k in range(1, T):
        while idx < len(wps) - 1 and np.hypot(*(wps[idx] - x_true[k - 1, :2])) < tcfg["lookahead"]:
            idx += 1
        v_cmd, w_cmd = pure_pursuit(x_true[k - 1], wps[idx], tcfg)
        # commanded wheel speeds (robot uses its NOMINAL parameters)
        r_n, b_n = rob["nominal_wheel_radius"], rob["nominal_wheelbase"]
        om_r = (v_cmd + w_cmd * b_n / 2) / r_n
        om_l = (v_cmd - w_cmd * b_n / 2) / r_n
        # true motion uses the TRUE parameters
        v_true, w_true = wheel_to_unicycle(om_l, om_r, rob["wheel_radius"], rob["wheelbase"])
        x_true[k] = motion_model(x_true[k - 1], (v_true, w_true), dt)
        # odometry reported to the estimator: NOMINAL conversion + noise
        v_n, w_n = wheel_to_unicycle(om_l, om_r, r_n, b_n)
        u_meas[k] = [v_n + rng.normal(0, cfg["noise"]["sigma_v"]), w_n + rng.normal(0, cfg["noise"]["sigma_w"])]

    return x_true, u_meas


def make_trajectory(cfg, rng) -> Trajectory:
    dt, T, rob = cfg["dt"], cfg["T"], cfg["robot"]
    L = cfg["landmarks"]
    m = L.shape[0]

    for _ in range(100):
        x_true, u_meas = drive(cfg, rng)
        # pure pursuit cuts corners, so also check the path that was actually driven
        if not cfg["obstacles"] or world.path_is_free(x_true[:, :2], cfg["obstacles"], rob["radius"]):
            break
    else:
        raise RuntimeError("could not drive a collision-free trajectory")

    z = np.full((T, m, 2), np.nan)
    vis = np.zeros((T, m), dtype=bool)
    nlos = np.zeros((T, m), dtype=bool)
    for k in range(T):
        vis[k], nlos[k], bias = visibility(cfg, x_true[k], L, rng)
        zk = measurement_model(x_true[k], L) + measurement_noise(cfg, rng, (m, 2))
        zk[:, 0] += bias  # NLOS: the reflected path is longer (range only)
        zk[:, 1] = wrap_angle(zk[:, 1])
        z[k, vis[k]] = zk[vis[k]]

    P0 = np.diag(np.square(cfg["P0_std"]))
    x0_guess = x_true[0] + rng.normal(0, cfg["P0_std"])
    x0_guess[2] = wrap_angle(x0_guess[2])

    meta = {"scenario": cfg["name"], **nominal_noise(cfg),
            "nominal_wheel_radius": rob["nominal_wheel_radius"], "nominal_wheelbase": rob["nominal_wheelbase"]}
    obs = Observation(u=u_meas, z=z, visible_mask=vis, x0_guess=x0_guess, P0=P0,
                      landmarks=L, dt=dt, meta=meta)
    return Trajectory(obs=obs, x_true=x_true, nlos_mask=nlos)


# ------------------------------------------------------------------ split
def split_rng(seed: int, name: str, split: str) -> np.random.Generator:
    """Independent, reproducible stream per (seed, scenario, split)."""
    return np.random.default_rng([seed, zlib.crc32(name.encode()), SPLITS.index(split)])


def generate_scenario(config_path, out_root="data", seed=0, sizes=None) -> list[Path]:
    cfg = load_config(config_path)
    folder = Path(out_root) / cfg["name"].split("_")[0]
    counts = sizes or {s: cfg[f"n_{s}"] for s in SPLITS}
    written = []
    for split in SPLITS:
        if cfg.get("test_only") and split != "test":
            continue
        rng = split_rng(seed, cfg["name"], split)
        trajs = [make_trajectory(cfg, rng) for _ in range(counts[split])]
        path = folder / f"{split}.npz"
        save_split(path, trajs)
        written.append(path)
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--config", nargs="+", help="scenario YAML file(s)")
    g.add_argument("--all", action="store_true", help="every configs/S*.yaml")
    ap.add_argument("--out-root", default="data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--small", action="store_true", help="20/5/5 trajectories per split, for a quick check")
    args = ap.parse_args()

    paths = sorted(CONFIG_DIR.glob("S*.yaml")) if args.all else [Path(p) for p in args.config]
    sizes = {"train": 20, "val": 5, "test": 5} if args.small else None
    for p in paths:
        for w in generate_scenario(p, args.out_root, args.seed, sizes):
            print(f"wrote {w}")


if __name__ == "__main__":
    main()
