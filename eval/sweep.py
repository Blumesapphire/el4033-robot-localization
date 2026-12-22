"""Mismatch sweep for Fig. 2 (S1-S3 family). Owner: D.

    # generate the sweep data (test split only) and evaluate every estimator
    python -m eval.sweep

    # choose families, levels, estimators, number of test trajectories
    python -m eval.sweep --families S2 --levels 0 0.5 1 2 --estimators dead_reckoning ekf ukf --n-test 100

    # learned estimators: {train} = family (S1/S2/S3), {level} = level tag (a0, a0.5, a1, ...)
    python -m eval.sweep --estimators ekf kalmannet --seeds 0 1 2 3 4 \
        --ckpt "kalmannet=checkpoints/kalmannet_{train}_seed{seed}.pt"

What the mismatch level alpha means
-----------------------------------
alpha = 0 is the nominal world (same as S0), alpha = 1 is the scenario exactly as in
configs/, alpha > 1 is a stronger version of the same mismatch.

    S1 (wrong Q/R)   filter sigma = true sigma * (S1 sigma / true sigma) ** alpha
                     (geometric, so a sigma never becomes negative)
    S2 (outliers)    outlier_prob = alpha * 0.1          (0.1 = configs/S2_heavy_tail.yaml)
    S3 (wheels)      wheel radius / wheelbase error = alpha * (+6% / -7%)

Nothing in sim/ or configs/ is changed. For every (family, level) this script writes a
small override YAML to <out>/configs/ and calls the simulator with it, exactly as
`python -m sim.generate --config <that yaml>` would. The scenario name stays the same
for every level, so all levels use the same random stream (same waypoints and noise
draws): the curves differ only because of the mismatch, not because of new trajectories.

Outputs (results/ is git-ignored)
---------------------------------
    <out>/configs/<S>_<tag>.yaml            override files (tag = a0, a0.5, a1, ...)
    <out>/data/<tag>/<S>/test.npz           generated data (train/val too with --with-train)
    <out>/sweep.csv                         one row per (family, level, estimator):
        family, scenario, level, param, estimator, n_traj, n_seeds, spread_over,
        pos_rmse_mean, pos_rmse_std, head_rmse_deg_mean, head_rmse_deg_std

pos_rmse and head_rmse_deg follow eval/run_experiment.py: pooled RMSE over all test
trajectories and steps (same definition as Table III and the PCRLB), with the std (ddof = 1)
over the per-trajectory RMSEs for EKF/UKF/dead reckoning, or over training seeds for
KalmanNet/LSTM.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import yaml

from common.interfaces import load_split, save_split
from eval.registry import REGISTRY
from eval.run_experiment import SKIP_ERRORS, evaluate

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
FAMILY_FILES = {"S1": "S1_wrong_cov.yaml", "S2": "S2_heavy_tail.yaml", "S3": "S3_param_mismatch.yaml"}
NOISE_KEYS = ("sigma_v", "sigma_w", "sigma_r", "sigma_b")
# ekf_tuned reads classical/tuned/<S>.json, which B identified on the training data of the
# scenario exactly as in configs/ (alpha = 1). Every sweep level keeps the same scenario name,
# so ekf_tuned would apply the alpha = 1 noise at every alpha: a curve that looks like a
# method but is a mismatched setting. Pass --estimators ... ekf_tuned to include it anyway.
NOT_IN_SWEEP = {"ekf_tuned"}
DEFAULT_ESTIMATORS = [e for e in REGISTRY if e not in NOT_IN_SWEEP]
CSV_COLS = ["family", "scenario", "level", "param", "estimator", "n_traj", "n_seeds", "spread_over",
            "pos_rmse_mean", "pos_rmse_std", "head_rmse_deg_mean", "head_rmse_deg_std"]


def _read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def level_tag(level: float) -> str:
    return f"a{level:g}"


def variant_override(family: str, level: float, config_dir: Path = CONFIG_DIR) -> tuple[dict, str]:
    """Override dict (same keys a scenario YAML would have) and a short text of the parameters."""
    base = _read_yaml(config_dir / "base.yaml")
    scen = _read_yaml(config_dir / FAMILY_FILES[family])
    a = float(level)
    if a < 0:
        raise ValueError("mismatch level must be >= 0")
    if family == "S1":
        true, wrong = base["noise"], scen["filter_noise"]
        fn = {k: float(true[k] * (wrong[k] / true[k]) ** a) for k in NOISE_KEYS}
        param = "filter sigma_r={sigma_r:.3g} sigma_v={sigma_v:.3g}".format(**fn)
        return {"name": scen["name"], "filter_noise": fn}, param
    if family == "S2":
        n = {**base["noise"], **scen["noise"]}
        p = float(min(1.0, a * n["outlier_prob"]))
        # mixture also at alpha = 0 (p = 0): identical to Gaussian, but uses the same random stream
        noise = {"distribution": "mixture", "outlier_prob": p, "outlier_scale": float(n["outlier_scale"])}
        return {"name": scen["name"], "noise": noise}, f"outlier_prob={p:.3g}"
    if family == "S3":
        rob = base["robot"]
        r0, b0 = rob["nominal_wheel_radius"], rob["nominal_wheelbase"]
        r = r0 + a * (scen["robot"]["wheel_radius"] - r0)
        b = b0 + a * (scen["robot"]["wheelbase"] - b0)
        param = f"wheel_radius={r:.4g} ({100 * (r / r0 - 1):+.1f}%) wheelbase={b:.4g} ({100 * (b / b0 - 1):+.1f}%)"
        return {"name": scen["name"], "robot": {"wheel_radius": float(r), "wheelbase": float(b)}}, param
    raise ValueError(f"unknown family {family!r}; choose from {list(FAMILY_FILES)}")


def generate_variant(family, level, out: Path, seed=0, n_test=100, with_train=False,
                     n_train=None, n_val=None, force=False) -> tuple[Path, str]:
    """Write the override YAML and its data. Returns (test.npz path, parameter text)."""
    from sim.generate import load_config, make_trajectory, split_rng  # needs pyyaml only

    override, param = variant_override(family, level)
    tag = level_tag(level)
    cfg_path = out / "configs" / f"{family}_{tag}.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(override, sort_keys=False), encoding="utf-8")

    cfg = load_config(cfg_path)
    folder = out / "data" / tag / family
    sizes = {"test": n_test}
    if with_train:
        sizes.update(train=n_train or cfg["n_train"], val=n_val or cfg["n_val"])
    for split, n in sizes.items():
        path = folder / f"{split}.npz"
        if path.exists() and not force and _n_traj(path) == n:
            continue
        rng = split_rng(seed, cfg["name"], split)
        save_split(path, [make_trajectory(cfg, rng) for _ in range(n)])
        print(f"wrote {path}  ({param})")
    return folder / "test.npz", param


def _n_traj(path: Path) -> int:
    with np.load(path, allow_pickle=False) as d:
        return int(d["x_true"].shape[0])


def run_sweep(families, levels, estimators, out: Path, seed=0, n_test=100, seeds=(0,),
              ckpts=None, with_train=False, force=False) -> list[dict]:
    ckpts = ckpts or {}
    rows = []
    for fam in families:
        for level in levels:
            test_path, param = generate_variant(fam, level, out, seed, n_test, with_train, force=force)
            trajs = load_split(test_path)
            print(f"\n=== {fam}  alpha={level:g}  ({param}, {len(trajs)} test trajectories)")
            for name in estimators:
                tmpl = ckpts.get(name)
                if tmpl:
                    tmpl = tmpl.replace("{level}", level_tag(level))
                try:
                    r = evaluate(name, trajs, list(seeds), tmpl, fam)
                except SKIP_ERRORS as e:
                    print(f"  {name:<16} skipped ({type(e).__name__}: {e})")
                    continue
                except Exception as e:  # noqa: BLE001  (one broken estimator must not stop the others)
                    print(f"  {name:<16} FAILED ({type(e).__name__}: {e})")
                    continue
                rows.append({"family": fam, "scenario": trajs[0].obs.meta.get("scenario", fam),
                             "level": level, "param": param, "estimator": name,
                             "n_traj": r["n_traj"], "n_seeds": r["n_seeds"], "spread_over": r["spread_over"],
                             "pos_rmse_mean": r["pos_rmse"][0], "pos_rmse_std": r["pos_rmse"][1],
                             "head_rmse_deg_mean": r["head_rmse_deg"][0],
                             "head_rmse_deg_std": r["head_rmse_deg"][1]})
                print(f"  {name:<16} pos RMSE {r['pos_rmse'][0]:.3f} ± {r['pos_rmse'][1]:.3f} m")
    return rows


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if isinstance(v, float) and np.isnan(v) else f"{v:.6g}" if isinstance(v, float) else v)
                        for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser(description="Mismatch sweep over the S1-S3 family (Fig. 2)")
    ap.add_argument("--families", nargs="+", default=list(FAMILY_FILES), choices=list(FAMILY_FILES))
    ap.add_argument("--levels", nargs="+", type=float, default=[0, 0.5, 1, 1.5, 2])
    ap.add_argument("--estimators", nargs="+", default=DEFAULT_ESTIMATORS,
                    help="default: every registered estimator except ekf_tuned (see NOT_IN_SWEEP)")
    ap.add_argument("--n-test", type=int, default=100, help="test trajectories per level")
    ap.add_argument("--seed", type=int, default=0, help="simulator seed")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0], help="training seeds of the learned estimators")
    ap.add_argument("--ckpt", nargs="*", default=[],
                    help='e.g. "kalmannet=checkpoints/kalmannet_{train}_seed{seed}.pt" ({level} also allowed)')
    ap.add_argument("--with-train", action="store_true",
                    help="also write train/val splits for every level (to train a learned model per level)")
    ap.add_argument("--force", action="store_true", help="regenerate data even if it exists")
    ap.add_argument("--out", default="results/sweep")
    args = ap.parse_args()

    out = Path(args.out)
    rows = run_sweep(args.families, args.levels, args.estimators, out, args.seed, args.n_test,
                     args.seeds, dict(item.split("=", 1) for item in args.ckpt), args.with_train, args.force)
    write_csv(out / "sweep.csv", rows)
    print(f"\nwrote {out / 'sweep.csv'}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
