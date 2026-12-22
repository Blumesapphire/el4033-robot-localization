"""Runtime per step, measured in one dedicated timing pass. Owner: D.

    python -m eval.timing --data-root data ^
        --ckpt "kalmannet=checkpoints/final1000/kalmannet_{train}_seed{seed}.pt"

Why a separate pass: run_experiment times every call while it also computes metrics, loads
checkpoints and writes files, scenario after scenario for many minutes. On a laptop the clock
speed then drifts (heat, battery saving, background programs), so the same filter can look
several times slower in one scenario than in another. The cost of one step hardly depends on
the scenario (the filters do the same work per landmark), so this script measures it once,
on one scenario, under controlled conditions:

  * the first --n-traj test trajectories of --scenario (default S0, 50 trajectories);
  * --warmup trajectories run first and are not timed (imports, caches, PyTorch kernels);
  * --repeats timed passes over the same trajectories; in every pass each estimator runs once,
    in a rotated order, so a slow-down hits all estimators alike;
  * the garbage collector is paused inside a timed pass;
  * reported value: the MEDIAN over the passes of (pass time / (n_traj * T)), in microseconds
    per step; min and max are kept to show how stable the run was;
  * KalmanNet: training seed 0, CPU, one PyTorch thread (the KalmanNetEstimator default).

Writes <out>/runtime.csv and <out>/runtime_machine.txt, and rewrites
<out>/table_nees_runtime.tex with these medians when <out>/summary.csv exists.
Before running: laptop on the charger, Windows power mode "Best performance", other programs
closed, let it sit idle for a minute. The script warns if it sees the laptop on battery or a
spread (max / min) above 1.3.
"""
from __future__ import annotations

import argparse
import csv
import gc
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from common.interfaces import load_split
from eval.registry import REGISTRY, make
from eval.run_experiment import LEARNED, SKIP_ERRORS, parse_map

DEFAULT_ESTIMATORS = ["dead_reckoning", "ekf", "ukf", "ekf_gate", "ukf_gate", "ekf_tuned", "kalmannet"]
UNSTABLE = 1.3          # warn when the slowest pass is this much slower than the fastest


def power_info() -> dict:
    """On Windows: charger connected or not, and the active power plan (best effort)."""
    info = {}
    if sys.platform != "win32":
        return info
    try:
        import ctypes

        class SYSTEM_POWER_STATUS(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_byte), ("BatteryFlag", ctypes.c_byte),
                        ("BatteryLifePercent", ctypes.c_byte), ("SystemStatusFlag", ctypes.c_byte),
                        ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
        s = SYSTEM_POWER_STATUS()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
            info["on_charger"] = {1: "yes", 0: "NO (battery)"}.get(s.ACLineStatus, "unknown")
            info["battery_saver"] = "on" if s.SystemStatusFlag == 1 else "off"
    except Exception:  # noqa: BLE001
        pass
    try:
        out = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=5)
        info["power_plan"] = out.stdout.strip().split("(")[-1].rstrip(")") or "unknown"
    except Exception:  # noqa: BLE001
        pass
    return info


def machine_info() -> dict:
    info = {"platform": platform.platform(), "processor": platform.processor() or "unknown",
            "python": platform.python_version(), "logical_cpus": str(__import__("os").cpu_count())}
    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        info["torch"] = torch.__version__
        info["torch_threads"] = str(torch.get_num_threads())
    info.update(power_info())
    return info


def timed_pass(estimator, trajs) -> float:
    """Seconds per step for one pass over trajs, garbage collector paused."""
    T = trajs[0].obs.T
    gc.collect()
    gc.disable()
    try:
        t0 = time.perf_counter()
        for tr in trajs:
            estimator.run(tr.obs)
        elapsed = time.perf_counter() - t0
    finally:
        gc.enable()
    return elapsed / (len(trajs) * T)


def build(names, ckpts, seed, train_scen):
    """Instantiate the estimators; skipped ones are returned with the reason."""
    built, skipped = {}, {}
    for name in names:
        kwargs = {}
        if name in LEARNED and name in ckpts:
            path = ckpts[name].format(train=train_scen, seed=seed)
            if not Path(path).exists():
                skipped[name] = f"checkpoint {path} not found"
                continue
            kwargs["checkpoint"] = path
        elif name in LEARNED:
            skipped[name] = f'no --ckpt "{name}=..."'
            continue
        try:
            built[name] = make(name, **kwargs)
        except SKIP_ERRORS as e:
            skipped[name] = f"{type(e).__name__}: {e}"
    return built, skipped


def measure(estimators: dict, trajs, warmup: int, repeats: int) -> dict[str, np.ndarray]:
    """Microseconds per step of every pass, per estimator (rotated order in every pass)."""
    names = list(estimators)
    for name in names:                      # warm-up, not timed
        for tr in trajs[:warmup]:
            estimators[name].run(tr.obs)
    times = {name: [] for name in names}
    for r in range(repeats):
        k = r % len(names)
        for name in names[k:] + names[:k]:
            times[name].append(1e6 * timed_pass(estimators[name], trajs))
    return {name: np.array(v) for name, v in times.items()}


def write_runtime(out_dir: Path, scen, n_traj, repeats, times, info):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "runtime.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["estimator", "scenario", "n_traj", "repeats",
                    "us_per_step_median", "us_per_step_min", "us_per_step_max"])
        for name, t in times.items():
            w.writerow([name, scen, n_traj, repeats, f"{np.median(t):.2f}", f"{t.min():.2f}", f"{t.max():.2f}"])
    (out_dir / "runtime_machine.txt").write_text(
        "".join(f"{k}: {v}\n" for k, v in info.items()), encoding="utf-8")


def read_runtime(path) -> dict[str, dict]:
    """estimator -> row of runtime.csv, or {} if the file does not exist."""
    path = Path(path)
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["estimator"]: r for r in csv.DictReader(f)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Dedicated runtime measurement (median over repeated passes)")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--scenario", default="S0")
    ap.add_argument("--estimators", nargs="+", default=DEFAULT_ESTIMATORS,
                    help=f"default: {' '.join(DEFAULT_ESTIMATORS)} (choices: {' '.join(REGISTRY)})")
    ap.add_argument("--ckpt", nargs="*", default=[],
                    help='e.g. "kalmannet=checkpoints/final1000/kalmannet_{train}_seed{seed}.pt"')
    ap.add_argument("--seed", type=int, default=0, help="training seed of the learned models (default 0)")
    ap.add_argument("--train-map", nargs="*", default=["S5=S0"])
    ap.add_argument("--n-traj", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    trajs = load_split(Path(args.data_root) / args.scenario / "test.npz")[: args.n_traj]
    train_scen = parse_map(args.train_map).get(args.scenario, args.scenario)
    estimators, skipped = build(args.estimators, parse_map(args.ckpt), args.seed, train_scen)
    for name, why in skipped.items():
        print(f"{name:<16} skipped ({why})")
    if not estimators:
        raise SystemExit("nothing to time")

    info = machine_info()
    print("machine: " + ", ".join(f"{k}={v}" for k, v in info.items()))
    if info.get("on_charger", "").startswith("NO"):
        print("WARNING: the laptop runs on battery; plug in the charger and run again")
    if info.get("battery_saver") == "on":
        print("WARNING: battery saver is on; turn it off and run again")
    print(f"timing on {args.scenario}: {len(trajs)} trajectories x {trajs[0].obs.T} steps, "
          f"{args.warmup} warm-up, {args.repeats} passes ...")

    times = measure(estimators, trajs, args.warmup, args.repeats)
    info = machine_info()                  # again: torch is imported now
    print(f"\n{'estimator':<16}{'median':>10}{'min':>10}{'max':>10}   us/step")
    unstable = []
    for name, t in times.items():
        print(f"{name:<16}{np.median(t):>10.1f}{t.min():>10.1f}{t.max():>10.1f}")
        if t.max() > UNSTABLE * t.min():
            unstable.append(name)
    if unstable:
        print(f"WARNING: max/min above {UNSTABLE} for {', '.join(unstable)}: the clock speed changed "
              "during the run; close other programs, keep the charger in, and run again")

    out = Path(args.out)
    write_runtime(out, args.scenario, len(trajs), args.repeats, times, info)
    print(f"\nwrote {out}/runtime.csv, {out}/runtime_machine.txt")
    if (out / "summary.csv").exists():
        from eval.tables import DEFAULT, nees_runtime_table, read_summary
        summ = read_summary(out / "summary.csv")
        cols = [e for e in DEFAULT if e in times or any(e in r for r in summ.values())]
        (out / "table_nees_runtime.tex").write_text(
            nees_runtime_table(summ, cols, read_runtime(out / "runtime.csv")), encoding="utf-8")
        print(f"rewrote {out}/table_nees_runtime.tex with these medians")
    return times


if __name__ == "__main__":
    main()
