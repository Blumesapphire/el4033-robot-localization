"""Run estimators on a test split and print a results table. Owner: D.

    python -m eval.run_experiment --data data/mock/test.npz --estimators dead_reckoning ekf kalmannet

Estimators that are not implemented yet are skipped with a message, so this script
works from day 1 and grows as modules are merged.

TODO (D): loop over scenarios S0-S7, multiple training seeds, mean +/- std,
save results to results/*.csv, plots, NEES, runtime, PCRLB curve.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from common.interfaces import load_split
from eval import metrics
from eval.registry import make


def evaluate(estimator, trajectories):
    pos, head, nees_mean, t_total = [], [], [], 0.0
    for tr in trajectories:
        t0 = time.perf_counter()
        out = estimator.run(tr.obs)
        t_total += time.perf_counter() - t0
        pos.append(metrics.position_rmse(out.x_hat, tr.x_true))
        head.append(metrics.heading_rmse(out.x_hat, tr.x_true))
        if out.P is not None:
            nees_mean.append(metrics.nees(out.x_hat, out.P, tr.x_true).mean())
    steps = sum(tr.obs.T for tr in trajectories)
    return {
        "pos_rmse": (np.mean(pos), np.std(pos)),
        "head_rmse_deg": (np.degrees(np.mean(head)), np.degrees(np.std(head))),
        "nees": (np.mean(nees_mean), np.std(nees_mean)) if nees_mean else None,
        "us_per_step": 1e6 * t_total / steps,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--estimators", nargs="+", default=["dead_reckoning", "ekf", "ukf", "kalmannet", "lstm"])
    args = ap.parse_args()

    trajs = load_split(args.data)
    print(f"{len(trajs)} trajectories from {args.data}\n")
    print(f"{'estimator':<16}{'pos RMSE [m]':>20}{'heading RMSE [deg]':>22}{'NEES':>16}{'us/step':>10}")
    for name in args.estimators:
        try:
            r = evaluate(make(name), trajs)
        except (NotImplementedError, ImportError) as e:
            print(f"{name:<16}  skipped ({type(e).__name__}: {e})")
            continue
        nees = f"{r['nees'][0]:.2f} ± {r['nees'][1]:.2f}" if r["nees"] else "-"
        print(f"{name:<16}{r['pos_rmse'][0]:>12.3f} ± {r['pos_rmse'][1]:<5.3f}"
              f"{r['head_rmse_deg'][0]:>14.2f} ± {r['head_rmse_deg'][1]:<5.2f}{nees:>16}{r['us_per_step']:>10.1f}")


if __name__ == "__main__":
    main()
