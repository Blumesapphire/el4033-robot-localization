"""Reproducible multi-seed training, validation-only tuning, and learning curves.

Writes training metadata, per-trajectory metrics, and seed-level aggregates
to ignored results/ and checkpoints/. S5 always uses S0 training, no leakage.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from common.interfaces import load_split
from eval.metrics import position_rmse, heading_rmse
from kalmannet.model import KalmanNetEstimator
from kalmannet.train import train


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def assess(checkpoint, test_file, scenario, trained_on, seed, n_train, device="cpu",
           eval_batch_size=1, runtime_samples=0):
    """Identical trajectory metrics; inference timing always uses .run(obs).

    Batched fast evaluation is optional. In that mode, time a fixed prefix of
    individual trajectories separately (runtime_samples, 0 means all).
    """
    estimator = KalmanNetEstimator(checkpoint, device, threads=None)
    trajectories = load_split(test_file)
    rows = []
    runtime_n = min(runtime_samples or len(trajectories), len(trajectories))
    if eval_batch_size < 1 or runtime_n < 1:
        raise ValueError("eval batch size and runtime sample count must be positive")
    predictions = []
    if eval_batch_size > 1:
        def tensor(a, dtype=torch.float32):
            return torch.as_tensor(a, dtype=dtype, device=device)
        with torch.inference_mode():
            for start in range(0, len(trajectories), eval_batch_size):
                obs = [tr.obs for tr in trajectories[start:start+eval_batch_size]]
                predictions.extend(estimator.model(
                    tensor(np.stack([o.u for o in obs])),
                    tensor(np.stack([o.z for o in obs])),
                    tensor(np.stack([o.visible_mask for o in obs]), torch.bool),
                    tensor(np.stack([o.x0_guess for o in obs])),
                    tensor(obs[0].landmarks), obs[0].dt).cpu().numpy())
    for idx, tr in enumerate(trajectories):
        timing = ""
        if eval_batch_size == 1 or idx < runtime_n:
            t0 = time.perf_counter()
            out = estimator.run(tr.obs)
            dt = time.perf_counter() - t0
            if idx < runtime_n:
                timing = dt * 1e6 / tr.obs.T
            xhat = out.x_hat if eval_batch_size == 1 else predictions[idx]
        else:
            xhat = predictions[idx]
        rows.append({"scenario": scenario, "trained_on": trained_on, "seed": seed,
                     "n_train": n_train, "trajectory": idx,
                     "pos_rmse_m": position_rmse(xhat, tr.x_true),
                     "heading_rmse_deg": np.degrees(heading_rmse(xhat, tr.x_true)),
                     "us_per_step": timing})
    summary = {"scenario": scenario, "trained_on": trained_on, "seed": seed,
               "n_train": n_train, "n_test": len(rows), "n_runtime": runtime_n}
    for metric in ("pos_rmse_m", "heading_rmse_deg", "us_per_step"):
        vals = np.array([r[metric] for r in rows if r[metric] != ""])
        summary[metric + "_mean"] = float(vals.mean())
        summary[metric + "_trajectory_std"] = float(vals.std())
    return rows, summary


def aggregate(seed_rows):
    groups = {}
    for r in seed_rows:
        groups.setdefault((r["scenario"], r["trained_on"], r["n_train"]), []).append(r)
    result = []
    for (scenario, trained_on, n_train), rows in groups.items():
        item = {"scenario": scenario, "trained_on": trained_on, "n_train": n_train,
                "n_seeds": len(rows), "n_test": rows[0]["n_test"], "n_runtime": rows[0]["n_runtime"]}
        for metric in ("pos_rmse_m_mean", "heading_rmse_deg_mean",
                       "us_per_step_mean", "training_seconds"):
            vals = np.array([r[metric] for r in rows])
            item[metric + "_across_seeds_mean"] = float(vals.mean())
            item[metric + "_across_seeds_std"] = float(vals.std(ddof=1)) if len(rows)>1 else ""
        result.append(item)
    return result


def plots(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for metric, ylabel in (("pos_rmse_m_mean", "Position RMSE (m)"),
                           ("heading_rmse_deg_mean", "Heading RMSE (deg)")):
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        for scenario in sorted({r["scenario"] for r in rows}):
            rr = sorted([r for r in rows if r["scenario"] == scenario], key=lambda r:r["n_train"])
            y = [r[metric + "_across_seeds_mean"] for r in rr]
            sd = [float(r[metric + "_across_seeds_std"] or 0) for r in rr]
            ax.errorbar([r["n_train"] for r in rr], y, yerr=sd, marker="o", capsize=3, label=scenario)
        ax.set(xlabel="Training trajectories", ylabel=ylabel)
        ax.grid(alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(Path(out) / (metric + "_learning_curve.png"), dpi=180)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default="results/kalmannet")
    ap.add_argument("--checkpoint-dir", default="checkpoints")
    ap.add_argument("--scenarios", nargs="+", default=["S0","S1","S2","S3","S4","S5","S6","S7"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0,1,2,3,4])
    ap.add_argument("--sizes", type=int, nargs="+", help="Nested learning-curve training subsets")
    ap.add_argument("--reuse-full-dir", type=Path,
                    help="For size 1000, reuse validated revised full-training checkpoints")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tune-lr", type=float, nargs="+",
                    help="Optional validation-only LR candidates; selected separately per training scenario using seed 0")
    ap.add_argument("--heading-weight", type=float, default=1.0)
    ap.add_argument("--hidden-size", type=int, default=48)
    ap.add_argument("--embedding-size", type=int, default=24)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--eval-batch-size", type=int, default=1)
    ap.add_argument("--runtime-samples", type=int, default=0, help="Individually timed trajectories; 0 = all")
    ap.add_argument("--train-on-s0", action="store_true",
                    help="Train on nominal data and transfer unchanged to every test scenario")
    a = ap.parse_args()
    if a.reuse_full_dir is not None and (not a.sizes or 1000 not in a.sizes or a.tune_lr):
        ap.error("--reuse-full-dir requires --sizes including 1000, without --tune-lr")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(a.data_root)
    ckpts = Path(a.checkpoint_dir)
    torch.set_num_threads(a.threads)
    all_rows, seed_rows, tuning = [], [], []
    completed = {}
    train_sources = {s: ("S0" if s == "S5" or a.train_on_s0 else s) for s in a.scenarios}
    lrs = {}
    defaults = dict(epochs=a.epochs, batch_size=a.batch_size, lr=a.lr, device=a.device,
                    heading_weight=a.heading_weight, hidden_size=a.hidden_size,
                    embedding_size=a.embedding_size, patience=a.patience, threads=a.threads)

    for source in sorted(set(train_sources.values())):
        if a.tune_lr:
            # Validation set only; no test evaluation during candidate selection.
            for lr in a.tune_lr:
                ck = ckpts / f"tune_{source}_lr{lr:g}.pt"
                fit = train(data/source, ck, seed=0, subset=max(a.sizes) if a.sizes else None,
                            **{**defaults, "lr": lr})
                tuning.append({"trained_on": source, "lr": lr, "val_loss": fit["val_loss"]})
                write_csv(out/"tuning.csv", tuning)
            lrs[source] = min((r for r in tuning if r["trained_on"]==source),
                              key=lambda r:r["val_loss"])["lr"]
        else:
            lrs[source] = a.lr

    for scenario, source in train_sources.items():
        for size in (a.sizes or [None]):
            for seed in a.seeds:
                key = (source, size, seed)
                if key not in completed:
                    suffix = f"_n{size}" if size is not None else ""
                    ck = ckpts / f"kalmannet_{source}{suffix}_seed{seed}.pt"
                    if a.reuse_full_dir is not None and size == 1000:
                        ck = a.reuse_full_dir / f"kalmannet_{source}_seed{seed}.pt"
                        if not ck.is_file() or not ck.with_suffix(".json").is_file():
                            raise FileNotFoundError(f"Missing full checkpoint or metadata: {ck}")
                        fit = json.loads(ck.with_suffix(".json").read_text())
                        payload = torch.load(ck, map_location="cpu", weights_only=True)
                        required = {"n_train": 1000, "seed": seed, "epochs": a.epochs,
                                    "batch_size": a.batch_size, "lr": lrs[source],
                                    "heading_weight": a.heading_weight, "clip": 1.0,
                                    "hidden_size": a.hidden_size, "embedding_size": a.embedding_size,
                                    "patience": a.patience, "update_at_zero": True}
                        mismatches = [k for k, v in required.items() if fit.get(k) != v]
                        if Path(fit["data"]).resolve() != (data/source).resolve():
                            mismatches.append("data")
                        if not payload["model_config"].get("update_at_zero", False):
                            mismatches.append("checkpoint model_config.update_at_zero")
                        if mismatches:
                            raise ValueError(f"{ck}: incompatible full-training settings: {mismatches}")
                        print(f"Reusing full checkpoint: {ck}", flush=True)
                    else:
                        fit = train(data/source, ck, seed=seed, subset=size,
                                    **{**defaults, "lr": lrs[source]})
                    completed[key] = (ck, fit)
                ck, fit = completed[key]
                rows, summary = assess(ck, data/scenario/"test.npz", scenario, source, seed,
                                       fit["n_train"], a.device, a.eval_batch_size, a.runtime_samples)
                summary.update(training_seconds=fit["training_seconds"], best_epoch=fit["best_epoch"],
                               lr=fit["lr"], parameters=fit["parameters"], checkpoint=str(ck))
                all_rows.extend(rows)
                seed_rows.append(summary)
                write_csv(out/"per_trajectory.csv", all_rows)
                write_csv(out/"per_seed.csv", seed_rows)
                write_csv(out/"aggregate.csv", aggregate(seed_rows))
                print(json.dumps(summary), flush=True)
    if a.sizes:
        plots(aggregate(seed_rows), out)


if __name__ == "__main__":
    main()
