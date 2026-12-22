"""Monte Carlo evaluation of every estimator on scenarios S0-S7. Owner: D.

Usage
-----
    # every scenario found in data/ (data/S0/test.npz ... data/S7/test.npz), every estimator
    python -m eval.run_experiment --data-root data

    # choose scenarios and estimators
    python -m eval.run_experiment --data-root data --scenarios S0 S6 S7 --estimators dead_reckoning ekf ukf

    # learned estimators: one checkpoint per (training scenario, seed); {train} and {seed} are filled in
    python -m eval.run_experiment --data-root data --estimators ekf kalmannet --seeds 0 1 2 3 4 \
        --ckpt "kalmannet=checkpoints/kalmannet_{train}_seed{seed}.pt"

    # one split file only (the old behaviour)
    python -m eval.run_experiment --data data/S0/test.npz

Estimators that are not implemented yet (NotImplementedError, ImportError) or whose checkpoint
is missing are listed as "skipped", so the script works before every module is merged.

What is measured (see eval/metrics.py)
--------------------------------------
Position and heading RMSE (Table III, report eq. in Sec. II-E) are POOLED: the square root
of the mean squared error over all N test trajectories and all T steps. That is the quantity
the PCRLB bounds, so the two columns of Table III are directly comparable. The mean of the
per-trajectory RMSEs is always a little smaller (Jensen's inequality) and is kept in
summary.csv as pos_rmse_traj / head_rmse_deg_traj (same definition as kalmannet/experiments.py).
Also per trajectory: final position error (m), average NEES (only if the estimator returns P),
runtime per step (microseconds; only indicative here, because it is measured while the
evaluation runs; the runtime row of the report comes from python -m eval.timing). For every scenario and estimator with P: the per-step ANEES
over the N trajectories and the fraction of steps inside its 95% chi-square interval.

Mean and spread (every std uses ddof = 1; with a single value the std is empty)
--------------------------------------------------------------------------------
Deterministic estimators (dead reckoning, EKF, UKF), spread_over = "trajectories":
    pos_rmse, head_rmse_deg   pooled RMSE  +/- std of the N per-trajectory RMSEs
    other metrics             mean +/- std of the N per-trajectory values
Learned estimators with several training seeds, spread_over = "seeds":
    pos_rmse, head_rmse_deg   pooled RMSE of each seed, then mean +/- std over the S seeds
    other metrics             mean over the N trajectories for each seed, then mean +/- std over seeds
A learned estimator run with one seed is treated like a deterministic one.

Outputs (results/ is git-ignored)
---------------------------------
    results/summary.csv                one row per (scenario, estimator)
    results/table3.tex                 rows of Table III (position RMSE, mean +/- std)
    results/table_nees_runtime.tex     NEES / ANEES and runtime table (eval/tables.py)
    results/errors/<S>_<estimator>.npz per-step arrays for the plots:
        pos_err (S, N, T) m, head_err (S, N, T) rad, nees (S, N, T) or absent,
        n_visible (N, T), n_nlos (N, T), seeds (S,)   [S = 1 for deterministic estimators]

PCRLB (eval/pcrlb.py, owner A2)
-------------------------------
If eval.pcrlb.pcrlb is implemented, it is called once per scenario as
    bound = pcrlb(trajectories, scenario="S0_nominal")
and must return an array (T,) with the lower bound on the position RMSE at every step,
sqrt(Jinv[0, 0] + Jinv[1, 1]) in metres. The table then shows sqrt(mean(bound**2)), which is
comparable with the position RMSE. While pcrlb raises NotImplementedError the column shows "-".
"""
from __future__ import annotations

import argparse
import csv
import re
import time
from pathlib import Path

import numpy as np

from common.interfaces import load_split
from eval import metrics
from eval.registry import REGISTRY, make

LEARNED = {"kalmannet", "lstm"}          # estimators that are trained with several seeds
# Test scenarios a learned estimator is limited to; an estimator not listed runs on every
# scenario. Since 21 Dec KalmanNet has checkpoints for S0-S4, S6, S7 (S5 uses the S0 models
# through --train-map), so nothing is limited by default. To limit a method, e.g.
# --learned-on kalmannet=S0,S5,S7; the other scenarios then show "n/a" in the tables.
LEARNED_ON: dict = {}
NOT_TRAINED = "n/a (not trained for this scenario)"


def cell_for(r, ok, missing="--"):
    """Table cell: ok(r) for a result, 'n/a' for a scenario the method was not trained for."""
    if isinstance(r, str):
        return "n/a" if r.startswith("n/a") else missing
    return missing if r is None else ok(r)
SKIP_ERRORS = (NotImplementedError, ImportError, FileNotFoundError)


# --------------------------------------------------------------- running
def run_estimator(estimator, trajs) -> dict:
    """Run one estimator on every trajectory and collect the per-step errors."""
    N, T = len(trajs), trajs[0].obs.T
    pos_err, head_err = np.zeros((N, T)), np.zeros((N, T))
    nees, runtime = np.full((N, T), np.nan), np.zeros(N)
    has_P = True
    for i, tr in enumerate(trajs):
        t0 = time.perf_counter()
        out = estimator.run(tr.obs)
        runtime[i] = (time.perf_counter() - t0) / T
        assert out.x_hat.shape == (T, 3), f"x_hat has shape {out.x_hat.shape}, expected ({T}, 3)"
        assert np.all(np.isfinite(out.x_hat)), "x_hat contains NaN or inf"
        pos_err[i] = metrics.position_error(out.x_hat, tr.x_true)
        head_err[i] = metrics.heading_error(out.x_hat, tr.x_true)
        if out.P is None:
            has_P = False
        else:
            nees[i] = metrics.nees(out.x_hat, out.P, tr.x_true)
    return {"pos_err": pos_err, "head_err": head_err,
            "nees": nees if has_P else None, "runtime": runtime}


def per_trajectory(r: dict) -> dict:
    """One number per trajectory for every metric."""
    out = {
        "pos_rmse": np.sqrt(np.mean(r["pos_err"] ** 2, axis=1)),
        "head_rmse_deg": np.degrees(np.sqrt(np.mean(r["head_err"] ** 2, axis=1))),
        "final_pos_err": r["pos_err"][:, -1],
        "us_per_step": 1e6 * r["runtime"],
    }
    if r["nees"] is not None:
        out["nees"] = np.mean(r["nees"], axis=1)
    return out


def consistency(nees_runs: np.ndarray) -> dict:
    """Per-step ANEES over the N runs and the share of steps inside the 95% interval."""
    a = metrics.anees(nees_runs)
    lo, hi = metrics.anees_bounds(nees_runs.shape[0])
    return {"anees_lo": lo, "anees_hi": hi, "anees_in95": float(np.mean((a >= lo) & (a <= hi)))}


def evaluate(name, trajs, seeds, ckpt_template, train_scen) -> dict:
    """Mean and spread of every metric for one estimator on one scenario."""
    learned = name in LEARNED
    if learned and not ckpt_template and len(seeds) > 1:
        # without a template every seed would load the same default checkpoint
        # (kalmannet: checkpoints/kalmannet_S0_seed0.pt) and the "spread over seeds" would be 0
        raise FileNotFoundError(f"{name}: several seeds need --ckpt \"{name}=..._{{train}}_seed{{seed}}.pt\"")
    runs = []
    for seed in (seeds if learned else [None]):
        kwargs = {}
        if learned and ckpt_template:
            path = ckpt_template.format(train=train_scen, seed=seed)
            if not Path(path).exists():
                raise FileNotFoundError(f"checkpoint {path} not found")
            kwargs["checkpoint"] = path
        runs.append(run_estimator(make(name, **kwargs), trajs))

    per_run = [per_trajectory(r) for r in runs]           # list over seeds of {metric: (N,)}
    by_seeds = learned and len(runs) > 1
    stats = {"n_traj": len(trajs), "n_seeds": len(runs) if learned else 0,
             "spread_over": "seeds" if by_seeds else "trajectories"}

    # pooled RMSE over all trajectories and steps (Table III); one value per seed
    pooled = {"pos_rmse": [metrics.pooled_rmse(r["pos_err"]) for r in runs],
              "head_rmse_deg": [float(np.degrees(metrics.pooled_rmse(r["head_err"]))) for r in runs]}
    for metric, vals in pooled.items():
        spread = vals if by_seeds else per_run[0][metric]     # seeds, or the N per-trajectory RMSEs
        stats[metric] = (float(np.mean(vals)), metrics.sample_std(spread))

    # per-trajectory values; the two RMSEs are stored as pos_rmse_traj / head_rmse_deg_traj
    for metric in per_run[0]:
        if by_seeds:
            vals = [np.mean(p[metric]) for p in per_run]       # one mean per seed
        else:
            vals = per_run[0][metric]                          # one value per trajectory
        key = f"{metric}_traj" if metric in pooled else metric
        stats[key] = (float(np.mean(vals)), metrics.sample_std(vals))
    if runs[0]["nees"] is not None:
        stats.update(consistency(runs[0]["nees"]))
    stats["arrays"] = {
        "pos_err": np.stack([r["pos_err"] for r in runs]),
        "head_err": np.stack([r["head_err"] for r in runs]),
        **({"nees": np.stack([r["nees"] for r in runs])} if runs[0]["nees"] is not None else {}),
        "seeds": np.array([s for s in seeds] if learned else [-1]),
    }
    return stats


def try_pcrlb(trajs) -> tuple[float | None, str]:
    """Position-RMSE lower bound for the scenario, or None with the reason."""
    try:
        from eval.pcrlb import pcrlb
        bound = np.asarray(pcrlb(trajs, scenario=trajs[0].obs.meta.get("scenario")), dtype=float)
        return float(np.sqrt(np.mean(bound ** 2))), "ok"
    except NotImplementedError:
        return None, "not implemented yet"
    except Exception as e:  # noqa: BLE001  (a bug in pcrlb must not stop the evaluation)
        return None, f"{type(e).__name__}: {e}"


# ---------------------------------------------------------------- output
def pm(stat, fmt=".3f", sep=" ± ") -> str:
    """'mean ± std'; just the mean when the std is undefined (a single value)."""
    if stat is None:
        return "-"
    mean, std = stat
    return f"{mean:{fmt}}" if np.isnan(std) else f"{mean:{fmt}}{sep}{std:{fmt}}"


# names in table3.tex (a raw "_" breaks LaTeX)
TEX_NAMES = {"dead_reckoning": "DR", "ekf": "EKF", "ukf": "UKF", "ekf_gate": "EKF-gate",
             "ukf_gate": "UKF-gate", "ekf_tuned": "EKF-tuned", "kalmannet": "KalmanNet", "lstm": "LSTM"}


def tex_name(name: str) -> str:
    return TEX_NAMES.get(name, name.replace("_", r"\_"))


def print_scenario(scen, n, results, pcrlb_value, pcrlb_msg):
    print(f"\n=== {scen}  ({n} test trajectories)")
    print(f"{'estimator':<16}{'pos RMSE* [m]':>18}{'heading RMSE [deg]':>21}{'final pos err [m]':>20}"
          f"{'NEES (3 = ideal)':>19}{'ANEES in 95%':>14}{'us/step':>10}{'spread over':>14}")
    for name, r in results.items():
        if isinstance(r, str):
            print(f"{name:<16}  {r}")
            continue
        inside = f"{100 * r['anees_in95']:.0f}%" if "anees_in95" in r else "-"
        spread = r["spread_over"] if r["spread_over"] == "trajectories" else f"{r['n_seeds']} seeds"
        print(f"{name:<16}{pm(r['pos_rmse']):>18}{pm(r['head_rmse_deg'], '.2f'):>21}"
              f"{pm(r['final_pos_err']):>20}{pm(r.get('nees'), '.2f'):>19}{inside:>14}"
              f"{r['us_per_step'][0]:>10.1f}{spread:>14}")
    pc = f"{pcrlb_value:.3f}" if pcrlb_value is not None else f"- ({pcrlb_msg})"
    print(f"{'PCRLB':<16}{pc:>18}")
    print("* pooled RMSE over all trajectories and steps (comparable with the PCRLB); ± std ddof=1")


def write_outputs(out_dir: Path, all_results: dict, pcrlbs: dict, estimators: list[str]):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "errors").mkdir(exist_ok=True)
    cols = ["scenario", "estimator", "n_traj", "n_seeds", "spread_over",
            "pos_rmse_mean", "pos_rmse_std", "head_rmse_deg_mean", "head_rmse_deg_std",
            "pos_rmse_traj_mean", "pos_rmse_traj_std", "head_rmse_deg_traj_mean", "head_rmse_deg_traj_std",
            "final_pos_err_mean", "final_pos_err_std", "nees_mean", "nees_std",
            "anees_lo", "anees_hi", "anees_in95", "us_per_step_mean", "us_per_step_std", "pcrlb_pos"]
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for scen, res in all_results.items():
            for name, r in res.items():
                if name == "_meta" or isinstance(r, str):
                    continue
                row = {"scenario": scen, "estimator": name, "pcrlb_pos": pcrlbs.get(scen)}
                for k, v in r.items():
                    if isinstance(v, tuple):
                        row[f"{k}_mean"], row[f"{k}_std"] = v
                    elif k != "arrays":
                        row[k] = v
                w.writerow([_cell(row.get(c)) for c in cols])
                extra = res["_meta"]
                np.savez_compressed(out_dir / "errors" / f"{scen}_{name}.npz", **r["arrays"], **extra)

    # Table III: position RMSE, one row per scenario
    shown = [e for e in estimators if any(not isinstance(res.get(e, "x"), str) for res in all_results.values())]
    lines = ["% Position RMSE (m): pooled over all test trajectories and steps, +/- std (ddof=1)",
             "% over trajectories (DR/EKF/UKF) or over training seeds (learned). Generated by eval/run_experiment.py",
             "Scen. & " + " & ".join(tex_name(e) for e in shown) + " & PCRLB \\\\"]
    for scen, res in all_results.items():
        cells = []
        for e in shown:
            r = res.get(e)
            cells.append(cell_for(r, lambda x: pm(x["pos_rmse"], sep=" $\\pm$ ")))
        pc = pcrlbs.get(scen)
        cells.append("--" if pc is None else f"{pc:.3f}")
        lines.append(f"{scen} & " + " & ".join(cells) + " \\\\")
    if any(isinstance(r, str) and r.startswith("n/a") for res in all_results.values() for r in res.values()):
        lines.insert(2, "% n/a: the method was not run on this scenario (limited with --learned-on)")
    (out_dir / "table3.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _cell(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return f"{v:.6g}" if isinstance(v, float) else v


def print_table3(all_results, pcrlbs, estimators):
    print("\nTABLE III  position RMSE [m], pooled over trajectories and steps, ± std (ddof=1)")
    print(f"{'scen':<6}" + "".join(f"{e:>20}" for e in estimators) + f"{'PCRLB':>10}")
    for scen, res in all_results.items():
        cells = "".join(f"{cell_for(res.get(e), lambda x: pm(x['pos_rmse']), '-'):>20}" for e in estimators)
        pc = pcrlbs.get(scen)
        print(f"{scen:<6}{cells}{('-' if pc is None else f'{pc:.3f}'):>10}")


# ------------------------------------------------------------------ main
def find_scenarios(root: Path, wanted: list[str] | None) -> dict[str, Path]:
    found = {p.parent.name: p for p in sorted(root.glob("S*/test.npz")) if re.fullmatch(r"S\d+", p.parent.name)}
    if wanted:
        missing = [s for s in wanted if s not in found]
        if missing:
            raise SystemExit(f"no test.npz for {missing} under {root}/ (run: python -m sim.generate --all)")
        found = {s: found[s] for s in wanted}
    if not found:
        raise SystemExit(f"no <S#>/test.npz under {root}/ (run: python -m sim.generate --all)")
    return found


def parse_map(items: list[str]) -> dict[str, str]:
    return dict(item.split("=", 1) for item in items)


def main():
    ap = argparse.ArgumentParser(description="Monte Carlo evaluation over scenarios S0-S7")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--data-root", default="data", help="folder with S0/test.npz ... S7/test.npz")
    src.add_argument("--data", help="evaluate one split file instead")
    ap.add_argument("--scenarios", nargs="+", help="e.g. S0 S6 S7 (default: all found)")
    ap.add_argument("--estimators", nargs="+", default=list(REGISTRY))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0], help="training seeds of the learned estimators")
    ap.add_argument("--ckpt", nargs="*", default=[],
                    help='checkpoint templates, e.g. "kalmannet=checkpoints/kalmannet_{train}_seed{seed}.pt"')
    ap.add_argument("--learned-on", nargs="*", default=[],
                    help='limit a learned estimator to some scenarios, e.g. "kalmannet=S0,S5,S7" '
                         '(default: every scenario); the other scenarios show n/a')
    ap.add_argument("--train-map", nargs="*", default=["S5=S0"],
                    help="test scenario -> scenario the learned model was trained on (default S5=S0)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    if args.data:
        scen_files = {Path(args.data).parent.name or "data": Path(args.data)}
    else:
        scen_files = find_scenarios(Path(args.data_root), args.scenarios)
    ckpts, train_map = parse_map(args.ckpt), parse_map(args.train_map)
    learned_on = dict(LEARNED_ON)
    for name, scens in parse_map(args.learned_on).items():
        learned_on[name] = None if scens == "all" else set(scens.split(","))
    if "kalmannet" in args.estimators and "kalmannet" not in ckpts:
        # KalmanNetEstimator() then loads one default model (KALMANNET_CHECKPOINT or
        # checkpoints/kalmannet_S0_seed0.pt) and uses it for every scenario
        print("note: no --ckpt for kalmannet; it loads its default checkpoint "
              "(KALMANNET_CHECKPOINT or checkpoints/kalmannet_S0_seed0.pt) for EVERY scenario")

    all_results, pcrlbs = {}, {}
    for scen, path in scen_files.items():
        trajs = load_split(path)
        res = {"_meta": {"n_visible": np.stack([t.obs.visible_mask.sum(axis=1) for t in trajs]),
                         "n_nlos": np.stack([t.nlos_mask.sum(axis=1) for t in trajs])}}
        for name in args.estimators:
            if learned_on.get(name) is not None and scen not in learned_on[name]:
                res[name] = NOT_TRAINED
                continue
            try:
                res[name] = evaluate(name, trajs, args.seeds, ckpts.get(name), train_map.get(scen, scen))
            except SKIP_ERRORS as e:
                res[name] = f"skipped ({type(e).__name__}: {e})"
            except Exception as e:  # noqa: BLE001  (one broken estimator must not stop the others)
                res[name] = f"FAILED ({type(e).__name__}: {e})"
        pcrlbs[scen], msg = try_pcrlb(trajs)
        print_scenario(scen, len(trajs), {k: v for k, v in res.items() if k != "_meta"}, pcrlbs[scen], msg)
        all_results[scen] = res

    print_table3(all_results, pcrlbs, args.estimators)
    write_outputs(Path(args.out), all_results, pcrlbs, args.estimators)
    print(f"\nwrote {args.out}/summary.csv, {args.out}/table3.tex, {args.out}/errors/*.npz")
    print("note: us/step above is only indicative; for the runtime in the report run python -m eval.timing")
    from eval.tables import DEFAULT, nees_runtime_table, read_summary   # NEES + runtime table
    try:
        summ = read_summary(Path(args.out) / "summary.csv")
        cols = [e for e in DEFAULT if e in args.estimators] or [e for e in args.estimators if e != "dead_reckoning"]
        from eval.timing import read_runtime
        (Path(args.out) / "table_nees_runtime.tex").write_text(
            nees_runtime_table(summ, cols, read_runtime(Path(args.out) / "runtime.csv")), encoding="utf-8")
        print(f"wrote {args.out}/table_nees_runtime.tex")
    except SystemExit as e:
        print(f"table_nees_runtime.tex skipped ({e})")


if __name__ == "__main__":
    main()
