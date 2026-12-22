"""Figures of Section V (Fig. 2, 3, 4). Owner: D.

    python -m eval.plots all                 # every figure whose input exists
    python -m eval.plots fig2                # RMSE vs mismatch level   <- results/sweep/sweep.csv
    python -m eval.plots fig3                # error over time, one S7 trajectory <- results/errors/S7_*.npz
    python -m eval.plots fig4                # KalmanNet learning curve <- results/knet_curve/aggregate.csv

Every figure is written as PDF (for LaTeX) and PNG (for a quick look) to report/figures/,
3.5 in wide (one IEEE column). An estimator without results is left out of the figure with a
message; a figure without any input is skipped, so `all` works at any stage of the project.

Inputs
------
fig2  eval/sweep.py -> results/sweep/sweep.csv.
      If that file does not exist, Fig. 2 falls back to a bar chart of S0-S3 from
      results/summary.csv (eval/run_experiment.py), and says so.
fig3  eval/run_experiment.py -> results/errors/<S>_<estimator>.npz (pos_err, n_visible, n_nlos).
      PCRLB line: eval.pcrlb.pcrlb(trajectories, scenario=...) on data/<S>/test.npz, if implemented.
fig4  kalmannet/experiments.py --sizes ... -> <dir>/aggregate.csv (columns scenario, n_train,
      pos_rmse_m_mean_across_seeds_mean, pos_rmse_m_mean_across_seeds_std). A hand-made CSV with
      columns scenario, n_train, pos_rmse_mean, pos_rmse_std also works.
      Reference lines (EKF, ...) come from results/summary.csv of the same scenario, column
      pos_rmse_traj (mean of per-trajectory RMSEs), because C's curve uses that definition;
      the pooled pos_rmse of Table III is slightly larger and would not be comparable.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

# Same colours as C's plot_s0.py / plot_s7.py (dead reckoning red, KalmanNet blue).
# Every estimator has its own colour, line style and marker, so the lines stay apart at one
# IEEE column. Curves that coincide (UKF on EKF) are drawn once with a joint label.
STYLE = {
    "dead_reckoning": ("Dead reckoning", "tab:red", "--", "s"),
    "ekf": ("EKF", "tab:green", "-", "o"),
    "ekf_gate": ("EKF-gate", "tab:cyan", "-.", "P"),
    "ekf_tuned": ("EKF-tuned", "tab:purple", ":", "X"),
    "ukf": ("UKF", "tab:orange", "-", "^"),
    "ukf_gate": ("UKF-gate", "tab:brown", "-.", "v"),
    "kalmannet": ("KalmanNet", "tab:blue", "-", "D"),
    "lstm": ("LSTM", "tab:gray", ":", "*"),
}
ORDER = list(STYLE)
FAMILY_TITLE = {"S1": "S1: wrong Q/R", "S2": "S2: outliers", "S3": "S3: wheel params"}
COLUMN_WIDTH = 3.5   # in, one IEEE column
# C's committed learning curves (aggregate.csv format), newest first: the k0_curve set (KalmanNet
# with the z[0] update, 22 Dec) matches the n = 1000 checkpoints in checkpoints/k0_final used for
# Table III; final1000_complete is the older set without the z[0] update
CURVES_IN_REPO = ["results/k0_curve/aggregate.csv",
                  "results/final1000_complete/learning_curve_aggregate.csv",
                  "report/figures/kalman_learning_curve.csv"]
CURVE_IN_REPO = CURVES_IN_REPO[0]


def label(name):
    return STYLE.get(name, (name,))[0]


def style(name):
    _, color, ls, marker = STYLE.get(name, (name, "black", "-", "o"))
    return {"color": color, "linestyle": ls, "marker": marker}


def ordered(names):
    return sorted(names, key=lambda n: (ORDER.index(n) if n in ORDER else len(ORDER), n))


# ======================================================================= data (no matplotlib)
def read_csv(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _f(x):
    return float(x) if x not in (None, "") else np.nan


def load_sweep(path, estimators=None) -> dict:
    """{family: {estimator: (levels, mean, std)}} sorted by level."""
    out: dict = {}
    for r in read_csv(path):
        if estimators and r["estimator"] not in estimators:
            continue
        out.setdefault(r["family"], {}).setdefault(r["estimator"], []).append(
            (_f(r["level"]), _f(r["pos_rmse_mean"]), np.nan_to_num(_f(r["pos_rmse_std"]))))
    return {fam: {e: tuple(np.array(c) for c in zip(*sorted(v))) for e, v in d.items()}
            for fam, d in out.items()}


def load_summary(path, estimators=None, metric="pos_rmse") -> dict:
    """{scenario: {estimator: (mean, std)}} from results/summary.csv.

    metric="pos_rmse" is the pooled RMSE of Table III. metric="pos_rmse_traj" is the mean of the
    per-trajectory RMSEs, the definition kalmannet/experiments.py uses for the learning curve;
    if that column is missing (older summary.csv) the pooled one is used instead.
    """
    out: dict = {}
    for r in read_csv(path):
        if estimators and r["estimator"] not in estimators:
            continue
        m = metric if f"{metric}_mean" in r else "pos_rmse"
        std = _f(r[f"{m}_std"])
        out.setdefault(r["scenario"], {})[r["estimator"]] = (_f(r[f"{m}_mean"]), 0.0 if np.isnan(std) else std)
    return out


def load_errors(results: Path, scenario: str, estimators=None) -> dict:
    """{estimator: npz dict} for every results/errors/<scenario>_<estimator>.npz found."""
    out = {}
    for p in sorted((results / "errors").glob(f"{scenario}_*.npz")):
        name = p.stem[len(scenario) + 1:]
        if estimators and name not in estimators:
            continue
        with np.load(p, allow_pickle=False) as d:
            out[name] = {k: d[k] for k in d.files}
    return out


def low_visibility(n_visible, n_nlos, min_visible=2, count="los"):
    """Bool (N, T): fewer than `min_visible` landmarks. count='los' counts line-of-sight
    landmarks only (an NLOS reflection is not counted), count='all' counts every
    measurement the estimator receives."""
    n = n_visible - n_nlos if count == "los" else n_visible
    return n < min_visible


def intervals(mask) -> list[tuple[int, int]]:
    """[(start, stop), ...] of the True runs of a 1-D bool array (stop exclusive)."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def pick_trajectory(low) -> int:
    """Trajectory with the most separate low-visibility intervals (then the most such steps)."""
    score = [(len(intervals(row)), int(row.sum())) for row in low]
    return int(max(range(len(score)), key=lambda i: (score[i], -i)))


def load_curve(path, scenario=None) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    """(scenario, n_train, mean, std) of the learning curve, sorted by n_train."""
    rows = read_csv(path)
    if not rows:
        raise ValueError(f"{path} is empty")
    mean_col = next(c for c in ("pos_rmse_m_mean_across_seeds_mean", "pos_rmse_mean") if c in rows[0])
    std_col = next((c for c in ("pos_rmse_m_mean_across_seeds_std", "pos_rmse_std") if c in rows[0]), None)
    scens = list(dict.fromkeys(r["scenario"] for r in rows))
    scenario = scenario or ("S7" if "S7" in scens else scens[0])
    sel = sorted((_f(r["n_train"]), _f(r[mean_col]), _f(r[std_col]) if std_col else 0.0)
                 for r in rows if r["scenario"] == scenario)
    if not sel:
        raise ValueError(f"no rows for {scenario} in {path} (found {scens})")
    n, m, s = (np.array(c) for c in zip(*sel))
    return scenario, n, m, np.nan_to_num(s)          # std is "" with one seed


def try_pcrlb(data_root: Path, scenario: str, traj: int | None = None):
    """(T,) bound, or None with the reason. traj=None: bound for the pooled RMSE over all test
    trajectories; traj=i: bound of trajectory i only (the one drawn in a single-trajectory Fig. 3)."""
    path = data_root / scenario / "test.npz"
    if not path.exists():
        return None, f"{path} not found"
    try:
        from common.interfaces import load_split
        from eval.pcrlb import pcrlb
        trajs = load_split(path)
        sel = trajs if traj is None else [trajs[traj]]
        return np.asarray(pcrlb(sel, scenario=trajs[0].obs.meta.get("scenario")), float), "ok"
    except NotImplementedError:
        return None, "eval/pcrlb.py not implemented yet"
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


def read_dt(data_root: Path, scenario: str, default=0.1) -> float:
    path = data_root / scenario / "test.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            return float(d["dt"])
    return default


# ========================================================================== plotting
def use_log(values, mode="auto", ratio=20.0) -> bool:
    """'log' / 'linear' as given; 'auto': log axis when the plotted values differ by more than
    `ratio` (dead reckoning ~0.4 m next to filters ~0.02 m would flatten the filters to zero)."""
    if mode != "auto":
        return mode == "log"
    v = np.asarray(values, dtype=float).ravel()
    v = v[np.isfinite(v) & (v > 0)]
    return v.size > 1 and v.max() / v.min() > ratio


def set_yscale(ax, log: bool):
    if log:
        from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter
        ax.set_yscale("log")
        # label 0.01, 0.02, 0.05, 0.1, ... in plain numbers instead of only 10^-1, 10^0
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_ylim(bottom=0)


def same_curve(a, b, rtol=0.02, scale=None) -> bool:
    """True if two curves would be drawn on top of each other (e.g. UKF on EKF).
    scale=None: every point within rtol of its own value (right for a log axis);
    scale=h: every point within rtol * h, h = height of a linear axis."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return False
    tol = rtol * (np.maximum(np.abs(b), 1e-12) if scale is None else scale)
    return bool(np.all(np.abs(a - b) <= tol))


def merge_identical(names, curves_of, rtol=0.02, scale=None) -> list[tuple[str, list[str]]]:
    """Group estimators whose curves coincide, so one line is drawn and labelled 'EKF = UKF'
    instead of two lines on top of each other. curves_of(e) -> list of arrays (one per panel).
    Returns [(estimator drawn, [estimators it stands for]), ...] in plotting order."""
    groups: list[tuple[str, list[str]]] = []
    for e in names:
        for head, members in groups:
            ca, cb = curves_of(e), curves_of(head)
            if len(ca) == len(cb) and all(same_curve(x, y, rtol, scale) for x, y in zip(ca, cb)):
                members.append(e)
                break
        else:
            groups.append((e, [e]))
    return groups


def group_label(members) -> str:
    return " = ".join(label(e) for e in members)


def band(m, s, log):
    """Edges of a +-std band; on a log axis the lower edge stays positive."""
    return (np.maximum(m - s, 0.2 * m) if log else m - s), m + s


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.1,
        "lines.markersize": 3.5, "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    })
    return plt


def save(fig, out: Path, stem: str) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{stem}.pdf", out / f"{stem}.png"]
    for p in paths:
        fig.savefig(p, bbox_inches="tight", pad_inches=0.02)
    return paths


def fig2(args) -> list[Path]:
    sweep = Path(args.sweep)
    if not sweep.exists():
        print(f"fig2: {sweep} not found (run: python -m eval.sweep); "
              f"falling back to a bar chart of S0-S3 from {args.results}/summary.csv")
        return fig2_bars(args)
    data = load_sweep(sweep, args.estimators)
    fams = [f for f in (args.families or sorted(data)) if f in data]
    if not fams:
        print(f"fig2: no rows for {args.families} in {sweep}; skipped")
        return []
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, len(fams), figsize=(COLUMN_WIDTH, 1.75 if len(fams) > 1 else 2.2),
                             sharey=not args.no_sharey, squeeze=False)
    names = ordered({e for f in fams for e in data[f]})
    log = use_log(np.concatenate([data[f][e][1] for f in fams for e in data[f]]), args.yscale)
    groups = merge_identical(names, lambda e: [data[f][e][1] if e in data[f] else np.array([np.nan])
                                                for f in fams])
    for _, members in groups:
        if len(members) > 1:
            print(f"fig2: {', '.join(members)} coincide (within 2%); drawn as one line")
    for ax, fam in zip(axes[0], fams):
        for e, members in groups:
            if e not in data[fam]:
                print(f"fig2: no {e} results for {fam}; left out")
                continue
            lv, m, s = data[fam][e]
            st = style(e)
            ax.plot(lv, m, label=group_label(members), **st)
            ax.fill_between(lv, *band(m, s, log), color=st["color"], alpha=0.12, linewidth=0)
        ax.set_title(FAMILY_TITLE.get(fam, fam))
        ax.set_xlabel(r"Mismatch level $\alpha$")
        ticks = np.unique(np.concatenate([data[fam][e][0] for e in data[fam]]))
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    axes[0][0].set_ylabel("Position RMSE (m)")
    set_yscale(axes[0][0], log)       # y is shared unless --no-sharey
    if args.no_sharey:
        for ax in axes[0][1:]:
            set_yscale(ax, log)
    handles, labels = axes[0][0].get_legend_handles_labels()
    ncol = 3 if len(labels) > 4 else len(labels)
    fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False,
               bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handlelength=2.2)
    fig.tight_layout(w_pad=0.4)
    paths = save(fig, Path(args.out), "fig2_rmse_vs_mismatch")
    plt.close(fig)
    return paths


def fig2_bars(args) -> list[Path]:
    path = Path(args.results) / "summary.csv"
    if not path.exists():
        print(f"fig2: {path} not found either; skipped")
        return []
    summ = load_summary(path, args.estimators)
    scens = [s for s in ("S0", "S1", "S2", "S3") if s in summ]
    if not scens:
        print("fig2: no S0-S3 rows in summary.csv; skipped")
        return []
    names = ordered({e for s in scens for e in summ[s]})
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.0))
    w = 0.8 / len(names)
    x = np.arange(len(scens))
    for i, e in enumerate(names):
        m = np.array([summ[s].get(e, (np.nan, np.nan))[0] for s in scens])
        sd = np.array([summ[s].get(e, (np.nan, np.nan))[1] for s in scens])
        ax.bar(x + (i - (len(names) - 1) / 2) * w, m, w, yerr=sd, capsize=2, label=label(e),
               color=style(e)["color"], error_kw={"linewidth": 0.6})
    ax.set_xticks(x, scens)
    if use_log([summ[s][e][0] for s in scens for e in summ[s]], args.yscale):
        ax.set_yscale("log")
    ax.set_ylabel("Position RMSE (m)")
    ax.legend(ncol=min(len(names), 3), frameon=False)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    paths = save(fig, Path(args.out), "fig2_rmse_by_scenario")
    plt.close(fig)
    return paths


def fig3(args) -> list[Path]:
    results, scen = Path(args.results), args.scenario3
    errs = load_errors(results, scen, args.estimators)
    if not errs:
        print(f"fig3: no {results}/errors/{scen}_*.npz (run: python -m eval.run_experiment); skipped")
        return []
    any_e = next(iter(errs.values()))
    low = low_visibility(any_e["n_visible"], any_e["n_nlos"], args.min_visible, args.count)
    N, T = low.shape
    dt = read_dt(Path(args.data_root), scen)
    t = np.arange(T) * dt
    i = pick_trajectory(low) if args.traj == "auto" else int(args.traj)
    if not 0 <= i < N:
        raise SystemExit(f"fig3: --traj {i} out of range (0..{N - 1})")
    bound, msg = (try_pcrlb(Path(args.data_root), scen, None if args.rmse else i)
                  if not args.no_pcrlb else (None, "disabled"))

    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 1.9))
    # one trajectory: its own low-visibility steps; RMSE mode: steps where at least half the runs have them
    shade = (low.mean(axis=0) >= 0.5) if args.rmse else low[i]
    for k, (a, b) in enumerate(intervals(shade)):
        ax.axvspan(t[a] - dt / 2, t[min(b, T) - 1] + dt / 2, color="0.85", linewidth=0,
                   label=f"< {args.min_visible} {'LOS ' if args.count == 'los' else ''}landmarks" if k == 0 else None)
    if not args.rmse and any_e["n_nlos"][i].any():
        # thin strip along the top edge for every step that holds an NLOS (reflected) measurement,
        # kept out of the data area at the bottom where the filter errors are
        for k, (a, b) in enumerate(intervals(any_e["n_nlos"][i] > 0)):
            ax.axvspan(t[a] - dt / 2, t[min(b, T) - 1] + dt / 2, ymin=0.955, ymax=1.0, color="tab:orange",
                       alpha=0.6, linewidth=0, label="NLOS measurement" if k == 0 else None)
    curves = {}
    for e in ordered(errs):
        pe = errs[e]["pos_err"]                       # (S, N, T)
        curves[e] = np.sqrt(np.mean(pe ** 2, axis=(0, 1))) if args.rmse else pe[:, i].mean(axis=0)
    # a linear axis: merge curves that stay within 1% of the axis height of each other
    height = max(float(np.nanmax(y)) for y in curves.values())
    groups = merge_identical(list(curves), lambda e: [curves[e]], rtol=0.01, scale=height)
    for e, members in groups:
        if len(members) > 1:
            print(f"fig3: {', '.join(members)} coincide (within 1% of the axis); drawn as one line")
        st = style(e)
        ax.plot(t, curves[e], color=st["color"], linestyle=st["linestyle"], label=group_label(members))
    if bound is not None and len(bound) == T:
        ax.plot(t, bound, color="black", linestyle=":", label="PCRLB")
    elif bound is not None:
        print(f"fig3: PCRLB has length {len(bound)}, expected {T}; left out")
    else:
        print(f"fig3: PCRLB left out ({msg})")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position RMSE (m)" if args.rmse else "Position error (m)")
    ax.set_xlim(t[0], t[-1])
    # a single error curve dips to ~0 now and then, so judge the scale on the curve medians
    log = use_log([np.median(y) for y in curves.values()], args.yscale)
    set_yscale(ax, log)
    if not log:
        ax.set_ylim(0, 1.12 * height)     # headroom for the NLOS strip along the top edge
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2 if len(groups) <= 3 else 3,
              frameon=False, borderaxespad=0.2, columnspacing=1.0, handlelength=2.2)
    fig.tight_layout()
    stem = f"fig3_error_time_{scen}" + ("_rmse" if args.rmse else "")
    paths = save(fig, Path(args.out), stem)
    plt.close(fig)
    what = f"RMSE over {N} runs" if args.rmse else f"trajectory {i}"
    print(f"fig3: {scen}, {what}, {int(shade.sum())}/{T} steps shaded")
    return paths


def curve_scenarios(path) -> list[str]:
    """Scenarios of a learning-curve CSV that were trained on themselves (S5, trained on S0, is
    left out); every scenario if the CSV has no trained_on column."""
    rows = read_csv(path)
    scens = list(dict.fromkeys(r["scenario"] for r in rows))
    if rows and "trained_on" in rows[0]:
        own = [s for s in scens if any(r["scenario"] == s and r["trained_on"] == s for r in rows)]
        scens = own or scens
    return scens


def fig4(args) -> list[Path]:
    # without --curve: a fresh kalmannet/experiments.py run if there is one, else C's committed CSV
    cands = ([Path(args.curve)] if args.curve
             else [Path("results/knet_curve/aggregate.csv"), *map(Path, CURVES_IN_REPO)])
    path = next((p for p in cands if p.exists()), None)
    if path is None:
        print(f"fig4: {' or '.join(map(str, cands))} not found (run: python -m kalmannet.experiments --sizes ...); skipped")
        return []
    print(f"fig4: learning curve from {path}")
    scens = args.scenario4 or curve_scenarios(path)[:3]
    curves = [load_curve(path, sc) for sc in scens]
    summary = Path(args.results) / "summary.csv"
    # same RMSE definition as C's curve: mean of the per-trajectory RMSEs
    allrefs = load_summary(summary, metric="pos_rmse_traj") if summary.exists() else {}
    vals = [v for _, _, m, _ in curves for v in m]
    vals += [allrefs.get(sc, {})[e][0] for sc in scens for e in args.reference if e in allrefs.get(sc, {})]
    # 5x is enough here: on a linear axis DR (~0.3 m) squeezes the KalmanNet/EKF gap to a few pixels
    log = use_log(vals, args.yscale, ratio=5.0)

    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, len(curves), figsize=(COLUMN_WIDTH, 2.0), sharey=True, squeeze=False)
    for ax, (scen, n, m, s) in zip(axes[0], curves):
        st = style("kalmannet")
        ax.errorbar(n, m, yerr=s, capsize=2, label=label("kalmannet"), elinewidth=0.6, **st)
        refs = allrefs.get(scen, {})
        for e in args.reference:
            if e not in refs:
                print(f"fig4: no {e} result for {scen} in {summary}; left out")
                continue
            mu, sd = refs[e]
            rs = style(e)
            ax.axhline(mu, color=rs["color"], linestyle=rs["linestyle"], label=label(e))
        ax.set_xscale("log")
        ax.set_xticks(n, [f"{v:g}" for v in n])
        ax.minorticks_off()
        ax.set_xlabel("Training trajectories")
        ax.set_title(scen)
    axes[0][0].set_ylabel("Position RMSE (m)")
    set_yscale(axes[0][0], log)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4), frameon=False,
               bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handlelength=2.2)
    fig.tight_layout(w_pad=0.4)
    paths = save(fig, Path(args.out), "fig4_learning_curve_" + "_".join(scens))
    plt.close(fig)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description="Figures of Section V")
    ap.add_argument("figure", choices=["fig2", "fig3", "fig4", "all"])
    ap.add_argument("--results", default="results", help="output folder of eval/run_experiment.py")
    ap.add_argument("--data-root", default="data", help="for dt and the PCRLB (fig3)")
    ap.add_argument("--out", default="report/figures")
    ap.add_argument("--estimators", nargs="+", help="only these (default: every one with results)")
    ap.add_argument("--yscale", choices=["auto", "log", "linear"], default="auto",
                    help="auto: log y axis when the curves differ by more than 20x (DR next to the EKF)")
    # fig2
    ap.add_argument("--sweep", default="results/sweep/sweep.csv")
    ap.add_argument("--families", nargs="+", help="fig2 panels, e.g. S2 (default: all in the sweep)")
    ap.add_argument("--no-sharey", action="store_true", help="fig2: own y axis per panel")
    # fig3
    ap.add_argument("--scenario3", default="S7")
    ap.add_argument("--traj", default="auto", help="fig3 trajectory index, or auto")
    ap.add_argument("--min-visible", type=int, default=2)
    ap.add_argument("--count", choices=["los", "all"], default="los",
                    help="fig3 shading: count line-of-sight landmarks only (los) or every measurement (all)")
    ap.add_argument("--rmse", action="store_true",
                    help="fig3: per-step RMSE over all test runs instead of one trajectory")
    ap.add_argument("--no-pcrlb", action="store_true")
    # fig4
    ap.add_argument("--curve", default=None,
                    help=f"learning-curve CSV (default: results/knet_curve/aggregate.csv, else {CURVE_IN_REPO})")
    ap.add_argument("--scenario4", nargs="+",
                    help="fig4 panels (default: every scenario of the CSV trained on itself, e.g. S0 S7)")
    ap.add_argument("--reference", nargs="*", default=["ekf", "ekf_gate", "dead_reckoning"],
                    help="fig4 horizontal lines from results/summary.csv")
    args = ap.parse_args(argv)

    todo = ["fig2", "fig3", "fig4"] if args.figure == "all" else [args.figure]
    written = []
    for name in todo:
        written += globals()[name](args)
    for p in written:
        print(f"wrote {p}")
    return written


if __name__ == "__main__":
    main()
