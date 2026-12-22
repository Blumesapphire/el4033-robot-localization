"""Checks for the mismatch sweep and the figure script. Owner: D. Run: pytest tests/test_plots.py

The data part needs only numpy and pyyaml; the drawing tests are skipped without matplotlib.
"""
import csv

import numpy as np
import pytest

from eval import plots, sweep


# ------------------------------------------------------------------ sweep
def test_alpha_zero_is_nominal_and_alpha_one_is_the_scenario():
    o, _ = sweep.variant_override("S1", 0)
    assert np.isclose(o["filter_noise"]["sigma_r"], 0.10)          # true sigma (base.yaml)
    o, _ = sweep.variant_override("S1", 1)
    assert np.isclose(o["filter_noise"]["sigma_r"], 0.30)          # S1_wrong_cov.yaml
    o, _ = sweep.variant_override("S2", 0)
    assert o["noise"]["outlier_prob"] == 0.0
    o, _ = sweep.variant_override("S2", 2)
    assert np.isclose(o["noise"]["outlier_prob"], 0.2)
    o, _ = sweep.variant_override("S3", 0)
    assert np.isclose(o["robot"]["wheel_radius"], 0.05) and np.isclose(o["robot"]["wheelbase"], 0.30)
    o, _ = sweep.variant_override("S3", 1)
    assert np.isclose(o["robot"]["wheel_radius"], 0.053) and np.isclose(o["robot"]["wheelbase"], 0.28)


def test_s1_sigma_stays_positive_beyond_the_scenario():
    o, _ = sweep.variant_override("S1", 3)
    assert all(v > 0 for v in o["filter_noise"].values())


def test_sweep_generates_and_evaluates_dead_reckoning(tmp_path):
    rows = sweep.run_sweep(["S3"], [0, 1], ["dead_reckoning"], tmp_path, n_test=3)
    assert [r["level"] for r in rows] == [0, 1]
    assert (tmp_path / "data" / "a1" / "S3" / "test.npz").exists()
    sweep.write_csv(tmp_path / "sweep.csv", rows)
    data = plots.load_sweep(tmp_path / "sweep.csv")
    lv, m, s = data["S3"]["dead_reckoning"]
    assert list(lv) == [0, 1] and np.all(m > 0) and np.all(s >= 0)


# ------------------------------------------------------------------ plots: data part
def test_intervals_and_trajectory_choice():
    assert plots.intervals([0, 1, 1, 0, 1]) == [(1, 3), (4, 5)]
    low = np.array([[0, 1, 1, 1, 0, 0],      # one interval, 3 steps
                    [1, 0, 1, 0, 1, 0],      # three intervals  <- chosen
                    [0, 0, 0, 0, 0, 0]], bool)
    assert plots.pick_trajectory(low) == 1


def test_low_visibility_counts_los_or_all():
    n_vis, n_nlos = np.array([[3, 2, 1]]), np.array([[2, 0, 0]])
    assert plots.low_visibility(n_vis, n_nlos, 2, "los").tolist() == [[True, False, True]]
    assert plots.low_visibility(n_vis, n_nlos, 2, "all").tolist() == [[False, False, True]]


def write_rows(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_learning_curve_reads_c_format(tmp_path):
    p = tmp_path / "aggregate.csv"
    write_rows(p, [{"scenario": "S7", "n_train": n, "pos_rmse_m_mean_across_seeds_mean": m,
                    "pos_rmse_m_mean_across_seeds_std": ""} for n, m in ((100, 0.3), (50, 0.4))])
    scen, n, m, s = plots.load_curve(p)
    assert scen == "S7" and list(n) == [50, 100] and list(m) == [0.4, 0.3] and list(s) == [0, 0]


# ------------------------------------------------------------------ plots: drawing (needs matplotlib)
def fake_results(root, T=50, N=4):
    (root / "errors").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for e in ("dead_reckoning", "ekf"):
        np.savez(root / "errors" / f"S7_{e}.npz", pos_err=rng.random((1, N, T)),
                 head_err=rng.random((1, N, T)), seeds=np.array([-1]),
                 n_visible=rng.integers(0, 4, (N, T)), n_nlos=np.zeros((N, T), int))
    write_rows(root / "summary.csv", [{"scenario": s, "estimator": e, "pos_rmse_mean": 0.3, "pos_rmse_std": 0.05}
                                      for s in ("S0", "S1", "S2", "S3", "S7") for e in ("dead_reckoning", "ekf")])
    write_rows(root / "curve.csv", [{"scenario": "S7", "n_train": n, "pos_rmse_mean": 0.5 / np.sqrt(n),
                                     "pos_rmse_std": 0.01} for n in (25, 100, 400)])


def test_every_figure_is_written_and_missing_inputs_are_skipped(tmp_path):
    pytest.importorskip("matplotlib")
    fake_results(tmp_path)
    out = tmp_path / "fig"
    common = ["--results", str(tmp_path), "--data-root", str(tmp_path / "nodata"), "--out", str(out)]
    written = plots.main(["all", *common, "--sweep", str(tmp_path / "missing.csv"),
                          "--curve", str(tmp_path / "curve.csv")])
    names = {p.name for p in written}
    assert {"fig2_rmse_by_scenario.pdf", "fig3_error_time_S7.pdf", "fig4_learning_curve_S7.pdf"} <= names
    assert all(p.stat().st_size > 0 for p in written)
    # nothing at all -> no figure, no crash
    assert plots.main(["all", "--results", str(tmp_path / "empty"), "--out", str(out),
                       "--sweep", str(tmp_path / "x.csv"), "--curve", str(tmp_path / "y.csv")]) == []


def test_fig4_reference_uses_per_trajectory_rmse_like_c(tmp_path):
    p = tmp_path / "summary.csv"
    write_rows(p, [{"scenario": "S7", "estimator": "ekf", "pos_rmse_mean": 0.36, "pos_rmse_std": 0.18,
                    "pos_rmse_traj_mean": 0.32, "pos_rmse_traj_std": 0.18}])
    assert plots.load_summary(p)["S7"]["ekf"] == (0.36, 0.18)                       # Table III: pooled
    assert plots.load_summary(p, metric="pos_rmse_traj")["S7"]["ekf"] == (0.32, 0.18)
    old = tmp_path / "old.csv"                                                       # before the fix
    write_rows(old, [{"scenario": "S7", "estimator": "ekf", "pos_rmse_mean": 0.3, "pos_rmse_std": ""}])
    assert plots.load_summary(old, metric="pos_rmse_traj")["S7"]["ekf"] == (0.3, 0.0)


def test_every_registered_estimator_has_a_distinct_style_and_tex_name():
    from eval.registry import REGISTRY
    from eval.run_experiment import tex_name
    assert set(REGISTRY) <= set(plots.STYLE)
    looks = [plots.STYLE[e][1:] for e in REGISTRY]
    assert len(set(looks)) == len(looks)
    assert all("_" not in tex_name(e) for e in REGISTRY)


def test_ekf_tuned_is_not_in_the_default_sweep():
    assert "ekf_tuned" not in sweep.DEFAULT_ESTIMATORS and "ekf" in sweep.DEFAULT_ESTIMATORS


def test_log_axis_only_when_curves_differ_a_lot():
    assert plots.use_log([0.5, 0.02]) and not plots.use_log([0.03, 0.02])
    assert plots.use_log([0.03, 0.02], "log") and not plots.use_log([0.5, 0.02], "linear")


def test_coinciding_curves_are_drawn_once_with_a_joint_label():
    a = np.array([0.10, 0.20, 0.30])
    groups = plots.merge_identical(["ekf", "ukf", "ekf_gate"],
                                   lambda e: [{"ekf": a, "ukf": a * 1.01, "ekf_gate": a / 2}[e]])
    assert groups == [("ekf", ["ekf", "ukf"]), ("ekf_gate", ["ekf_gate"])]
    assert plots.group_label(["ekf", "ukf"]) == "EKF = UKF"
    # linear axis: 2 mm apart on a 0.36 m axis counts as the same line
    assert plots.same_curve([0.010, 0.300], [0.012, 0.300], rtol=0.01, scale=0.36)


def test_fig4_panels_are_the_scenarios_trained_on_themselves(tmp_path):
    p = tmp_path / "kalman_learning_curve.csv"
    write_rows(p, [{"scenario": s, "trained_on": t, "n_train": 100, "pos_rmse_m_mean_across_seeds_mean": 0.03,
                    "pos_rmse_m_mean_across_seeds_std": 0.001} for s, t in (("S0", "S0"), ("S5", "S0"), ("S7", "S7"))])
    assert plots.curve_scenarios(p) == ["S0", "S7"]
