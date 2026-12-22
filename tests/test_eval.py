"""Checks for the evaluation pipeline (eval/). Owner: D. Run: pytest tests/test_eval.py"""
import numpy as np

from common.dead_reckoning import DeadReckoning
from common.interfaces import Estimator, EstimatorOutput
from common.mock_data import make_trajectory
from eval import metrics
from eval.run_experiment import consistency, evaluate, per_trajectory, run_estimator, tex_name, write_outputs


class Oracle(Estimator):
    """Truth plus Gaussian noise with a KNOWN covariance: a perfectly consistent 'filter'."""

    def __init__(self, trajs, sigma=(0.1, 0.1, 0.02), seed=0):
        self.truth = {id(t.obs): t.x_true for t in trajs}
        self.P = np.diag(np.square(sigma))
        self.rng = np.random.default_rng(seed)

    def run(self, obs):
        x = self.truth[id(obs)]
        x_hat = x + self.rng.multivariate_normal(np.zeros(3), self.P, size=x.shape[0])
        return EstimatorOutput(x_hat=x_hat, P=np.broadcast_to(self.P, (x.shape[0], 3, 3)))


def test_errors_wrap_heading():
    x_true = np.array([[0.0, 0.0, np.pi - 0.01]])
    x_hat = np.array([[3.0, 4.0, -np.pi + 0.01]])
    assert np.isclose(metrics.position_error(x_hat, x_true)[0], 5.0)
    assert np.isclose(metrics.heading_error(x_hat, x_true)[0], 0.02)


def test_anees_bounds_shrink_with_runs():
    lo10, hi10 = metrics.anees_bounds(10)
    lo100, hi100 = metrics.anees_bounds(100)
    assert lo10 < lo100 < 3.0 < hi100 < hi10
    assert np.isclose(lo100, 2.54, atol=0.01) and np.isclose(hi100, 3.50, atol=0.01)  # chi2(300)/100


def test_consistent_filter_passes_nees_check():
    rng = np.random.default_rng(0)
    trajs = [make_trajectory(rng, T=100) for _ in range(50)]
    r = run_estimator(Oracle(trajs), trajs)
    m = per_trajectory(r)
    assert abs(np.mean(m["nees"]) - 3.0) < 0.15
    assert consistency(r["nees"])["anees_in95"] > 0.85
    assert np.isclose(np.mean(m["pos_rmse"]), np.sqrt(0.02), rtol=0.05)


# ------------------------------------------------ pooled RMSE, ddof = 1, Table III file
def _dr_trajs(n=8, T=60, seed=1):
    rng = np.random.default_rng(seed)
    return [make_trajectory(rng, T=T) for _ in range(n)]


def test_pooled_rmse_is_never_below_mean_of_per_trajectory_rmse():
    err = np.random.default_rng(0).random((20, 50)) * np.linspace(0.1, 3, 20)[:, None]
    per_traj = np.sqrt(np.mean(err ** 2, axis=1))
    assert metrics.pooled_rmse(err) >= per_traj.mean()
    assert np.isclose(metrics.pooled_rmse(err), np.sqrt(np.mean(per_traj ** 2)))   # equal T


def test_sample_std_uses_ddof_1_and_is_nan_for_one_value():
    assert np.isclose(metrics.sample_std([1.0, 2.0, 3.0]), 1.0)
    assert np.isnan(metrics.sample_std([2.0]))


def test_evaluate_reports_pooled_rmse_with_per_trajectory_spread():
    trajs = _dr_trajs()
    r = evaluate("dead_reckoning", trajs, [0], None, "S0")
    pe = r["arrays"]["pos_err"][0]                                  # (N, T)
    per_traj = np.sqrt(np.mean(pe ** 2, axis=1))
    assert np.isclose(r["pos_rmse"][0], np.sqrt(np.mean(pe ** 2)))
    assert np.isclose(r["pos_rmse"][1], np.std(per_traj, ddof=1))
    assert np.isclose(r["pos_rmse_traj"][0], per_traj.mean())
    assert r["pos_rmse"][0] >= r["pos_rmse_traj"][0]
    assert r["spread_over"] == "trajectories"


class Shifted(Estimator):
    """Fake learned estimator: dead reckoning shifted by 0.1 m per 'seed' in the checkpoint name."""

    def __init__(self, checkpoint):
        self.shift = 0.1 * int(str(checkpoint).rsplit("seed", 1)[1].split(".")[0])

    def run(self, obs):
        x = DeadReckoning().run(obs).x_hat.copy()
        x[:, 0] += self.shift
        return EstimatorOutput(x_hat=x)


def test_learned_estimator_spread_is_over_seeds(tmp_path):
    import eval.run_experiment as rx
    for s in (0, 1, 2):
        (tmp_path / f"m_S0_seed{s}.pt").touch()
    old = rx.make
    rx.make = lambda name, **kw: Shifted(**kw)
    try:
        trajs = _dr_trajs()
        r = rx.evaluate("kalmannet", trajs, [0, 1, 2], str(tmp_path / "m_{train}_seed{seed}.pt"), "S0")
    finally:
        rx.make = old
    per_seed = [metrics.pooled_rmse(r["arrays"]["pos_err"][i]) for i in range(3)]
    assert r["spread_over"] == "seeds" and r["n_seeds"] == 3
    assert np.isclose(r["pos_rmse"][0], np.mean(per_seed))
    assert np.isclose(r["pos_rmse"][1], np.std(per_seed, ddof=1))


def test_table3_header_compiles(tmp_path):
    trajs = _dr_trajs(n=3, T=20)
    res = {"S0": {"_meta": {"n_visible": np.zeros((3, 20)), "n_nlos": np.zeros((3, 20))},
                  "dead_reckoning": evaluate("dead_reckoning", trajs, [0], None, "S0"),
                  "my_filter": "skipped (NotImplementedError: x)"}}
    write_outputs(tmp_path, res, {"S0": None}, ["dead_reckoning", "my_filter"])
    tex = (tmp_path / "table3.tex").read_text(encoding="utf-8")
    header = [ln for ln in tex.splitlines() if ln.startswith("Scen.")][0]
    assert header == r"Scen. & DR & PCRLB \\"
    assert tex_name("my_filter") == r"my\_filter"
    assert "_" not in "".join(ln for ln in tex.splitlines() if not ln.startswith("%"))


def test_nees_runtime_table_from_summary(tmp_path):
    from eval.tables import nees_runtime_table, read_summary
    trajs = _dr_trajs(n=3, T=20)
    res = {"S0": {"_meta": {"n_visible": np.zeros((3, 20)), "n_nlos": np.zeros((3, 20))},
                  "dead_reckoning": evaluate("dead_reckoning", trajs, [0], None, "S0")}}
    write_outputs(tmp_path, res, {"S0": None}, ["dead_reckoning"])
    tex = nees_runtime_table(read_summary(tmp_path / "summary.csv"), ["dead_reckoning", "kalmannet"])
    assert r"Scen. & DR \\" in tex and r"S0 & -- \\" in tex       # DR has no covariance
    assert "_" not in "".join(ln for ln in tex.splitlines() if not ln.startswith("%"))


def test_limited_learned_estimator_shows_na(tmp_path):
    from eval.run_experiment import LEARNED_ON, NOT_TRAINED, cell_for
    assert "kalmannet" not in LEARNED_ON          # KalmanNet runs on every scenario by default
    trajs = _dr_trajs(n=3, T=20)
    res = {s: {"_meta": {"n_visible": np.zeros((3, 20)), "n_nlos": np.zeros((3, 20))},
               "dead_reckoning": evaluate("dead_reckoning", trajs, [0], None, s),
               "kalmannet": evaluate("dead_reckoning", trajs, [0], None, s) if s == "S0" else NOT_TRAINED}
           for s in ("S0", "S1")}
    write_outputs(tmp_path, res, {"S0": None, "S1": None}, ["dead_reckoning", "kalmannet"])
    tex = (tmp_path / "table3.tex").read_text(encoding="utf-8")
    assert [ln for ln in tex.splitlines() if ln.startswith("S1 &")][0].split(" & ")[2] == "n/a"
    assert cell_for("skipped (x)", str) == "--"
