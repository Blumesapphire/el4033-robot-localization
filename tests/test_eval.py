"""Checks for the evaluation pipeline (eval/). Owner: D. Run: pytest tests/test_eval.py"""
import numpy as np

from common.interfaces import Estimator, EstimatorOutput
from common.mock_data import make_trajectory
from eval import metrics
from eval.run_experiment import consistency, per_trajectory, run_estimator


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
