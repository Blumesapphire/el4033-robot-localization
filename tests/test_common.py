"""Checks for the shared code and the data format. Run: pytest"""
import numpy as np
import pytest

from common import models
from common.dead_reckoning import DeadReckoning
from common.interfaces import load_split, load_split_arrays, save_split
from common.mock_data import LANDMARKS, make_trajectory


def _num_jac(fun, x, eps=1e-6):
    f0 = np.asarray(fun(x)).ravel()
    J = np.zeros((f0.size, x.size))
    for i in range(x.size):
        dx = np.zeros_like(x)
        dx[i] = eps
        diff = np.asarray(fun(x + dx)).ravel() - np.asarray(fun(x - dx)).ravel()
        J[:, i] = diff / (2 * eps)
    return J


@pytest.mark.parametrize("seed", range(5))
def test_motion_jacobians(seed):
    rng = np.random.default_rng(seed)
    x, u, dt = rng.normal(size=3), rng.normal(size=2), 0.1
    x[2] = 0.3  # stay away from the wrap discontinuity
    assert np.allclose(models.motion_jacobian_x(x, u, dt), _num_jac(lambda s: models.motion_model(s, u, dt), x), atol=1e-6)
    assert np.allclose(models.motion_jacobian_u(x, u, dt), _num_jac(lambda c: models.motion_model(x, c, dt), u), atol=1e-6)


@pytest.mark.parametrize("seed", range(5))
def test_measurement_jacobian(seed):
    rng = np.random.default_rng(seed)
    x = np.array([rng.uniform(2, 8), rng.uniform(2, 8), 0.0])
    H = models.measurement_jacobian(x, LANDMARKS).reshape(-1, 3)
    assert np.allclose(H, _num_jac(lambda s: models.measurement_model(s, LANDMARKS), x), atol=1e-5)


def test_wrap_and_innovation():
    assert np.isclose(models.wrap_angle(3 * np.pi / 2), -np.pi / 2)
    nu = models.innovation(np.array([1.0, np.pi - 0.01]), np.array([1.0, -np.pi + 0.01]))
    assert np.isclose(nu[1], -0.02)


def test_split_roundtrip_and_format(tmp_path):
    rng = np.random.default_rng(0)
    trajs = [make_trajectory(rng, T=50) for _ in range(3)]
    save_split(tmp_path / "test.npz", trajs)
    d = load_split_arrays(tmp_path / "test.npz")  # validates the format
    assert d["x_true"].shape == (3, 50, 3)
    assert d["meta"]["scenario"] == "mock"
    loaded = load_split(tmp_path / "test.npz")
    assert np.allclose(loaded[1].x_true, trajs[1].x_true)


def test_dead_reckoning_runs():
    tr = make_trajectory(np.random.default_rng(1), T=50)
    out = DeadReckoning().run(tr.obs)
    assert out.x_hat.shape == (50, 3)
    assert np.allclose(out.x_hat[0], tr.obs.x0_guess)
