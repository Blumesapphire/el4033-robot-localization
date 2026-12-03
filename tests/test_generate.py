"""Checks for the simulator (sim/generate.py). Owner: A1. Run: pytest tests/test_generate.py"""
import numpy as np
import pytest

from common.interfaces import load_split_arrays
from common.models import innovation, measurement_model, motion_model, state_error
from sim.generate import CONFIG_DIR, generate_scenario, load_config, make_trajectory, split_rng

SMALL = {"train": 4, "val": 2, "test": 2}


def _cfg(name):
    return load_config(next(CONFIG_DIR.glob(f"{name}_*.yaml")))


def _trajs(name, n=20, seed=0):
    cfg = _cfg(name)
    rng = split_rng(seed, cfg["name"], "train")
    return cfg, [make_trajectory(cfg, rng) for _ in range(n)]


@pytest.mark.parametrize("name", ["S0", "S1", "S2", "S3", "S4", "S5"])
def test_scenario_files_follow_format(tmp_path, name):
    for path in generate_scenario(next(CONFIG_DIR.glob(f"{name}_*.yaml")), tmp_path, sizes=SMALL):
        load_split_arrays(path)  # raises if the format is wrong


def test_reproducible_with_same_seed():
    _, a = _trajs("S0", n=2, seed=7)
    _, b = _trajs("S0", n=2, seed=7)
    _, c = _trajs("S0", n=2, seed=8)
    assert np.array_equal(a[1].x_true, b[1].x_true)
    assert not np.array_equal(a[1].x_true, c[1].x_true)


def test_robot_stays_near_area():
    cfg, trajs = _trajs("S0")
    (x0, y0), (x1, y1) = cfg["area"]
    xy = np.concatenate([t.x_true[:, :2] for t in trajs])
    assert xy[:, 0].min() > x0 - 1.5 and xy[:, 0].max() < x1 + 1.5
    assert xy[:, 1].min() > y0 - 1.5 and xy[:, 1].max() < y1 + 1.5


def test_s0_measurement_noise_matches_config():
    cfg, trajs = _trajs("S0", n=30)
    res = []
    for t in trajs:
        for k in range(t.obs.T):
            v = t.obs.visible_mask[k]
            res.append(innovation(t.obs.z[k, v], measurement_model(t.x_true[k], t.obs.landmarks)[v]))
    std = np.concatenate(res).std(axis=0)
    assert std[0] == pytest.approx(cfg["noise"]["sigma_r"], rel=0.05)
    assert std[1] == pytest.approx(cfg["noise"]["sigma_b"], rel=0.05)


def test_s0_odometry_is_unbiased_and_s3_is_biased():
    def drift(name):
        _, trajs = _trajs(name, n=30)
        errs = []
        for t in trajs:
            x = t.x_true[0].copy()
            for k in range(1, t.obs.T):  # dead reckoning from the TRUE start
                x = motion_model(x, t.obs.u[k], t.obs.dt)
            errs.append(np.linalg.norm(state_error(x, t.x_true[-1])[:2]))
        return np.mean(errs)
    assert drift("S3") > 2 * drift("S0")


def test_s1_meta_differs_from_true_noise():
    cfg, trajs = _trajs("S1", n=1)
    assert trajs[0].obs.meta["sigma_r"] != cfg["noise"]["sigma_r"]


def test_s2_has_outliers():
    cfg, trajs = _trajs("S2", n=30)
    res = np.concatenate([
        (t.obs.z[k, t.obs.visible_mask[k], 0] - measurement_model(t.x_true[k], t.obs.landmarks)[t.obs.visible_mask[k], 0])
        for t in trajs for k in range(t.obs.T)])
    frac_big = np.mean(np.abs(res) > 4 * cfg["noise"]["sigma_r"])
    assert frac_big > 0.03  # a Gaussian would give ~6e-5


def test_s4_dropout_rate():
    cfg, trajs = _trajs("S4", n=30)
    vis = np.concatenate([t.obs.visible_mask for t in trajs])
    assert 1 - vis.mean() == pytest.approx(cfg["dropout_prob"], abs=0.02)


def test_s5_is_test_only(tmp_path):
    paths = generate_scenario(next(CONFIG_DIR.glob("S5_*.yaml")), tmp_path, sizes=SMALL)
    assert [p.name for p in paths] == ["test.npz"]
