"""Checks for occlusion, NLOS and collision-free paths (sim/world.py). Owner: A2."""
import numpy as np
import pytest

from common.interfaces import load_split_arrays
from common.models import measurement_model
from sim import world
from sim.generate import CONFIG_DIR, generate_scenario, load_config, make_trajectory, split_rng

CIRCLE = {"type": "circle", "center": [5, 0], "radius": 1.0}
RECT = {"type": "rect", "min": [4, -1], "max": [6, 1]}


def _trajs(name, n=30):
    cfg = load_config(next(CONFIG_DIR.glob(f"{name}_*.yaml")))
    rng = split_rng(0, cfg["name"], "train")
    return cfg, [make_trajectory(cfg, rng) for _ in range(n)]


@pytest.mark.parametrize("p0,p1,hit", [
    ((0, 0), (10, 0), True),    # through the middle
    ((0, 2), (10, 2), False),   # passes beside
    ((0, 0), (3, 0), False),    # stops before (segment, not infinite line)
    ((5, 3), (5, 2), False),
    ((5, -3), (5, 3), True),    # vertical
    ((5, 0), (5, 0), True),     # degenerate, inside
])
def test_segment_obstacle_intersection(p0, p1, hit):
    assert world.segment_hits(p0, p1, [CIRCLE]) == hit
    assert world.segment_hits(p0, p1, [RECT]) == hit


def test_visibility_combines_occlusion_and_range():
    landmarks = np.array([[10.0, 0.0], [0.0, 3.0], [0.0, 20.0]])
    vis = world.visible_landmarks([0, 0, 0], landmarks, [CIRCLE], max_range=15)
    assert vis.tolist() == [False, True, False]


def test_nlos_only_on_blocked_with_positive_bias():
    blocked = np.tile([True, False], 5000)
    reflected, bias = world.nlos_bias(blocked, 0.5, [0.3, 1.5], np.random.default_rng(0))
    assert not reflected[~blocked].any()
    assert reflected[blocked].mean() == pytest.approx(0.5, abs=0.03)
    assert np.all((bias[reflected] >= 0.3) & (bias[reflected] <= 1.5))
    assert np.all(bias[~reflected] == 0)


@pytest.mark.parametrize("name", ["S6", "S7"])
def test_paths_are_collision_free(name):
    cfg, trajs = _trajs(name)
    for t in trajs:
        assert world.path_is_free(t.x_true[:, :2], cfg["obstacles"], cfg["robot"]["radius"])


def test_s6_masks_match_geometry():
    cfg, trajs = _trajs("S6", n=5)
    for t in trajs:
        assert not t.nlos_mask.any()
        for k in range(t.obs.T):
            expected = world.visible_landmarks(t.x_true[k], t.obs.landmarks, cfg["obstacles"], cfg["max_range"])
            assert np.array_equal(t.obs.visible_mask[k], expected)


def test_s7_range_error_is_biased_only_on_nlos():
    cfg, trajs = _trajs("S7")
    err = np.concatenate([
        np.stack([t.obs.z[k, :, 0] - measurement_model(t.x_true[k], t.obs.landmarks)[:, 0]
                  for k in range(t.obs.T)]) for t in trajs])
    vis = np.concatenate([t.obs.visible_mask for t in trajs])
    nlos = np.concatenate([t.nlos_mask for t in trajs])
    assert nlos.any() and np.all(vis[nlos])
    assert err[nlos].mean() == pytest.approx(np.mean(cfg["nlos"]["bias_range"]), abs=0.05)
    assert err[vis & ~nlos].mean() == pytest.approx(0.0, abs=0.01)


@pytest.mark.parametrize("name", ["S6", "S7"])
def test_scenario_files_follow_format(tmp_path, name):
    sizes = {"train": 4, "val": 2, "test": 2}
    for path in generate_scenario(next(CONFIG_DIR.glob(f"{name}_*.yaml")), tmp_path, sizes=sizes):
        load_split_arrays(path)
