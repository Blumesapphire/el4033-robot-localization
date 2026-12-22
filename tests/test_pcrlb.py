"""Checks for the PCRLB (eval/pcrlb.py). Owner: D. Run: pytest tests/test_pcrlb.py"""
import copy

import numpy as np
import pytest

from common.interfaces import Observation, Trajectory
from common.models import measurement_model, motion_model, state_error, wrap_angle
from eval.pcrlb import (mixture_fisher_factor, noise_model_from_config, nlos_range_fisher, pcrlb,
                        pcrlb_matrices, scenario_config)
from sim.generate import load_config, make_trajectory, CONFIG_DIR

T_SHORT = 60


def small_set(name="S0_nominal", n=8, T=T_SHORT, seed=1):
    cfg = load_config(CONFIG_DIR / f"{name}.yaml")
    cfg["T"] = T
    rng = np.random.default_rng(seed)
    return [make_trajectory(cfg, rng) for _ in range(n)]


def with_visibility(trajs, mask_fn):
    """Copies of trajs whose visible_mask is changed by mask_fn(mask) (z kept consistent)."""
    out = []
    for t in trajs:
        vis = mask_fn(t.obs.visible_mask.copy())
        z = np.where(vis[..., None], t.obs.z, np.nan)
        obs = copy.copy(t.obs)
        obs.visible_mask, obs.z = vis, z
        out.append(Trajectory(obs=obs, x_true=t.x_true, nlos_mask=t.nlos_mask & vis))
    return out


@pytest.fixture(scope="module")
def s0():
    return small_set()


def test_shape_positive_and_scenario_name_forms(s0):
    b = pcrlb(s0, scenario="S0_nominal")
    assert b.shape == (T_SHORT,)
    assert np.all(np.isfinite(b)) and np.all(b > 0)
    assert np.allclose(b, pcrlb(s0, scenario="S0"))          # short id works too
    assert np.allclose(b, pcrlb(s0))                         # default: scenario from meta
    # the first step cannot be worse than the prior alone
    assert b[0] <= np.sqrt(s0[0].obs.P0[0, 0] + s0[0].obs.P0[1, 1])


def test_fewer_landmarks_never_lower(s0):
    full = pcrlb(s0, "S0_nominal")
    half = pcrlb(with_visibility(s0, lambda v: v & (np.arange(v.shape[1]) < 3)), "S0_nominal")
    assert np.all(half >= full - 1e-12)
    assert half.mean() > full.mean() * 1.05


def test_bound_rises_during_blackout(s0):
    """Occlusion of every landmark for 20 steps: the bound grows during the blackout and
    falls again once the landmarks come back."""
    def blackout(v):
        v[20:40] = False
        return v
    b = pcrlb(with_visibility(s0, blackout), "S0_nominal")
    assert np.all(np.diff(b[20:40]) > 0)
    assert b[39] > 1.5 * b[19]
    assert b[45] < b[39]


def test_matches_ekf_covariance_on_noise_free_data(s0):
    """Degenerate case: noise-free u and z and x0_guess = x_true[0]. The EKF then sits on the
    true trajectory, so its covariance is the Kalman Riccati recursion linearised at the truth,
    which is exactly the per-trajectory PCRLB."""
    ekf_mod = pytest.importorskip("classical.ekf")
    t = s0[0]
    x, dt = t.x_true, t.obs.dt
    dp = x[1:, :2] - x[:-1, :2]
    u = np.zeros((len(x), 2))
    u[1:, 0] = (dp[:, 0] * np.cos(x[:-1, 2]) + dp[:, 1] * np.sin(x[:-1, 2])) / dt
    u[1:, 1] = wrap_angle(x[1:, 2] - x[:-1, 2]) / dt
    z = np.full(t.obs.z.shape, np.nan)
    for k in range(len(x)):
        zk = measurement_model(x[k], t.obs.landmarks)
        z[k, t.obs.visible_mask[k]] = zk[t.obs.visible_mask[k]]
    obs = Observation(u=u, z=z, visible_mask=t.obs.visible_mask, x0_guess=x[0].copy(), P0=t.obs.P0,
                      landmarks=t.obs.landmarks, dt=dt, meta=t.obs.meta)
    out = ekf_mod.EKF(q_eps=0.0).run(obs)
    assert np.allclose(out.x_hat[:, :2], x[:, :2], atol=1e-9)
    P = pcrlb_matrices([Trajectory(obs=obs, x_true=x, nlos_mask=t.nlos_mask)], "S0_nominal")[0]
    assert np.allclose(P, out.P, rtol=1e-6, atol=1e-12)


def test_motion_step_consistent_with_models(s0):
    """F read from the true displacement equals motion_jacobian_x at the true control."""
    from common.models import motion_jacobian_x
    from eval.pcrlb import _process
    t = s0[0]
    x = t.x_true
    dp = x[2, :2] - x[1, :2]
    v = (dp[0] * np.cos(x[1, 2]) + dp[1] * np.sin(x[1, 2])) / t.obs.dt
    w = wrap_angle(x[2, 2] - x[1, 2]) / t.obs.dt
    assert np.allclose(motion_model(x[1], (v, w), t.obs.dt), x[2], atol=1e-12)
    noise = noise_model_from_config(scenario_config("S0"))
    F, Q = _process(x[1:2], x[2:3], t.obs.dt, noise)
    assert np.allclose(F[0], motion_jacobian_x(x[1], (v, w), t.obs.dt), atol=1e-12)
    assert np.linalg.matrix_rank(Q[0]) == 2


def test_uses_true_noise_not_meta(s0):
    """S1 has the same TRUE noise as S0 (only the filter's nominal noise in meta differs)."""
    assert np.allclose(pcrlb(s0, "S1_wrong_cov"), pcrlb(s0, "S0_nominal"))
    wrong = copy.deepcopy(s0)
    for t in wrong:
        t.obs.meta = {**t.obs.meta, "sigma_r": 5.0, "sigma_v": 5.0}
    assert np.allclose(pcrlb(wrong, "S0_nominal"), pcrlb(s0, "S0_nominal"))


def test_s3_scales_encoder_noise():
    d = noise_model_from_config(scenario_config("S3"))["control_scale"]
    assert np.allclose(d, [0.053 / 0.05, 0.053 * 0.30 / (0.05 * 0.28)])
    assert np.allclose(noise_model_from_config(scenario_config("S0"))["control_scale"], 1.0)


def test_mixture_fisher_information():
    assert mixture_fisher_factor(0.0, 10.0) == 1.0
    assert np.isclose(mixture_fisher_factor(1.0, 10.0), 0.01, rtol=1e-4)
    c = mixture_fisher_factor(0.1, 10.0)
    # Fisher information is at least 1/variance and at most the mixture of the informations
    assert 1.0 / (0.9 + 0.1 * 100.0) < c < 0.9 * 1.0 + 0.1 * 0.01
    s2 = small_set("S2_heavy_tail", n=4)
    assert np.all(pcrlb(s2, "S2_heavy_tail") >= pcrlb(s2, "S0_nominal"))


def test_nlos_range_information():
    assert np.isclose(nlos_range_fisher(0.1, 0.3, 0.30001), 100.0, rtol=1e-3)  # no bias spread: Gaussian
    assert nlos_range_fisher(0.1, 0.3, 1.5) < 0.2 * 100.0
    s7 = small_set("S7_nlos", n=6, T=80)
    if any(t.nlos_mask.any() for t in s7):
        # reflections carry less information than LOS ranges would
        assert np.all(pcrlb(s7, "S7_nlos") >= pcrlb(s7, "S6_occlusion") - 1e-12)


def test_ekf_is_not_far_below_the_bound(s0):
    """Loose Monte Carlo check on simulated S0 data (8 trajectories): pooled EKF RMSE within
    -15 % / +30 % of the bound. The full check (200 trajectories) is in the report."""
    ekf_mod = pytest.importorskip("classical.ekf")
    ekf = ekf_mod.EKF()
    e2 = []
    for t in s0:
        e = state_error(ekf.run(t.obs).x_hat, t.x_true)
        e2.append(e[:, 0] ** 2 + e[:, 1] ** 2)
    ratio = np.sqrt(np.mean(e2) / np.mean(pcrlb(s0, "S0_nominal") ** 2))
    assert 0.85 < ratio < 1.3


def test_expected_method_runs(s0):
    b = pcrlb(s0, "S0_nominal", method="expected", q_eps=1e-6)
    assert b.shape == (T_SHORT,) and np.all(np.isfinite(b)) and np.all(b > 0)
    with pytest.raises(ValueError):
        pcrlb(s0, "S0_nominal", method="nope")
