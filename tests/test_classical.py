"""Checks for classical/ (EKF, UKF and variants). Owner: B. Run: pytest tests/test_classical.py"""
import json

import numpy as np
import pytest

from classical.consistency import anees_bounds, nees_summary, nis_summary
from classical.ekf import EKF, EKFGate, EKFTuned
from classical.tuning import identify_noise, tune_scales
from classical.ukf import UKF, UKFGate
from common.dead_reckoning import DeadReckoning
from common.interfaces import Observation
from common.mock_data import NOISE, make_trajectory
from common.models import state_error
from eval import metrics
from eval.registry import make


def _with(obs, **kw):
    d = dict(u=obs.u, z=obs.z, visible_mask=obs.visible_mask, x0_guess=obs.x0_guess, P0=obs.P0,
             landmarks=obs.landmarks, dt=obs.dt, meta=obs.meta)
    d.update(kw)
    return Observation(**d)


def _mc(est, n=40, seed=100, T=200, corrupt=None):
    rng = np.random.default_rng(seed)
    pos, ne, nis, dof = [], [], [], []
    for _ in range(n):
        tr = make_trajectory(rng, T=T)
        obs = corrupt(tr, rng) if corrupt else tr.obs
        out = est.run(obs)
        pos.append(metrics.position_rmse(out.x_hat, tr.x_true))
        ne.append(metrics.nees(out.x_hat, out.P, tr.x_true))
        nis.append(out.info["nis"])
        dof.append(out.info["nis_dof"])
    return np.array(pos), nees_summary(np.array(ne)), nis_summary(np.array(nis), np.array(dof))


@pytest.mark.parametrize("name", ["ekf", "ukf", "ekf_gate", "ukf_gate"])
def test_registry_and_output_format(name):
    tr = make_trajectory(np.random.default_rng(0), T=60)
    out = make(name).run(tr.obs)
    assert out.x_hat.shape == (60, 3) and np.all(np.isfinite(out.x_hat))
    assert out.P.shape == (60, 3, 3)
    assert np.all(np.linalg.eigvalsh(out.P) > 0)
    assert np.all(np.abs(out.x_hat[:, 2]) <= np.pi)
    for key in ("nis", "nis_dof", "n_visible", "n_rejected"):
        assert out.info[key].shape == (60,)


@pytest.mark.parametrize("cls", [EKF, UKF])
def test_time_convention_matches_dead_reckoning(cls):
    """With no landmark visible the filter must reproduce dead reckoning exactly,
    which checks x[k] = f(x[k-1], u[k]) and that x_hat[0] = x0_guess."""
    tr = make_trajectory(np.random.default_rng(1), T=80)
    T, m = tr.obs.visible_mask.shape
    obs = _with(tr.obs, z=np.full((T, m, 2), np.nan), visible_mask=np.zeros((T, m), dtype=bool))
    out = cls().run(obs)
    dr = DeadReckoning().run(obs).x_hat
    if cls is EKF:
        assert np.allclose(out.x_hat, dr, atol=1e-6)
    else:
        # the UKF mean through the nonlinear f carries second-order terms (E[cos th] < cos E[th]),
        # so only the heading, which f propagates linearly, matches exactly
        assert np.allclose(out.x_hat[:, 2], dr[:, 2], atol=1e-6)
        assert np.max(np.hypot(*(out.x_hat[:, :2] - dr[:, :2]).T)) < 0.05
    assert np.all(np.diff(np.trace(out.P, axis1=1, axis2=2)) > 0)


@pytest.mark.parametrize("cls", [EKF, UKF])
def test_nominal_consistency(cls):
    pos, ns, nis = _mc(cls())
    assert pos.mean() < 0.15
    assert 2.5 < ns["anees_mean"] < 3.6, ns["anees_mean"]
    assert 0.85 < nis["nis_norm_mean"] < 1.15, nis["nis_norm_mean"]


def test_anees_bounds_value():
    lo, hi = anees_bounds(100)
    assert abs(lo - 2.54) < 0.01 and abs(hi - 3.50) < 0.01


def _nlos(tr, rng, p=0.2):
    """Positive range bias U(0.3, 1.5) m on a random 20% of the measurements, as in S7."""
    z = tr.obs.z.copy()
    hit = tr.obs.visible_mask & (rng.random(tr.obs.visible_mask.shape) < p)
    z[..., 0] += hit * rng.uniform(0.3, 1.5, hit.shape)
    return _with(tr.obs, z=z)


def test_gate_reduces_nlos_error():
    plain, _, _ = _mc(EKF(), n=15, seed=7, corrupt=_nlos)
    gated, _, _ = _mc(EKFGate(), n=15, seed=7, corrupt=_nlos)
    assert gated.mean() < 0.7 * plain.mean(), (gated.mean(), plain.mean())


def test_ukf_gate_runs_under_nlos():
    pos, _, _ = _mc(UKFGate(), n=5, seed=8, corrupt=_nlos)
    assert np.all(np.isfinite(pos))


def test_identify_noise_recovers_mock_noise():
    rng = np.random.default_rng(3)
    ident = identify_noise([make_trajectory(rng) for _ in range(30)])
    for k, v in NOISE.items():
        assert abs(ident["noise_override"][k] / v - 1) < 0.1, (k, ident["noise_override"][k], v)


def test_tuning_keeps_consistent_scale_and_fixes_wrong_noise():
    rng = np.random.default_rng(4)
    val = [make_trajectory(rng) for _ in range(10)]
    best, _ = tune_scales(lambda nz: EKF(noise_override=nz), val, NOISE)
    assert 2.0 < best["val_anees"] < 4.0, best
    wrong = {"sigma_v": 0.5, "sigma_w": 0.3, "sigma_r": 0.01, "sigma_b": 0.002}
    pos_wrong, _, _ = _mc(EKF(noise_override=wrong), n=10, seed=4)
    pos_tuned, _, _ = _mc(EKF(noise_override=best["noise_override"]), n=10, seed=4)
    assert pos_tuned.mean() < pos_wrong.mean()


def test_ekf_tuned_reads_json_and_skips_without_it(tmp_path):
    tr = make_trajectory(np.random.default_rng(5), T=50)
    with pytest.raises(NotImplementedError):
        EKFTuned(tuned_dir=tmp_path).run(tr.obs)          # eval/ prints "skipped"
    (tmp_path / "mock.json").write_text(json.dumps({"noise_override": NOISE}))
    out = EKFTuned(tuned_dir=tmp_path).run(tr.obs)
    assert out.info["noise"] == NOISE


def test_heading_error_small_across_pi():
    rng = np.random.default_rng(9)
    for _ in range(5):
        tr = make_trajectory(rng, T=200)
        out = EKF().run(tr.obs)
        assert np.sqrt(np.mean(state_error(out.x_hat, tr.x_true)[:, 2] ** 2)) < np.deg2rad(5)
