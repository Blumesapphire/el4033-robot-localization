"""Data format and estimator interface. Owner: everyone (kickoff). FROZEN.

Dataset layout
--------------
A dataset split is ONE .npz file, e.g. data/S0/train.npz, with a leading batch
dimension N (all trajectories in a split have the same length T and landmark count m):

    x_true        (N, T, 3)   ground-truth state (estimators must NOT see this)
    u             (N, T, 2)   measured control [v, omega]; u[:, 0] = 0
    z             (N, T, m, 2) measured [range, bearing]; value is NaN where not visible
    visible_mask  (N, T, m)   bool, landmark i measured at step k
    nlos_mask     (N, T, m)   bool, measurement corrupted by NLOS (diagnostics only)
    x0_guess      (N, 3)      initial estimate given to the estimator
    P0            (3, 3)      initial covariance given to the estimator
    landmarks     (m, 2)      landmark positions (same for the whole split)
    dt            ()          time step (s)
    meta          ()          JSON string: scenario name + NOMINAL noise the filter may use

Estimators receive an `Observation` (everything except x_true) and return an
`EstimatorOutput`. The evaluation pipeline (eval/) treats every estimator the same.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Observation:
    """What an estimator is allowed to see for ONE trajectory."""
    u: np.ndarray             # (T, 2)
    z: np.ndarray             # (T, m, 2), NaN where not visible
    visible_mask: np.ndarray  # (T, m) bool
    x0_guess: np.ndarray      # (3,)
    P0: np.ndarray            # (3, 3)
    landmarks: np.ndarray     # (m, 2)
    dt: float
    meta: dict = field(default_factory=dict)

    @property
    def T(self) -> int:
        return self.u.shape[0]


@dataclass
class Trajectory:
    obs: Observation
    x_true: np.ndarray        # (T, 3)
    nlos_mask: np.ndarray     # (T, m) bool


@dataclass
class EstimatorOutput:
    x_hat: np.ndarray                  # (T, 3)
    P: np.ndarray | None = None        # (T, 3, 3) if the method provides a covariance (EKF/UKF); None otherwise
    info: dict = field(default_factory=dict)  # anything extra (e.g. learned gains for analysis)


class Estimator:
    """Base class. Every method (EKF, UKF, KalmanNet, LSTM, ...) subclasses this."""
    name: str = "base"

    def run(self, obs: Observation) -> EstimatorOutput:
        raise NotImplementedError


# ------------------------------------------------------------------ file I/O
_KEYS = ("x_true", "u", "z", "visible_mask", "nlos_mask", "x0_guess")


def save_split(path, trajectories: list[Trajectory]):
    """Save a list of trajectories (same T, same landmarks) as one split file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    o0 = trajectories[0].obs
    np.savez_compressed(
        path,
        x_true=np.stack([t.x_true for t in trajectories]),
        u=np.stack([t.obs.u for t in trajectories]),
        z=np.stack([t.obs.z for t in trajectories]),
        visible_mask=np.stack([t.obs.visible_mask for t in trajectories]),
        nlos_mask=np.stack([t.nlos_mask for t in trajectories]),
        x0_guess=np.stack([t.obs.x0_guess for t in trajectories]),
        P0=o0.P0,
        landmarks=o0.landmarks,
        dt=np.array(o0.dt),
        meta=np.array(json.dumps(o0.meta)),
    )


def load_split_arrays(path) -> dict:
    """Load a split as stacked arrays (convenient for batched training, e.g. KalmanNet/LSTM)."""
    with np.load(path, allow_pickle=False) as d:
        out = {k: d[k] for k in d.files}
    out["dt"] = float(out["dt"])
    out["meta"] = json.loads(str(out["meta"]))
    validate_arrays(out)
    return out


def load_split(path) -> list[Trajectory]:
    """Load a split as a list of Trajectory objects (convenient for per-trajectory filters)."""
    d = load_split_arrays(path)
    trajs = []
    for n in range(d["x_true"].shape[0]):
        obs = Observation(
            u=d["u"][n], z=d["z"][n], visible_mask=d["visible_mask"][n],
            x0_guess=d["x0_guess"][n], P0=d["P0"], landmarks=d["landmarks"],
            dt=d["dt"], meta=d["meta"],
        )
        trajs.append(Trajectory(obs=obs, x_true=d["x_true"][n], nlos_mask=d["nlos_mask"][n]))
    return trajs


def validate_arrays(d: dict):
    """Raise AssertionError if a split does not follow the format above."""
    N, T, _ = d["x_true"].shape
    m = d["landmarks"].shape[0]
    assert d["x_true"].shape == (N, T, 3), "x_true must be (N, T, 3)"
    assert d["u"].shape == (N, T, 2), "u must be (N, T, 2)"
    assert d["z"].shape == (N, T, m, 2), "z must be (N, T, m, 2)"
    assert d["visible_mask"].shape == (N, T, m) and d["visible_mask"].dtype == bool
    assert d["nlos_mask"].shape == (N, T, m) and d["nlos_mask"].dtype == bool
    assert d["x0_guess"].shape == (N, 3)
    assert d["P0"].shape == (3, 3)
    assert d["landmarks"].shape == (m, 2)
    vis = d["visible_mask"]
    assert np.all(np.isfinite(d["z"][vis])), "visible measurements must be finite"
    assert np.all(np.isnan(d["z"][~vis])), "invisible measurements must be NaN"
