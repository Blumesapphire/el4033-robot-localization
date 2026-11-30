"""System models shared by the simulator, EKF/UKF, KalmanNet and PCRLB.

Owner: everyone (kickoff). FROZEN: announce changes in the group before editing.

State      x = [px, py, theta]            (m, m, rad)
Control    u = [v, omega]                 (m/s, rad/s)  from wheel encoders
Landmark   l_i = [lx_i, ly_i]             known position
Measurement z_i = [range_i, bearing_i]    (m, rad), bearing relative to robot heading

Time convention (used everywhere in this repo):
    x[0]           initial state
    x[k] = f(x[k-1], u[k], dt)   for k >= 1      (u[k] drives the step k-1 -> k, u[0] = 0)
    z[k] = h(x[k])                               (measurement of the state at step k)
    x_hat[k]       estimate of x[k] using z[0..k] and u[1..k]
"""
from __future__ import annotations

import numpy as np

STATE_DIM = 3
CONTROL_DIM = 2
MEAS_DIM = 2  # per landmark: range, bearing


def wrap_angle(a):
    """Wrap angle(s) to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


# ---------------------------------------------------------------- kinematics
def wheel_to_unicycle(omega_l, omega_r, wheel_radius, wheelbase):
    """Differential-drive wheel speeds (rad/s) -> (v, omega).

    Used for scenario S3: the simulator uses the TRUE radius/wheelbase, while the
    control given to the estimator is computed with the NOMINAL (wrong) values.
    """
    v = wheel_radius * (omega_r + omega_l) / 2.0
    w = wheel_radius * (omega_r - omega_l) / wheelbase
    return v, w


def motion_model(x, u, dt):
    """Unicycle model x_k = f(x_{k-1}, u_k)."""
    px, py, th = x
    v, w = u
    return np.array([
        px + dt * v * np.cos(th),
        py + dt * v * np.sin(th),
        wrap_angle(th + dt * w),
    ])


def motion_jacobian_x(x, u, dt):
    """F = df/dx (3x3)."""
    th = x[2]
    v = u[0]
    return np.array([
        [1.0, 0.0, -dt * v * np.sin(th)],
        [0.0, 1.0, dt * v * np.cos(th)],
        [0.0, 0.0, 1.0],
    ])


def motion_jacobian_u(x, u, dt):
    """G = df/du (3x2). Process noise from encoder noise: Q_x = G @ diag(sv^2, sw^2) @ G.T"""
    th = x[2]
    return np.array([
        [dt * np.cos(th), 0.0],
        [dt * np.sin(th), 0.0],
        [0.0, dt],
    ])


# --------------------------------------------------------------- measurement
def measurement_model(x, landmarks):
    """Range-bearing to ALL landmarks. Returns (m, 2).

    Visibility (occlusion) is handled outside via visible_mask; this function is
    the ideal noiseless model h(x).
    """
    landmarks = np.asarray(landmarks, dtype=float)
    dx = landmarks[:, 0] - x[0]
    dy = landmarks[:, 1] - x[1]
    rng = np.hypot(dx, dy)
    brg = wrap_angle(np.arctan2(dy, dx) - x[2])
    return np.stack([rng, brg], axis=-1)


def measurement_jacobian(x, landmarks):
    """H_i = dh_i/dx for every landmark. Returns (m, 2, 3)."""
    landmarks = np.asarray(landmarks, dtype=float)
    dx = landmarks[:, 0] - x[0]
    dy = landmarks[:, 1] - x[1]
    q = dx ** 2 + dy ** 2
    r = np.sqrt(q)
    m = landmarks.shape[0]
    H = np.zeros((m, MEAS_DIM, STATE_DIM))
    H[:, 0, 0] = -dx / r
    H[:, 0, 1] = -dy / r
    H[:, 1, 0] = dy / q
    H[:, 1, 1] = -dx / q
    H[:, 1, 2] = -1.0
    return H


def innovation(z, z_hat):
    """z - z_hat with the bearing component wrapped. Works on (..., 2)."""
    nu = np.asarray(z, dtype=float) - np.asarray(z_hat, dtype=float)
    nu[..., 1] = wrap_angle(nu[..., 1])
    return nu


def state_error(x_hat, x_true):
    """x_hat - x_true with the heading wrapped. Works on (..., 3)."""
    e = np.asarray(x_hat, dtype=float) - np.asarray(x_true, dtype=float)
    e[..., 2] = wrap_angle(e[..., 2])
    return e
