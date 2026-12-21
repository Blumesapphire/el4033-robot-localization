"""World geometry: obstacles, occlusion, NLOS and collision checks. Owner: A2.

Obstacles (from the YAML configs) are dicts:
    {type: circle, center: [x, y], radius: r}
    {type: rect,   min: [x0, y0], max: [x1, y1]}      (axis-aligned)

Obstacles never move the robot. They (1) block the line of sight to landmarks and
(2) in S7 create reflected (NLOS) range measurements with a positive bias.
Collision checks are only used to pick trajectories that are already safe.
"""
from __future__ import annotations

import numpy as np


# ----------------------------------------------------------------- geometry
def segment_intersects_circle(p0, p1, center, radius) -> bool:
    """True if the closed segment p0->p1 touches the disc."""
    p0, p1, c = (np.asarray(a, dtype=float) for a in (p0, p1, center))
    d = p1 - p0
    dd = d @ d
    # parameter of the point on the segment closest to the centre
    t = 0.0 if dd == 0.0 else np.clip((c - p0) @ d / dd, 0.0, 1.0)
    e = p0 + t * d - c
    return bool(e @ e <= radius ** 2)


def segment_intersects_rect(p0, p1, rect_min, rect_max) -> bool:
    """True if the closed segment p0->p1 touches the axis-aligned box (slab method)."""
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    d = p1 - p0
    t_in, t_out = 0.0, 1.0
    for i in range(2):
        if d[i] == 0.0:
            if not rect_min[i] <= p0[i] <= rect_max[i]:
                return False
            continue
        a, b = sorted(((rect_min[i] - p0[i]) / d[i], (rect_max[i] - p0[i]) / d[i]))
        t_in, t_out = max(t_in, a), min(t_out, b)
        if t_in > t_out:
            return False
    return True


def segment_hits(p0, p1, obstacles, margin=0.0) -> bool:
    """True if the segment touches any obstacle grown by `margin`.

    Rectangles grow as boxes, which is slightly conservative at the corners.
    """
    for ob in obstacles:
        if ob["type"] == "circle":
            if segment_intersects_circle(p0, p1, ob["center"], ob["radius"] + margin):
                return True
        elif ob["type"] == "rect":
            lo = np.asarray(ob["min"], dtype=float) - margin
            hi = np.asarray(ob["max"], dtype=float) + margin
            if segment_intersects_rect(p0, p1, lo, hi):
                return True
        else:
            raise ValueError(f"unknown obstacle type: {ob['type']}")
    return False


# ------------------------------------------------------------------ sensing
def occluded_landmarks(x, landmarks, obstacles) -> np.ndarray:
    """Bool mask (m,): the line of sight robot -> landmark is blocked."""
    p = np.asarray(x, dtype=float)[:2]
    return np.array([segment_hits(p, l, obstacles) for l in np.asarray(landmarks, dtype=float)], dtype=bool)


def within_range(x, landmarks, max_range=None) -> np.ndarray:
    """Bool mask (m,): landmark is inside the sensor range."""
    d = np.asarray(landmarks, dtype=float) - np.asarray(x, dtype=float)[:2]
    if max_range is None:
        return np.ones(len(d), dtype=bool)
    return np.hypot(d[:, 0], d[:, 1]) <= max_range


def visible_landmarks(x, landmarks, obstacles, max_range=None) -> np.ndarray:
    """Bool mask (m,) of landmarks in range AND with line of sight from pose x."""
    return within_range(x, landmarks, max_range) & ~occluded_landmarks(x, landmarks, obstacles)


def nlos_bias(blocked, prob_reflected, bias_range, rng):
    """Which blocked landmarks are still measured via a reflection, and their bias.

    Every blocked landmark is, independently per step, received with probability
    `prob_reflected`; its range then gets a bias ~ U(bias_range) > 0.

    Returns (reflected (m,) bool, bias (m,) in metres, 0 where not reflected).
    """
    blocked = np.asarray(blocked, dtype=bool)
    reflected = blocked & (rng.random(blocked.shape) < prob_reflected)
    bias = np.where(reflected, rng.uniform(*bias_range, size=blocked.shape), 0.0)
    return reflected, bias


# --------------------------------------------------------------- collisions
def path_is_free(points, obstacles, margin=0.0) -> bool:
    """True if the polyline through `points` (K, 2) keeps `margin` from all obstacles."""
    pts = np.asarray(points, dtype=float)
    return not any(segment_hits(a, b, obstacles, margin) for a, b in zip(pts[:-1], pts[1:]))
