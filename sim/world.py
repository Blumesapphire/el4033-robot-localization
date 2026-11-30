"""World geometry: landmarks, obstacles, occlusion and NLOS. Owner: A.

TODO (A):
  - represent obstacles (circles and/or axis-aligned rectangles are enough)
  - is_occluded(): line of sight robot -> landmark blocked by any obstacle?
  - nlos_bias(): positive range bias for blocked-but-reflected measurements (S7)
  - waypoint paths that do NOT collide with obstacles (robot does not avoid actively)
"""
from __future__ import annotations

import numpy as np


def segment_intersects_circle(p0, p1, center, radius) -> bool:
    """True if the segment p0->p1 passes through the circle. TODO (A): implement + unit test."""
    raise NotImplementedError


def visible_landmarks(x, landmarks, obstacles, max_range=None) -> np.ndarray:
    """Bool mask (m,) of landmarks with line of sight from robot pose x. TODO (A)."""
    raise NotImplementedError
