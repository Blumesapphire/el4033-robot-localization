"""Posterior Cramer-Rao Lower Bound. Owner: D.

Reference: Tichavsky, Muravchik, Nehorai, "Posterior Cramer-Rao bounds for discrete-time
nonlinear filtering", IEEE Trans. Signal Processing, 1998.

Needs only common.models (f, h, Jacobians) and the TRUE noise of the scenario, so it can
be developed from day 1, independent of the estimators. Expectations over the true
trajectory are approximated by Monte Carlo over the test set.

With occlusion: only visible landmarks contribute information at step k.
"""


def pcrlb(*args, **kwargs):
    raise NotImplementedError("TODO (D)")
