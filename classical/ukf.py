"""Unscented Kalman Filter (scaled sigma points, additive noise). Owner: B.

Sigma points (n = 3): X_0 = x, X_+-j = x +- [sqrt((n + lambda) P)]_j, lambda = alpha^2 (n + kappa) - n.
Weights: Wm_0 = lambda/(n+lambda), Wc_0 = Wm_0 + (1 - alpha^2 + beta), Wm_j = Wc_j = 1/(2(n+lambda)).

Defaults alpha = 1, beta = 2, kappa = 0 give Wm_0 = 0, Wc_0 = 2, Wm_j = 1/6. The stub's
alpha = 1e-3 gives Wm_0 ~ -1e6, which magnifies round-off; it is still accepted.

Angles (heading, bearings) are averaged relative to the central sigma point,
    mean = ref + sum_j Wm_j wrap(theta_j - ref),
which stays correct with negative weights and when points lie on both sides of +-pi.
Every angular residual is wrapped. Process noise G Qu G^T + eps*I is added after the
transform, as in the EKF. UKFGate adds the same chi-square gate as EKFGate.
"""
from __future__ import annotations

import numpy as np

from common.models import measurement_model, motion_model, wrap_angle

from .base import KalmanBase


def _safe_cholesky(A):
    try:
        return np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(0.5 * (A + A.T))
        return np.linalg.cholesky((V * np.clip(w, 1e-12, None)) @ V.T)


class UKF(KalmanBase):
    name = "ukf"

    def __init__(self, alpha: float = 1.0, beta: float = 2.0, kappa: float = 0.0,
                 noise_override: dict | None = None, gate_prob: float | None = None,
                 q_eps: float = 1e-8):
        super().__init__(noise_override=noise_override, gate_prob=gate_prob, q_eps=q_eps)
        self.alpha, self.beta, self.kappa = alpha, beta, kappa
        n = 3
        lam = alpha ** 2 * (n + kappa) - n
        self.c = n + lam
        self.Wm = np.full(2 * n + 1, 1.0 / (2.0 * self.c))
        self.Wc = self.Wm.copy()
        self.Wm[0] = lam / self.c
        self.Wc[0] = lam / self.c + (1.0 - alpha ** 2 + beta)

    def _sigma(self, x, P):
        L = _safe_cholesky(self.c * P)
        X = np.vstack([x, x + L.T, x - L.T])       # rows of L.T are the columns of L
        X[:, 2] = wrap_angle(X[:, 2])
        return X

    def _angle_mean(self, A):
        ref = A[0]
        return wrap_angle(ref + self.Wm @ wrap_angle(A - ref))

    def _predict(self, x, P, u):
        X = self._sigma(x, P)
        Y = np.array([motion_model(Xi, u, self.dt) for Xi in X])
        xm = self.Wm @ Y
        xm[2] = self._angle_mean(Y[:, 2])
        D = Y - xm
        D[:, 2] = wrap_angle(D[:, 2])
        P = (self.Wc[:, None] * D).T @ D + self._process_cov(x, u)
        return xm, self._sym(P)

    def _update(self, x, P, z_vis, L, k):
        v = len(L)
        X = self._sigma(x, P)
        Z = np.array([measurement_model(Xi, L).reshape(-1) for Xi in X])   # (2n+1, 2v)
        zm = self.Wm @ Z
        zm[1::2] = self._angle_mean(Z[:, 1::2])
        DZ = Z - zm
        DZ[:, 1::2] = wrap_angle(DZ[:, 1::2])
        DX = X - x
        DX[:, 2] = wrap_angle(DX[:, 2])

        S = (self.Wc[:, None] * DZ).T @ DZ + np.kron(np.eye(v), self.R1)
        Pxz = (self.Wc[:, None] * DX).T @ DZ
        nu = z_vis - zm
        nu[1::2] = wrap_angle(nu[1::2])

        rejected = 0
        if self.gate is not None:
            keep = self._gate_mask(nu, S)
            rejected = int((~keep).sum())
            if not keep.any():
                return x, P, None, None, rejected
            rows = np.repeat(keep, 2)
            S, Pxz, nu = S[np.ix_(rows, rows)], Pxz[:, rows], nu[rows]

        K = np.linalg.solve(S, Pxz.T).T            # = Pxz S^-1
        x = x + K @ nu
        x[2] = wrap_angle(x[2])
        P = P - K @ S @ K.T
        return x, self._sym(P), nu, S, rejected


class UKFGate(UKF):
    name = "ukf_gate"

    def __init__(self, alpha: float = 1.0, beta: float = 2.0, kappa: float = 0.0,
                 noise_override: dict | None = None, gate_prob: float = 0.99, q_eps: float = 1e-8):
        super().__init__(alpha, beta, kappa, noise_override=noise_override,
                         gate_prob=gate_prob, q_eps=q_eps)
