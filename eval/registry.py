"""Name -> estimator factory. Imports are lazy so a missing module (or missing torch)
does not break the others. Owner: D (each owner adds their own entry)."""
from __future__ import annotations

from importlib import import_module

REGISTRY = {
    "dead_reckoning": ("common.dead_reckoning", "DeadReckoning"),
    "ekf": ("classical.ekf", "EKF"),
    "ukf": ("classical.ukf", "UKF"),
    "ekf_gate": ("classical.ekf", "EKFGate"),
    "ukf_gate": ("classical.ukf", "UKFGate"),
    "ekf_tuned": ("classical.ekf", "EKFTuned"),
    "kalmannet": ("kalmannet.model", "KalmanNetEstimator"),
    "lstm": ("baselines.lstm", "LSTMEstimator"),
}


def make(name: str, **kwargs):
    module, cls = REGISTRY[name]
    return getattr(import_module(module), cls)(**kwargs)
