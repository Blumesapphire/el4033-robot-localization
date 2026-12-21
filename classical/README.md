# classical/ — EKF, UKF and variants (owner: B)

| Registry name | Class | Noise the filter assumes | Purpose |
|---|---|---|---|
| `ekf` | `EKF` | nominal, from `obs.meta` (wrong in S1 by design) | formula-based gain |
| `ukf` | `UKF` | nominal | second classical baseline, no Jacobians |
| `ekf_gate` | `EKFGate` | nominal + chi-square gate (99%) | outliers (S2), NLOS (S7) without NLOS labels |
| `ukf_gate` | `UKFGate` | nominal + chi-square gate (99%) | same, for the UKF |
| `ekf_tuned` | `EKFTuned` | identified from the training split (`tuned/<S>.json`) | classical filter given the same data as KalmanNet |

All return `EstimatorOutput(x_hat, P, info)`; `info` holds `nis`, `nis_dof`, `n_visible`,
`n_rejected` per step. NEES/NIS bounds: `classical/consistency.py`.

## EKF-tuned

```bash
python -m sim.generate --all --seed 0                  # data/S0 ... data/S7
for S in S0 S1 S2 S3 S4 S6 S7; do python -m classical.tune --data data/$S; done
python -m eval.run_experiment --data data/S1/test.npz --estimators ekf ekf_tuned
```

`tune` identifies sigma_v, sigma_w (from x_true and u) and sigma_r, sigma_b (from x_true and z)
on `train.npz`, scales them on `val.npz` and writes `classical/tuned/<S>.json`. These small
files are committed (`results/` is git-ignored). S5 is test-only and uses `S0.json`.
Without a JSON, `ekf_tuned` raises NotImplementedError and `eval/` lists it as skipped.

## Design choices

- Time convention of `common/models.py`: step k >= 1 predicts with `u[k]`; step 0 corrects
  `(x0_guess, P0)` with `z[0]`.
- `Q_k = G Qu G^T + 1e-8 I`: G has rank 2, and the EKF stability result (Reif et al., 1999)
  needs Q positive definite.
- Joseph-form covariance update; every `S^-1` is applied by a linear solve.
- UKF default `alpha = 1, beta = 2, kappa = 0` (central mean weight 0 instead of about -1e6
  with `alpha = 1e-3`); angles averaged relative to the central sigma point.
- Gate: landmark i is dropped if `nu_i^T S_ii^-1 nu_i > chi2_2(0.99) = 9.21`.

Tests: `pytest tests/test_classical.py`.
