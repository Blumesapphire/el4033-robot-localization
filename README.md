# Mobile Robot Localization under Landmark Occlusion and NLOS Measurements: EKF vs. KalmanNet

EL4033 Robotics (2026-2027/I), Institut Teknologi Bandung, Group `<number>`.

We estimate the pose $(x, y, \theta)$ of a differential-drive robot from wheel odometry and
range-bearing measurements to known landmarks, in an indoor environment where obstacles
**occlude** landmarks and cause **non-line-of-sight (NLOS)** range errors. We compare:

| Approach | Method | Gain $K_k$ |
|---|---|---|
| Classical | EKF, UKF | computed from the model, $Q$, $R$, $P$ |
| Deep learning | KalmanNet (+ end-to-end LSTM baseline) | output of a recurrent neural network trained on data |

Research question: *under which conditions does a learned Kalman gain outperform the model-based one, and at what cost?*

- Report: `report/` (IEEEtran, PDF in the release)
- Video: `<YouTube link>`

---

## Setup

Python 3.10+.

```bash
git clone https://github.com/<owner>/el4033-robot-localization.git
cd el4033-robot-localization
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                                                 # all tests must pass
```

PyTorch is only needed for `kalmannet/` and `baselines/`. For a GPU build see https://pytorch.org.

## Quick start

```bash
# 1. data
python -m sim.generate --all --seed 0      # or quick: add --small (20/5/5 trajectories)

# 2. evaluate every available estimator
python -m eval.run_experiment --data data/S0/test.npz
```

Estimators that are not implemented yet are listed as `skipped`.

## Reproducing the results

> To be completed at the code freeze (20 Dec).

```bash
python -m sim.generate --all --seed 0          # data/S0 ... data/S7
python -m kalmannet.train --data data/S0 --seed 0 --out checkpoints/kalmannet_S0_seed0.pt
python -m eval.run_experiment --data data/S0/test.npz
```

Trained checkpoints: `<link>` (large files are not stored in git).

## Repository structure

```
common/       shared models f, h, Jacobians, data format, mock data, dead reckoning   (FROZEN)
sim/          simulator, obstacles, occlusion, NLOS, dataset generation                (A)
configs/      scenario definitions S0-S7                                               (A)
classical/    EKF, UKF                                                                 (B)
kalmannet/    KalmanNet model and training                                             (C)
eval/         experiment runner, metrics, PCRLB, plots                                 (D)
baselines/    end-to-end LSTM baseline                                                 (E)
report/       LaTeX report, one file per section                                       (E + section owners)
tests/        format and model checks
```

## Scenarios

| ID | Condition |
|---|---|
| S0 | Nominal: Gaussian noise, known $Q/R$ |
| S1 | Wrong $Q/R$ given to the filter |
| S2 | Heavy-tailed measurement noise (outliers) |
| S3 | Wheel radius / wheelbase mismatch |
| S4 | Few landmarks + random dropout |
| S5 | Generalisation: unseen trajectories and landmark layout (test only) |
| S6 | Occlusion by obstacles |
| S7 | Occlusion + NLOS positive range bias |

The robot follows collision-free waypoints; obstacles only affect sensing (`sim/world.py`).
Occlusion is a 2-D line-of-sight test (segment vs. circle/box). In S7 each blocked, in-range landmark
is received via reflection with probability 0.5 (independent per step), with a range bias of
U(0.3, 1.5) m and an unchanged bearing. Such measurements have `visible_mask = True`; `nlos_mask`
is ground truth for diagnostics only and **estimators must not use it**.

## Interfaces (all modules)

**Data**: one `.npz` per split (`train/val/test`), see `common/interfaces.py`:
`x_true (N,T,3)`, `u (N,T,2)`, `z (N,T,m,2)` (NaN if not visible), `visible_mask (N,T,m)`,
`nlos_mask (N,T,m)`, `x0_guess (N,3)`, `P0`, `landmarks (m,2)`, `dt`, `meta`.

**Estimator**: subclass `common.interfaces.Estimator` and implement
`run(obs: Observation) -> EstimatorOutput(x_hat (T,3), P (T,3,3) or None)`.
Register it in `eval/registry.py`.

**Time convention**: `x[k] = f(x[k-1], u[k])`, `z[k] = h(x[k])`, `u[0] = 0`.

## Team

| Role | Member | Module |
|---|---|---|
| A | `<name, NIM>` | Simulator & environment |
| B | `<name, NIM>` | EKF / UKF |
| C | `<name, NIM>` | KalmanNet |
| D | `<name, NIM>` | Evaluation & PCRLB |
| E | `<name, NIM>` | SotA, LSTM baseline, integration |

Team workflow: [CONTRIBUTING.md](CONTRIBUTING.md). Generative-AI usage: [GENAI_LOG.md](GENAI_LOG.md).
