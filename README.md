# Mobile Robot Localization under Landmark Occlusion and NLOS Measurements: EKF vs. KalmanNet

EL4033 Robotics (2026-2027/I), Institut Teknologi Bandung.

We estimate the pose $(x, y, \theta)$ of a differential-drive robot from wheel odometry and
range-bearing measurements to known landmarks, in an indoor environment where obstacles
**occlude** landmarks and cause **non-line-of-sight (NLOS)** range errors. We compare:

| Approach | Method | Gain $K_k$ |
|---|---|---|
| Classical | EKF, UKF, EKF-gate (chi-square gating), EKF-tuned ($Q$, $R$ fitted on training data) | computed from the model, $Q$, $R$, $P$ |
| Deep learning | KalmanNet | output of a recurrent neural network trained on data |

Research question: *under which conditions does a learned Kalman gain outperform the model-based one, and at what cost?*

**Main result.** KalmanNet beats the plain EKF only under model mismatch (S1, S2, S3, S7). With the
right model the EKF reaches the posterior Cramér–Rao lower bound, and EKF-gate or EKF-tuned beats
KalmanNet in every scenario at a quarter or less of its runtime per step. Full numbers:
[`results/table3.tex`](results/table3.tex) and [`results/summary.csv`](results/summary.csv).

- Video: https://youtu.be/uQHkTCyJ3Q8
- Figures used in the report: [`report/figures/`](report/figures/)

---

## Setup

Python 3.10+.

```bash
git clone https://github.com/Blumesapphire/el4033-robot-localization.git
cd el4033-robot-localization
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                                                 # all tests must pass
```

PyTorch is only needed for `kalmannet/`. For a GPU build see https://pytorch.org.

## Quick start

```bash
# 1. data
python -m sim.generate --all --seed 0      # or quick: add --small (20/5/5 trajectories)

# 2. evaluate every available estimator
python -m eval.run_experiment --data data/S0/test.npz
```

Estimators that are not implemented yet are listed as `skipped`.

## Reproducing the results

The final experiment uses 1000/200/200 trajectories (train/val/test) per scenario, generated with seed 0.
S5 is test only and is evaluated with the S0 models. Every step writes into the folders listed below,
which are committed, so steps 2 and 3 can be skipped.

```bash
# 1. data (a few minutes)
python -m sim.generate --all --seed 0 --out-root data/full

# 2. KalmanNet: 7 training scenarios x 5 seeds, 5 epochs each (about 2 min per model on a laptop CPU)
python -m kalmannet.experiments --data-root data/full --seeds 0 1 2 3 4 --epochs 5 --batch-size 32 --eval-batch-size 32 --runtime-samples 10 --out results/k0_final --checkpoint-dir checkpoints/k0_final
python -m kalmannet.experiments --data-root data/full --scenarios S0 S5 S7 --seeds 0 1 2 3 4 --sizes 100 500 --epochs 5 --batch-size 32 --eval-batch-size 32 --runtime-samples 10 --out results/k0_curve --checkpoint-dir checkpoints/k0_curve

# 3. EKF-tuned: noise identification on train/val (one call per scenario; S5 uses S0)
python -m classical.tune --data data/full/S1

# 4. every estimator on the same test sets: summary.csv, table3.tex, per-step errors
python -m eval.run_experiment --data-root data/full --seeds 0 1 2 3 4 --ckpt "kalmannet=checkpoints/k0_final/kalmannet_{train}_seed{seed}.pt" --out results

# 5. runtime on one machine, NEES/runtime table, mismatch sweep, figures
python -m eval.timing --data-root data/full --ckpt "kalmannet=checkpoints/k0_final/kalmannet_{train}_seed{seed}.pt"
python -m eval.tables
python -m eval.sweep
python -m eval.plots all
```

| Folder | Content |
|---|---|
| `results/summary.csv`, `results/table3.tex` | position and heading RMSE, NEES, runtime and PCRLB for every estimator and scenario (Table III) |
| `results/table_nees_runtime.tex`, `results/runtime.csv`, `results/runtime_machine.txt` | consistency and runtime table, with the machine the runtime was measured on |
| `results/sweep/` | RMSE against the mismatch level for S1, S2 and S3 (Fig. 2) |
| `results/k0_final/`, `checkpoints/k0_final/` | final KalmanNet models (one per scenario and seed) and their test metrics |
| `results/k0_curve/`, `checkpoints/k0_curve/` | learning curve on 100, 500 and 1000 trajectories (the 1000 points reuse `k0_final`) (Fig. 4) |
| `classical/tuned/` | noise parameters of EKF-tuned |
| `results/final1000_complete/`, `checkpoints/final1000*/` | superseded KalmanNet runs from before the update at k = 0 was added; not used in the report |

KalmanNet was trained for 5 epochs; its validation loss was still decreasing slightly at the last epoch,
so its errors are a conservative estimate.

## Repository structure

```
common/       shared models f, h, Jacobians, data format, mock data, dead reckoning   (FROZEN)
sim/          simulator, obstacles, occlusion, NLOS, dataset generation                (A1, A2)
configs/      scenario definitions S0-S7                                               (A1, A2)
classical/    EKF, UKF, EKF-gate, EKF-tuned                                            (B)
kalmannet/    KalmanNet model, training and experiments                                (C)
eval/         experiment runner, metrics, PCRLB, timing, sweep, tables, plots          (D)
results/      final results used in the report                                         (C, D)
checkpoints/  trained KalmanNet models                                                 (C)
baselines/    LSTM baseline stub, not used in the report
report/       figures and LaTeX skeleton
tests/        unit tests for every module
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

| Role | Member | NIM | Module |
|---|---|---|---|
| A1 | Muhammad Faiz Naufal | 13223002 | Simulator core: trajectories, motion and measurement models, scenarios |
| A2 | Fajar Asyraf R | 13223027 | Obstacles, occlusion, NLOS and collision-free paths |
| B | Irfan Imanudin | 13223043 | EKF, UKF, EKF-gate, EKF-tuned |
| C | Afif Zalfaa Pavian Hidayat | 13223007 | KalmanNet |
| D | Rafi Ahmad Fabiannaufal | 13223008 | Evaluation, PCRLB, results and figures |

Team workflow: [CONTRIBUTING.md](CONTRIBUTING.md). The use of generative AI is declared in the report.
