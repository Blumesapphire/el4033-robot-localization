# Role C — mask-aware KalmanNet

## Interface and design

Implemented against the **actual** repository interface, not the older
`run(u,z,visible_mask)` proposal:

    KalmanNetEstimator(checkpoint="checkpoints/kalmannet_S0_seed0.pt")
    estimator.run(obs: Observation) -> EstimatorOutput(x_hat=(T,3), P=None)

The model is a KalmanNet-inspired adaptation of Revach et al. (IEEE TSP, 2022,
doi:10.1109/TSP.2022.3158588), not a byte-for-byte implementation of the
paper. Shared landmark encoding, masked mean pooling, a GRU, and a shared
gain head handle map sizes 2 (S4), 5 (S5), and 6 (other scenarios) without
padding or retraining for map size alone. The map is supplied at inference.
NLOS labels are forbidden inputs. NaNs are handled before arithmetic.
Revised checkpoints correct the supplied noisy initial prior at k=0 using
z[0] and its visibility mask. No motion is applied at k=0, and the previous
observation mask, previous correction and state evolution are initialized to
zero. Subsequent predictions use u[k]. New training records
`update_at_zero=True` in the checkpoint configuration and training log.
Older checkpoints lacking this flag retain the original k=1 rollout;
retrain the model for a fair comparison with EKF/UKF. Initial posterior
correction and the loss both include k=0 for the revised model.

## Reproduce from the repository root

Python 3.10+ and install requirements:

```sh
pip install -r requirements.txt
python -m pytest
python -m sim.generate --all --small --seed 0
python -m kalmannet.train --data data/S0 --seed 0 --epochs 4 --out checkpoints/kalmannet_S0_seed0.pt
python -m eval.run_experiment --data data/S0/test.npz --estimators dead_reckoning kalmannet
```

Use a custom checkpoint in D's pipeline:

```python
from eval.registry import make
from common.interfaces import load_split
estimator = make("kalmannet", checkpoint="checkpoints/kalmannet_S0_seed0.pt")
trajectory = load_split("data/S0/test.npz")[0]
result = estimator.run(trajectory.obs)
```

The current registry is already wired; the evaluator CLI calls a factory
with no kwargs. Set the `KALMANNET_CHECKPOINT` environment variable to change
the checkpoint (PowerShell: `$env:KALMANNET_CHECKPOINT = "path/to/model.pt"`).
If no model exists, the estimator is skipped rather than returning an
untrained estimate. In CPU mode the estimator sets PyTorch's process-wide
thread count to one by default, to avoid excess overhead for tiny recurrent
operations; pass `threads=None` to retain the existing setting. NEES is unavailable because P=None.

## Final experiment plan

Replace the small data with full splits. The simulator gives 1000/200/200
independent trajectories for train/val/test in each trainable scenario;
S5 is test-only (different map and path style).

```sh
python -m sim.generate --all --seed 0
python -m kalmannet.experiments --seeds 0 1 2 3 4 --epochs 30 --out results/kalmannet
```

If desired, tune the learning rate on validation data only:

```sh
python -m kalmannet.experiments --scenarios S7 --seeds 0 1 2 3 4 --tune-lr 0.0003 0.001 0.003 --epochs 30 --out results/knet_tuned_S7 --checkpoint-dir checkpoints/tuned
```

Use the chosen setting(s) before inspecting the final test results.
Training per scenario is an in-distribution protocol (S5 always transfers
the S0 model). It does **not** establish zero-shot robustness. For the
stricter shared-training protocol:

```sh
python -m kalmannet.experiments --train-on-s0 --seeds 0 1 2 3 4 --out results/knet_zero_shot --checkpoint-dir checkpoints/zero_shot
```

For learning curves (performance vs amount of training data, not vs epoch):

```sh
python -m kalmannet.experiments --scenarios S0 S7 --seeds 0 1 2 3 4 --sizes 50 100 250 500 1000 --epochs 30 --out results/knet_curve --checkpoint-dir checkpoints/curve
```

On a limited CPU budget start with one scenario and increase epochs once
the validation loss decreases. Use `--device cuda` if CUDA is available.
Do not describe a small pilot as the planned full test. Store experiment
checkpoints/results outside git according to CONTRIBUTING.md.

Outputs: checkpoint .pt (best validation epoch), .csv (per-epoch losses),
.json (training metadata/duration); experiment per_trajectory.csv,
per_seed.csv, aggregate.csv, tuning.csv (if tuning), and learning curve
PNGs (if sizes provided). Position and heading metric means are averaged
over per-trajectory RMSEs, then across independent model seeds; trajectory
spread and sample standard deviation across seeds are explicitly separate.
Runtime is measured with individually processed test trajectories and includes
CPU/array conversion in run(); report device and avoid comparing GPU against CPU
numbers as though the hardware were identical.

The tests cover wrapped angles, exact dead reckoning when all measurements
are missing, zero masked gain, finite gradients with NaNs, permutation
invariance, 2/5/7-landmark shape support, and estimator integration.

## Faster metrics and intermediate experiment

For large test sets, add `--eval-batch-size 32 --runtime-samples 10`. Position and heading metrics still use every test trajectory, but timing is separately measured for the first ten individual trajectories. Concurrent runs can distort timing; rebenchmark sequentially on the same device as EKF/UKF before drawing runtime conclusions.

The intermediate experiment uses 100/20/100 trajectory splits, seed 0, 200 steps each. To reproduce those splits without touching existing data:

```python
from sim.generate import generate_scenario, CONFIG_DIR
for config in sorted(CONFIG_DIR.glob('S*.yaml')):
    generate_scenario(config, out_root='data/medium', seed=0,
                      sizes={'train': 100, 'val': 20, 'test': 100})
```

```sh
python -m kalmannet.experiments --data-root data/medium --seeds 0 1 2 3 4 --epochs 5 --batch-size 32 --eval-batch-size 32 --runtime-samples 10 --out results/medium --checkpoint-dir checkpoints/medium
python -m kalmannet.experiments --data-root data/medium --scenarios S0 S5 S7 --seeds 0 1 2 3 4 --sizes 25 100 --epochs 5 --batch-size 32 --eval-batch-size 32 --runtime-samples 10 --out results/medium_curve --checkpoint-dir checkpoints/medium_curve
```

## Example trajectory visualization

Run from the repository root after generating the test splits and obtaining
the trained checkpoints. The script uses a held-out trajectory (index 0 by
default), the supplied initial pose, and the same measurements for both
estimators. It saves PNGs directly to `report/figures/`.

```sh
python -m kalmannet.plot_example --scenario S0
python -m kalmannet.plot_example --scenario S7
```

By default it prefers `data/full/<scenario>/test.npz` and the full-training
checkpoints in `checkpoints/final1000/` or `checkpoints/learning_curve_final/`.
S5 uses the S0 checkpoint. Set paths explicitly for a different experiment.
For example, to use a previously trained model with another test trajectory:

```sh
python -m kalmannet.plot_example --scenario S7 --data data/full/S7/test.npz --checkpoint checkpoints/learning_curve_final/kalmannet_S7_n1000_seed0.pt --trajectory 2 --show
```

Use `--seed` to select another checkpoint seed, `--output` to save to a
different PNG (otherwise an existing scenario PNG is replaced), and
`--show` to open an interactive window. The reported RMSE is for the selected
trajectory only; use the Monte Carlo evaluation for aggregate metrics.
