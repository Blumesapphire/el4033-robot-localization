"""Plot one held-out trajectory with dead reckoning and a trained KalmanNet.

Run from the repository root with python -m kalmannet.plot_example.
The script performs inference only; it never trains or changes checkpoints.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from common.dead_reckoning import DeadReckoning
from common.interfaces import load_split


ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = tuple(f"S{i}" for i in range(8))


def first_existing(candidates: list[Path], label: str, option: str) -> Path:
    for path in candidates:
        if path.is_file():
            return path
    checked = "\n  ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"No {label} found. Paths checked:\n  {checked}\n"
        f"Specify the correct path with {option}."
    )


def resolve_data(scenario: str, data: Path | None) -> Path:
    if data is not None:
        return first_existing([data], "test split", "--data")
    return first_existing(
        [ROOT / "data" / "full" / scenario / "test.npz",
         ROOT / "data" / scenario / "test.npz"],
        "test split", "--data",
    )


def resolve_checkpoint(scenario: str, seed: int, checkpoint: Path | None) -> Path:
    if checkpoint is not None:
        return first_existing([checkpoint], "checkpoint", "--checkpoint")
    # S5 is held out for generalization: transfer the nominal S0 model.
    trained_on = "S0" if scenario == "S5" else scenario
    name = f"kalmannet_{trained_on}_seed{seed}.pt"
    curve_name = f"kalmannet_{trained_on}_n1000_seed{seed}.pt"
    base = ROOT / "checkpoints"
    return first_existing(
        [base / "final1000" / name,
         base / "learning_curve_final" / curve_name,
         base / "learning_curve_final" / name,
         base / "final1000_curve" / curve_name,
         base / name],
        "checkpoint", "--checkpoint",
    )


def plot_trajectory(tr, dead_reckoning: np.ndarray, kalmannet: np.ndarray,
                    output: Path, show: bool = False) -> tuple[float, float]:
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    obs, truth = tr.obs, tr.x_true
    time = np.arange(obs.T) * obs.dt
    error_dr = np.linalg.norm(dead_reckoning[:, :2] - truth[:, :2], axis=1)
    error_kn = np.linalg.norm(kalmannet[:, :2] - truth[:, :2], axis=1)

    fig, (ax_map, ax_err) = plt.subplots(
        1, 2, figsize=(11.6, 4.6), constrained_layout=True,
    )
    ax_map.plot(truth[:, 0], truth[:, 1], color="black", lw=1.8,
                label="Ground Truth")
    ax_map.plot(dead_reckoning[:, 0], dead_reckoning[:, 1], "--",
                color="tab:red", lw=1.5, label="Dead Reckoning")
    ax_map.plot(kalmannet[:, 0], kalmannet[:, 1], "--",
                color="tab:blue", lw=1.5, label="KalmanNet")
    ax_map.scatter(obs.landmarks[:, 0], obs.landmarks[:, 1],
                   marker="*", s=100, color="orange", label="Landmarks")
    ax_map.set(title="Robot Trajectory Estimation",
               xlabel="X Position (m)", ylabel="Y Position (m)")
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.legend(loc="best")

    ax_err.plot(time, error_dr, color="tab:red", lw=1.5,
                label="Dead Reckoning")
    ax_err.plot(time, error_kn, color="tab:blue", lw=1.5,
                label="KalmanNet")
    ax_err.set(title="Position Estimation Error",
               xlabel="Time (s)", ylabel="Position Error (m)")
    ax_err.set_ylim(bottom=0)
    ax_err.legend(loc="best")
    for ax in (ax_map, ax_err):
        ax.grid(alpha=0.35)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    plt.close(fig)

    return float(np.sqrt(np.mean(error_dr**2))), float(np.sqrt(np.mean(error_kn**2)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--seed", type=int, default=0, help="checkpoint training seed")
    parser.add_argument("--trajectory", type=int, default=0,
                        help="zero-based trajectory index in the held-out test split")
    parser.add_argument("--data", type=Path, help="override the test .npz path")
    parser.add_argument("--checkpoint", type=Path, help="override the .pt path")
    parser.add_argument("--output", type=Path, help="override the output PNG path")
    parser.add_argument("--show", action="store_true",
                        help="open a plot window in addition to saving the PNG")
    args = parser.parse_args()

    try:
        data = resolve_data(args.scenario, args.data)
        checkpoint = resolve_checkpoint(args.scenario, args.seed, args.checkpoint)
    except FileNotFoundError as exc:
        parser.error(str(exc))

    trajectories = load_split(data)
    if not 0 <= args.trajectory < len(trajectories):
        parser.error(f"--trajectory must be between 0 and {len(trajectories) - 1}")

    output = args.output or ROOT / "report" / "figures" / f"{args.scenario}_visualization.png"
    if output.suffix.lower() != ".png":
        parser.error("--output must end in .png")

    # Lazy import permits --help and file validation even before PyTorch is installed.
    from kalmannet.model import KalmanNetEstimator

    tr = trajectories[args.trajectory]
    dr = DeadReckoning().run(tr.obs).x_hat
    kn = KalmanNetEstimator(checkpoint=checkpoint).run(tr.obs).x_hat
    rmse_dr, rmse_kn = plot_trajectory(tr, dr, kn, output, show=args.show)

    print(f"Scenario:    {args.scenario}")
    print(f"Test split:  {data}")
    print(f"Checkpoint:  {checkpoint}")
    print(f"Trajectory:  {args.trajectory} / {len(trajectories) - 1}")
    print(f"Position RMSE (this trajectory): DR={rmse_dr:.4f} m, KalmanNet={rmse_kn:.4f} m")
    print(f"Saved:       {output.resolve()}")


if __name__ == "__main__":
    main()
