"""Identify and tune the noise of EKF-tuned for one scenario. Owner: B.

    python -m classical.tune --data data/S1            # writes classical/tuned/S1.json
    python -m classical.tune --data data/S0 --max-val 50

Reads data/<S>/train.npz (identification) and data/<S>/val.npz (scale search).
The JSON is small and committed to git (results/ is git-ignored), so EKFTuned
(`ekf_tuned` in eval/registry.py) can be reproduced from the repository.
S5 has no training split: EKFTuned uses S0.json there.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common.interfaces import load_split

from .ekf import EKF, TUNED_DIR
from .tuning import identify_noise, tune_scales


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="scenario folder with train.npz and val.npz")
    ap.add_argument("--max-val", type=int, default=50, help="validation trajectories used in the grid")
    ap.add_argument("--out-dir", default=str(TUNED_DIR))
    args = ap.parse_args()

    folder = Path(args.data)
    train = load_split(folder / "train.npz")
    val = load_split(folder / "val.npz")[: args.max_val]
    scenario = train[0].obs.meta.get("scenario", folder.name)
    sid = scenario.split("_")[0]

    ident = identify_noise(train)
    print(f"{scenario}: identified {ident['noise_override']}")
    print(f"  residual means (bias): {ident['residual_mean']}")
    print(f"  nominal in meta:       { {k: train[0].obs.meta[k] for k in ident['noise_override']} }")

    best, table = tune_scales(lambda nz: EKF(noise_override=nz), val, ident["noise_override"])
    print(f"  scales odo={best['odo_scale']} meas={best['meas_scale']}: "
          f"val RMSE {best['val_pos_rmse']:.4f} m, ANEES {best['val_anees']:.2f}")

    out = Path(args.out_dir) / f"{sid}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        json.dump({"scenario": scenario, **best, "identified": ident,
                   "n_train": len(train), "n_val": len(val),
                   "grid": [[float(v) for v in row] for row in table]}, fh, indent=2)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
