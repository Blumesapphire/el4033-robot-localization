"""Dataset generator for scenarios S0-S7. Owner: A.

Target usage:
    python -m sim.generate --config configs/S0_nominal.yaml --out data/S0 --seed 0

Must write data/<scenario>/{train,val,test}.npz with common.interfaces.save_split,
in exactly the same format as common/mock_data.py (run `pytest` to check).

Release plan:
    v1 (4 Dec): S0-S5 (no obstacles)
    v2 (10 Dec): + obstacles, occlusion (S6), NLOS (S7)

TODO (A): implement. Use common.models for f and h so everyone shares the same model.
Remember: control noise / heavy-tailed noise / wheel-parameter mismatch / dropout
come from the YAML config, and `meta` must contain the NOMINAL noise the filter is
allowed to use (for S1 this is deliberately wrong).
"""
from __future__ import annotations

import argparse

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    raise NotImplementedError(f"sim.generate not implemented yet (scenario {cfg.get('name')}). "
                              "Use `python -m common.mock_data` meanwhile.")


if __name__ == "__main__":
    main()
