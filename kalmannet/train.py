"""Train KalmanNet. Owner: C.

Target usage:
    python -m kalmannet.train --data data/S0 --seed 0 --out checkpoints/kalmannet_S0_seed0.pt

Load batches with common.interfaces.load_split_arrays(data/S0/train.npz).
Save checkpoints outside git (checkpoints/ is ignored); link large files from the README.
"""


def main():
    raise NotImplementedError("TODO (C)")


if __name__ == "__main__":
    main()
