"""Supervised training with whole-trajectory BPTT and validation checkpoints.

python -m kalmannet.train --data data/S0 --seed 0 --out checkpoints/kalmannet_S0_seed0.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from common.interfaces import load_split_arrays
from kalmannet.model import KalmanNet, state_difference


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(data, batch_size, *, subset=None, shuffle=False, seed=0):
    # Train subsets are nested across learning-curve sizes and shared across
    # model seeds. The same held-out validation/test set is never subsampled.
    n = len(data["x_true"])
    if subset is not None:
        if not 1 <= subset <= n:
            raise ValueError(f"subset must be in [1,{n}]")
        idx = np.random.default_rng(31415).permutation(n)[:subset]
    else:
        idx = slice(None)
    keys = ("u", "z", "visible_mask", "x0_guess", "x_true")
    arrays = [torch.as_tensor(data[k][idx], dtype=torch.bool if k == "visible_mask"
                              else torch.float32) for k in keys]
    return DataLoader(TensorDataset(*arrays), batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed))


def epoch(model, loader, landmarks, dt, optimizer, device, heading_weight, clip):
    training = optimizer is not None
    model.train(training)
    loss_sum = pos_sq = heading_sq = 0.0
    trajectories = samples = 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            u, z, mask, x0, truth = (a.to(device) for a in batch)
            if training:
                optimizer.zero_grad(set_to_none=True)
            pred = model(u, z, mask, x0, landmarks, dt)
            err = state_difference(pred, truth)
            # Include all timestamps, including the learnable correction
            # of the noisy initial prior at t=0 in the revised model.
            pos = err[..., :2].square().sum(-1)
            hdg = err[..., 2].square()
            loss = (pos + heading_weight * hdg).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss; lower learning rate or inspect data.")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
                optimizer.step()
            count = err.shape[0] * err.shape[1]
            loss_sum += loss.item() * count
            pos_sq += pos.detach().sum().item()
            heading_sq += hdg.detach().sum().item()
            trajectories += err.shape[0]
            samples += count
    if not samples:
        raise ValueError("Empty split")
    return {"loss": loss_sum / samples,
            "pos_rmse_m": (pos_sq / samples)**0.5,
            "heading_rmse_deg": np.degrees((heading_sq / samples)**0.5),
            "trajectories": trajectories}


def train(data, out, seed=0, epochs=30, batch_size=32, lr=1e-3, hidden_size=48,
          embedding_size=24, heading_weight=1.0, clip=1.0, patience=8,
          subset=None, device="cpu", threads=1):
    if epochs < 1 or patience < 1 or heading_weight <= 0 or clip <= 0 or lr <= 0:
        raise ValueError("epochs, patience, heading_weight, clip, lr must be positive")
    if threads:
        torch.set_num_threads(threads)
    seed_all(seed)
    train_data = load_split_arrays(Path(data) / "train.npz")
    val_data = load_split_arrays(Path(data) / "val.npz")
    train_loader = make_loader(train_data, batch_size, subset=subset, shuffle=True, seed=seed)
    val_loader = make_loader(val_data, batch_size)
    cfg = {"hidden_size": hidden_size, "embedding_size": embedding_size,
           "update_at_zero": True}
    model = KalmanNet(**cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    landmarks = [torch.as_tensor(d["landmarks"], dtype=torch.float32, device=device)
                 for d in (train_data, val_data)]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    history_path = out.with_suffix(".csv")
    settings = {"data": str(data), "seed": seed, "epochs": epochs, "batch_size": batch_size,
                "lr": lr, "heading_weight": heading_weight, "clip": clip, "patience": patience,
                "n_train": len(train_loader.dataset), "n_val": len(val_loader.dataset),
                "device": str(device), "threads": threads, "torch_version": str(torch.__version__),
                "sequence_length": int(train_data["x_true"].shape[1]), **cfg}
    print(json.dumps(settings), flush=True)
    best, stale, best_epoch = float("inf"), 0, 0
    start = time.perf_counter()
    with history_path.open("w", newline="") as f:
        writer = None
        for i in range(1, epochs + 1):
            tr = epoch(model, train_loader, landmarks[0], train_data["dt"], optimizer,
                       device, heading_weight, clip)
            va = epoch(model, val_loader, landmarks[1], val_data["dt"], None,
                       device, heading_weight, clip)
            row = {"epoch": i, **{f"train_{k}": v for k, v in tr.items()},
                   **{f"val_{k}": v for k, v in va.items()},
                   "elapsed_s": time.perf_counter() - start}
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(f"epoch {i:02d} train={tr['loss']:.6f} val={va['loss']:.6f} "
                  f"val_pos={va['pos_rmse_m']:.4f} m", flush=True)
            if va["loss"] < best:
                best, best_epoch, stale = va["loss"], i, 0
                torch.save({"model_config": cfg, "model_state": model.state_dict(),
                            "settings": settings, "best_epoch": i, "val_loss": best}, out)
            else:
                stale += 1
                if stale >= patience:
                    break
    summary = {**settings, "best_epoch": best_epoch, "val_loss": best,
               "training_seconds": time.perf_counter() - start, "epochs_run": i,
               "checkpoint": str(out), "parameters": sum(p.numel() for p in model.parameters())}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden-size", type=int, default=48)
    ap.add_argument("--embedding-size", type=int, default=24)
    ap.add_argument("--heading-weight", type=float, default=1.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--subset", type=int)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    print(json.dumps(train(**vars(ap.parse_args())), indent=2))


if __name__ == "__main__":
    main()
