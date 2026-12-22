"""Mask-aware, variable-landmark KalmanNet-inspired learned-gain filter.

The differentiable motion/measurement functions mirror frozen common.models.
Unlike a fixed-output KalmanNet, this adaptation uses a shared landmark head
and masked pooling, so a single checkpoint supports different map sizes.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from common.interfaces import Estimator, EstimatorOutput, Observation


def wrap(a):
    return torch.remainder(a + torch.pi, 2 * torch.pi) - torch.pi


def state_difference(a, b):
    d = a - b
    return torch.cat((d[..., :2], wrap(d[..., 2:3])), dim=-1)


def measurement_difference(a, b):
    d = a - b
    return torch.cat((d[..., :1], wrap(d[..., 1:])), dim=-1)


def motion(x, u, dt):
    vdt = dt * u[..., 0]
    return torch.stack((x[..., 0] + vdt * torch.cos(x[..., 2]),
                        x[..., 1] + vdt * torch.sin(x[..., 2]),
                        wrap(x[..., 2] + dt * u[..., 1])), dim=-1)


def relative_geometry(x, landmarks):
    # landmarks: (B,m,2), x: (B,3). Handle coincident landmarks without
    # undefined atan2 derivatives; a bearing there has no physical meaning.
    delta = landmarks - x[:, None, :2]
    q = delta.square().sum(-1)
    valid = q > 1e-10
    r = q.clamp_min(1e-10).sqrt()
    dx, dy = delta.unbind(-1)
    direction = torch.atan2(torch.where(valid, dy, torch.zeros_like(dy)),
                            torch.where(valid, dx, torch.ones_like(dx)))
    bearing = wrap(direction - x[:, None, 2])
    return torch.stack((r, bearing), -1), direction, valid


def robot_frame(d, theta):
    c, s = torch.cos(theta), torch.sin(theta)
    return torch.stack((c*d[:, 0] + s*d[:, 1],
                        -s*d[:, 0] + c*d[:, 1], d[:, 2]), -1)


class KalmanNet(nn.Module):
    """Shared encoder -> masked mean -> GRUCell -> shared gain decoder.

    Each 3x2 block is first expressed in landmark radial/tangential/heading
    coordinates, then rotated into the world frame. Gain blocks are divided
    by the number of measurements; masking is exact, including zero visibility.
    """
    def __init__(self, hidden_size=48, embedding_size=24, update_at_zero=True):
        super().__init__()
        self.hidden_size = hidden_size
        self.embedding_size = embedding_size
        self.update_at_zero = bool(update_at_zero)
        # 11 features: innovation(2), observation difference(2),
        # predicted range, sin/cos predicted bearing, current/previous mask,
        # sin/cos previous-to-current bearing difference.
        self.encoder = nn.Sequential(nn.Linear(11, embedding_size), nn.SiLU(),
                                     nn.Linear(embedding_size, embedding_size), nn.SiLU())
        # Pool + state evolution(3) + previous correction(3) + odometry(2) + count.
        self.gru = nn.GRUCell(embedding_size + 9, hidden_size)
        self.gain_head = nn.Sequential(nn.Linear(embedding_size + hidden_size, hidden_size),
                                       nn.SiLU(), nn.Linear(hidden_size, 6))
        # Physically motivated starting bias, not a computed EKF gain.
        # Trainable gains are unconstrained in sign; tanh caps their magnitude.
        nn.init.normal_(self.gain_head[-1].weight, std=0.01)
        nn.init.zeros_(self.gain_head[-1].bias)
        with torch.no_grad():
            self.gain_head[-1].bias.copy_(torch.tensor([-0.35, 0., 0., -0.10, 0., -0.35]))
        self.register_buffer("gain_scale", torch.tensor([[1., 3.], [1., 3.], [0.5, 1.]]))

    def forward(self, u, z, visible_mask, x0, landmarks, dt, return_gains=False):
        """Batched rollout; u(B,T,2), z(B,T,m,2), mask(B,T,m), x0(B,3).

        Returns (B,T,3), or (estimates, gains[B,T,3,2m]). All hidden states
        reset per trajectory. The revised rollout corrects the initial
        prior with z[0]; legacy checkpoints use the old k=1 start. No labels,
        oracle NLOS flags or Q/R are inputs.
        """
        batch, steps, m, _ = z.shape
        if landmarks.ndim == 2:
            landmarks = landmarks.unsqueeze(0).expand(batch, -1, -1)
        x = torch.cat((x0[:, :2], wrap(x0[:, 2:3])), -1)
        hidden = x.new_zeros((batch, self.hidden_size))
        evolution = torch.zeros_like(x)
        correction = torch.zeros_like(x)
        # Replace NaNs before differentiable arithmetic (NaN*0 != 0).
        mask = visible_mask.bool() & torch.isfinite(z).all(-1)
        safe_z = torch.where(mask[..., None], z, torch.zeros_like(z))
        if self.update_at_zero:
            # x0_guess is the prior at t=0, not a posterior. There is no
            # preceding observation or odometry increment at the first step.
            estimates, gains = [], []
            prev_z = torch.zeros_like(safe_z[:, 0])
            prev_mask = torch.zeros_like(mask[:, 0])
            start = 0
        else:
            # Legacy checkpoints were trained with x_hat[0] = x0_guess.
            estimates = [x]
            gains = [x.new_zeros((batch, 3, 2*m))] if return_gains else []
            prev_z, prev_mask = safe_z[:, 0], mask[:, 0]
            start = 1

        for k in range(start, steps):
            odom = torch.zeros_like(u[:, k]) if k == 0 else u[:, k]
            pred = x if k == 0 else motion(x, odom, dt)
            z_pred, direction, valid = relative_geometry(pred, landmarks)
            vis = mask[:, k] & valid
            pair = vis & prev_mask
            nu = torch.where(vis[..., None],
                             measurement_difference(safe_z[:, k], z_pred), 0.)
            dz = torch.where(pair[..., None],
                             measurement_difference(safe_z[:, k], prev_z), 0.)
            # Fixed feature scales; asinh preserves the sign and compresses outliers.
            nu_f = torch.asinh(nu / nu.new_tensor([0.1, 0.05]))
            dz_f = torch.asinh(dz / dz.new_tensor([0.2, 0.1]))
            b = z_pred[..., 1]
            db = dz[..., 1]
            local = torch.cat((nu_f, dz_f, (z_pred[..., :1] / 10.),
                               torch.sin(b)[..., None], torch.cos(b)[..., None],
                               vis[..., None].to(x.dtype), pair[..., None].to(x.dtype),
                               torch.sin(db)[..., None], torch.cos(db)[..., None]), -1)
            enc = self.encoder(local) * vis[..., None]
            count = vis.sum(-1, keepdim=True).to(x.dtype)
            denom = count.clamp_min(1.)
            pooled = enc.sum(1) / denom
            dyn = torch.cat((robot_frame(evolution, x[:, 2]),
                             robot_frame(correction, x[:, 2])), -1)
            dyn = torch.asinh(dyn / x.new_tensor([0.05, 0.05, 0.05, 0.1, 0.1, 0.05]))
            features = torch.cat((pooled, dyn, odom, torch.log1p(count)), -1)
            hidden = self.gru(features, hidden)
            raw = self.gain_head(torch.cat((enc, hidden[:, None, :].expand(-1, m, -1)), -1))
            local_gain = torch.tanh(raw.reshape(batch, m, 3, 2)) * self.gain_scale
            radial, tangent, heading = local_gain.unbind(2)
            c, s = direction.cos()[..., None], direction.sin()[..., None]
            gain = torch.stack((c*radial - s*tangent, s*radial + c*tangent, heading), 2)
            gain = gain * vis[..., None, None] / denom[..., None, None]
            increment = torch.einsum("bmij,bmj->bi", gain, nu)
            posterior = pred + increment
            posterior = torch.cat((posterior[:, :2], wrap(posterior[:, 2:3])), -1)
            # At t=0 no previous posterior exists; retain the initial
            # correction for the next step, but not a fictitious evolution.
            evolution = torch.zeros_like(x) if k == 0 else state_difference(posterior, x)
            correction = state_difference(posterior, pred)
            x = posterior
            estimates.append(x)
            if return_gains:
                gains.append(gain.transpose(1, 2).reshape(batch, 3, 2*m))
            prev_z, prev_mask = safe_z[:, k], vis

        states = torch.stack(estimates, 1)
        return (states, torch.stack(gains, 1)) if return_gains else states


class KalmanNetEstimator(Estimator):
    """Adapter for the frozen Observation -> EstimatorOutput interface."""
    name = "kalmannet"

    def __init__(self, checkpoint: str | Path | None = None, device="cpu", threads=1):
        self.checkpoint = Path(checkpoint or os.getenv("KALMANNET_CHECKPOINT")
                               or "checkpoints/kalmannet_S0_seed0.pt")
        if not self.checkpoint.is_file():
            raise NotImplementedError(f"Train KalmanNet first; missing {self.checkpoint}")
        self.device = torch.device(device)
        # Small recurrent operations are much faster with one CPU thread.
        # This is a process-wide PyTorch setting; pass threads=None to retain it.
        if self.device.type == "cpu" and threads is not None:
            torch.set_num_threads(threads)
        payload = torch.load(self.checkpoint, map_location=self.device, weights_only=True)
        config = dict(payload["model_config"])
        # Old checkpoints lack the mode flag. Preserve their original rollout
        # rather than silently changing inference for previously reported runs.
        config.setdefault("update_at_zero", False)
        self.model = KalmanNet(**config).to(self.device)
        self.model.load_state_dict(payload["model_state"])
        self.model.eval()

    @torch.inference_mode()
    def run(self, obs: Observation) -> EstimatorOutput:
        def tens(a, dtype=torch.float32):
            return torch.as_tensor(a, dtype=dtype, device=self.device)
        x = self.model(tens(obs.u)[None], tens(obs.z)[None],
                       tens(obs.visible_mask, torch.bool)[None],
                       tens(obs.x0_guess)[None], tens(obs.landmarks), obs.dt)
        return EstimatorOutput(x_hat=x[0].cpu().numpy(), P=None)
