"""Core data generator and local stencil models for 1D periodic dissipative wave propagation."""
from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn

NU = 0.002
N_GRID = 256
OBS_DT = 1.0 / 4096.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def patches(q: torch.Tensor) -> torch.Tensor:
    """[B, 2, N] -> [B, N, 6] ordered as left(p,v), center(p,v), right(p,v)."""
    return torch.cat((q.roll(1, -1), q, q.roll(-1, -1)), dim=1).transpose(1, 2)


class LocalWaveModel(nn.Module):
    """3-point periodic LGNO (588 params) or direct Local MLP (602 params)."""

    def __init__(self, kind: str = "LGNO"):
        super().__init__()
        self.kind = kind
        width, nout = (16, 12) if kind == "LGNO" else (20, 2)
        self.net = nn.Sequential(
            nn.Linear(6, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, nout),
        )
        head = self.net[-1]
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        local = patches(q)
        y = self.net(local)
        if self.kind == "LGNO":
            y = (y.reshape(*local.shape[:-1], 2, 6) * local.unsqueeze(-2)).sum(-1)
        return y.transpose(1, 2)


def direction_coefficients(seed: int, n: int = N_GRID) -> np.ndarray:
    rng = np.random.default_rng(seed)
    k = np.arange(1, 7, dtype=np.float64)
    coefficients = rng.normal(size=(2, 2, 6)) / k[None, None, :] ** 2
    x = np.arange(n, dtype=np.float64) / n
    phase = 2 * np.pi * x[:, None] * k
    for direction in range(2):
        field = np.sin(phase) @ coefficients[direction, 0] + np.cos(phase) @ coefficients[direction, 1]
        coefficients[direction] *= 0.5 / np.sqrt(np.mean(field ** 2))
    return coefficients


def trajectory(seed: int, times: np.ndarray, n: int = N_GRID) -> np.ndarray:
    """Exact Fourier solution [T, 2, N] for (p, v) on periodic [0, 1)."""
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    x = np.arange(n, dtype=np.float64) / n
    k = np.arange(1, 7, dtype=np.float64)
    coeff = direction_coefficients(seed, n)
    waves = []
    for direction, sign in enumerate((-1.0, 1.0)):
        phase = 2 * np.pi * (x[None, :, None] + sign * times[:, None, None]) * k
        attenuation = np.exp(-NU * (2 * np.pi * k) ** 2 * times[:, None])
        waves.append(
            np.sum(
                (np.sin(phase) * coeff[direction, 0] + np.cos(phase) * coeff[direction, 1])
                * attenuation[:, None, :],
                axis=-1,
            )
        )
    return np.stack(((waves[0] + waves[1]) / 2, (waves[0] - waves[1]) / 2), axis=1)


def centered_time_rhs(seed: int, times: np.ndarray) -> np.ndarray:
    return (trajectory(seed, times + OBS_DT) - trajectory(seed, times - OBS_DT)) / (2 * OBS_DT)


def training_data() -> dict:
    times = np.linspace(OBS_DT, 0.25 - OBS_DT, 129)
    q = trajectory(9000, times)
    target = centered_time_rhs(9000, times)
    q_rms = np.sqrt(np.mean(q ** 2, axis=(0, 2)))[None, :, None]
    target_norm = target / q_rms
    rhs_rms = float(np.sqrt(np.mean(target_norm ** 2)))
    return {
        "times": times,
        "q": q,
        "rhs": target,
        "q_rms": q_rms,
        "rhs_norm_rms": rhs_rms,
        "head_loss_scale": 1.0 / ((1.0 / N_GRID) * rhs_rms),
        "input": (q / q_rms).astype(np.float32),
        "target": (target_norm / rhs_rms).astype(np.float32),
    }
