"""2D Gray-Scott reaction-diffusion data generator and LGNO / baseline models."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

N_GRID = 64
DU = 0.16
DV = 0.08
F_FEED = 0.04
K_KILL = 0.06
DT_REF = 0.5


def initial_field(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.arange(N_GRID)
    X, Y = np.meshgrid(x, x, indexing="ij")
    mask = np.zeros((N_GRID, N_GRID))
    for _ in range(12):
        cx, cy = rng.uniform(0, N_GRID, 2)
        rx, ry = rng.uniform(2, 5, 2)
        dx = (X - cx + N_GRID / 2) % N_GRID - N_GRID / 2
        dy = (Y - cy + N_GRID / 2) % N_GRID - N_GRID / 2
        mask = np.maximum(mask, np.exp(-(((dx / rx) ** 2 + (dy / ry) ** 2) ** 2)))
    noise = rng.normal(0.0, 0.015, (2, N_GRID, N_GRID))
    u = 1.0 - 0.5 * mask + noise[0] * mask
    v = 0.25 * mask + noise[1] * mask
    return np.stack([u, v])


def rhs_fd(q: np.ndarray) -> np.ndarray:
    u, v = q
    lap = sum(np.roll(q, d, axis=a) for a in (-2, -1) for d in (-1, 1)) - 4 * q
    uvv = u * v * v
    return np.stack([DU * lap[0] - uvv + F_FEED * (1.0 - u), DV * lap[1] + uvv - (F_FEED + K_KILL) * v])


def rk4_step(q: np.ndarray, dt: float = DT_REF) -> np.ndarray:
    a = rhs_fd(q)
    b = rhs_fd(q + 0.5 * dt * a)
    c = rhs_fd(q + 0.5 * dt * b)
    d = rhs_fd(q + dt * c)
    return q + (dt / 6.0) * (a + 2.0 * b + 2.0 * c + d)


def generate_gray_scott_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return training (x_tr, y_tr), continuation reference c_true, and 16 unseen-IC trajectories."""
    q = initial_field(2026)
    hist = [q.copy()]
    for _ in range(1, 2402):
        q = rk4_step(q, DT_REF)
        hist.append(q.copy())

    center_states, center_rates = [], []
    for j in range(101):
        idx = 1 + 8 * j
        center_states.append(hist[idx])
        center_rates.append(hist[idx + 1] - hist[idx - 1])

    def to_q(arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        out[..., 0, :, :] -= 1.0
        return out

    x_tr = to_q(np.stack(center_states))
    y_tr = np.stack(center_rates)
    c_true = to_q(np.stack(hist[801:801 + 1601:2]))

    ind_list = []
    for s in range(9100, 9116):
        qi = initial_field(s)
        frames = [to_q(qi)]
        for step_k in range(1, 2401):
            qi = rk4_step(qi, DT_REF)
            if step_k % 2 == 0:
                frames.append(to_q(qi))
        ind_list.append(np.stack(frames))
    return x_tr, y_tr, c_true, np.stack(ind_list)


class LocalGS(nn.Module):
    """3x3 periodic LGNO (default hidden=20, 1,556 DOF) or direct MLPConv (1,730 DOF) for 2D Gray-Scott."""

    def __init__(self, kind: str = "lgno", hidden: int | None = None):
        super().__init__()
        self.kind = kind
        h = (20 if kind == "lgno" else 32) if hidden is None else int(hidden)
        self.net = nn.Sequential(
            nn.Linear(18, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, 36 if kind == "lgno" else 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.stack(
            [torch.roll(x, (i, j), (-2, -1)) for i in (-1, 0, 1) for j in (-1, 0, 1)],
            dim=-1,
        ).permute(0, 2, 3, 4, 1).flatten(-2)
        y = self.net(z)
        if self.kind == "lgno":
            y = (y.reshape(*z.shape[:-1], 2, 18) * z.unsqueeze(-2)).sum(-1)
        return y.permute(0, 3, 1, 2)


class GS_LOINN(nn.Module):
    """3x3 periodic LOINN baseline (1,706 DOF)."""

    def __init__(self, hidden: int = 24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(18, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ps = [torch.roll(x, shifts=(dy, dx), dims=(2, 3)) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        p = torch.cat(ps, dim=1).permute(0, 2, 3, 1)
        return self.net(p).permute(0, 3, 1, 2)
