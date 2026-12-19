"""Data generator and 3D neural operator architectures for 3D Spectral Schrodinger (16^3 FFT)."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

OFFSETS_7 = [(0, 0, 0), (-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]
OFFSETS_19 = OFFSETS_7 + [
    (-1, -1, 0), (-1, 1, 0), (1, -1, 0), (1, 1, 0),
    (-1, 0, -1), (-1, 0, 1), (1, 0, -1), (1, 0, 1),
    (0, -1, -1), (0, -1, 1), (0, 1, -1), (0, 1, 1),
]


def to_ri(arr: np.ndarray) -> np.ndarray:
    return np.stack([arr.real, arr.imag], axis=1).astype(np.float32)


def gen_3d_spectral_schrodinger(
    n: int = 16,
    L: float = 4.0,
    dt: float = 2e-3,
    steps: int = 250,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate 3D FFT Strang-split Schrodinger H psi = -0.5 lap(psi) + V psi trajectories."""
    g = np.linspace(-L / 2, L / 2, n, endpoint=False, dtype=np.float64)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    V = 0.5 * (1.0 * X ** 2 + 1.5 * Y ** 2 + 0.8 * Z ** 2) + 0.3 * np.sin(2 * X) * np.cos(3 * Y) * np.sin(Z)
    k1 = 2.0 * np.pi * np.fft.fftfreq(n, d=L / n)
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    K2 = KX ** 2 + KY ** 2 + KZ ** 2
    kin_phase = np.exp(-0.5j * K2 * dt)
    pot_half = np.exp(-0.5j * V * dt)

    def apply_H_spectral(psi: np.ndarray) -> np.ndarray:
        lap_psi = np.fft.ifftn(-K2 * np.fft.fftn(psi))
        return -0.5 * lap_psi + V * psi

    def evolve(x0: float, y0: float, z0: float, kx0: float, ky0: float, sig: float):
        psi = np.exp(-((X - x0) ** 2 + (Y - y0) ** 2 + (Z - z0) ** 2) / (2.0 * sig ** 2)) * np.exp(
            1j * (kx0 * X + ky0 * Y)
        )
        psi = psi / np.sqrt(np.mean(np.abs(psi) ** 2))
        psis, hpsis = [], []
        for _ in range(steps):
            psis.append(psi.copy())
            hpsis.append(apply_H_spectral(psi))
            psi = pot_half * psi
            psi = np.fft.ifftn(kin_phase * np.fft.fftn(psi))
            psi = pot_half * psi
        return np.stack(psis), np.stack(hpsis)

    psi_tr, hpsi_tr = evolve(0.0, 0.0, 0.0, 2.0, 0.0, 0.8)
    new_ics = [
        (0.3, -0.2, 0.1, 1.5, 1.0, 0.75),
        (-0.3, 0.25, -0.2, -1.8, 0.8, 0.85),
        (0.15, 0.3, -0.15, 0.8, -1.6, 0.7),
        (-0.2, -0.25, 0.25, 1.2, 1.2, 0.9),
    ]
    ic_psis, ic_hpsis = [], []
    for cfg in new_ics:
        p, hp = evolve(*cfg)
        ic_psis.append(p[:50])
        ic_hpsis.append(hp[:50])
    return (
        V.astype(np.float32),
        psi_tr,
        hpsi_tr,
        np.concatenate(ic_psis, axis=0),
        np.concatenate(ic_hpsis, axis=0),
    )


class Model3D(nn.Module):
    """Component-folded 3D LGNO (7-pt or 19-pt), 7-pt Local MLP, and 3D FNO."""

    def __init__(self, kind: str, hidden: int | None = None):
        super().__init__()
        self.kind = kind
        self.offsets = OFFSETS_19 if kind == "lgno19" else OFFSETS_7
        k = len(self.offsets)
        if kind == "fno3d":
            self.lift = nn.Conv3d(3, 12, 1)
            self.w1 = nn.Conv3d(12, 12, 1)
            self.w2 = nn.Conv3d(12, 12, 1)
            self.spec1 = nn.Parameter(torch.randn(12, 12, 4, 4, 4, dtype=torch.cfloat) * 0.04)
            self.spec2 = nn.Parameter(torch.randn(12, 12, 4, 4, 4, dtype=torch.cfloat) * 0.04)
            self.proj = nn.Conv3d(12, 2, 1)
        elif kind == "mlp7":
            h = 18 if hidden is None else hidden  # 668 real DOF (>= LGNO 655)
            self.net = nn.Sequential(
                nn.Linear(2 * k + 1, h), nn.SiLU(),
                nn.Linear(h, h), nn.SiLU(),
                nn.Linear(h, 2),
            )
        else:
            h = (12 if kind == "lgno19" else 16) if hidden is None else hidden
            self.net = nn.Sequential(
                nn.Linear(k + 1, h), nn.SiLU(),
                nn.Linear(h, h), nn.SiLU(),
                nn.Linear(h, k),
            )

    def _spec3d(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = torch.fft.rfftn(x, dim=(-3, -2, -1))
        m = w.shape[-1]
        out = torch.zeros_like(xf)
        out[:, :, :m, :m, :m] = torch.einsum("bcxyz,cdxyz->bdxyz", xf[:, :, :m, :m, :m], w)
        return torch.fft.irfftn(out, s=x.shape[-3:], dim=(-3, -2, -1))

    def _extract(self, f: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [torch.roll(f, shifts=(-dx, -dy, -dz), dims=(-3, -2, -1)) for dx, dy, dz in self.offsets],
            dim=-1,
        )

    def forward(self, psi_ri: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        B = psi_ri.shape[0]
        Vb = V.expand(B, -1, -1, -1)
        if self.kind == "fno3d":
            x = torch.cat([psi_ri, Vb.unsqueeze(1)], dim=1)
            h = self.lift(x)
            h = F.gelu(self._spec3d(h, self.spec1) + self.w1(h))
            h = self._spec3d(h, self.spec2) + self.w2(h)
            return self.proj(h)
        zr = self._extract(psi_ri[:, 0])
        zi = self._extract(psi_ri[:, 1])
        if self.kind == "mlp7":
            inp = torch.cat([zr, zi, Vb.unsqueeze(-1)], dim=-1)
            return self.net(inp).permute(0, 4, 1, 2, 3)
        cr = self.net(torch.cat([zr, Vb.unsqueeze(-1)], dim=-1))
        ci = self.net(torch.cat([zi, Vb.unsqueeze(-1)], dim=-1))
        return torch.stack([(cr * zr).sum(-1), (ci * zi).sum(-1)], dim=1)


class CapacityModel3D(nn.Module):
    """Capacity-ablation variants: fno3d_tiny, fno3d_small, mlp7_large, lgno7_large."""

    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        self.offsets = OFFSETS_7
        k = len(self.offsets)
        if kind.startswith("fno3d"):
            # fno3d_tiny widened to (5, 2) = 892 DOF (>= LGNO 655); fno3d_sub578 keeps 578-DOF ablation variant
            if kind == "fno3d_tiny":
                w, m = 5, 2
            elif kind == "fno3d_sub578":
                w, m = 4, 2
            elif kind == "fno3d_small":
                w, m = 6, 3
            else:
                w, m = 12, 4
            self.lift = nn.Conv3d(3, w, 1)
            self.w1 = nn.Conv3d(w, w, 1)
            self.w2 = nn.Conv3d(w, w, 1)
            self.spec1 = nn.Parameter(torch.randn(w, w, m, m, m, dtype=torch.cfloat) * 0.04)
            self.spec2 = nn.Parameter(torch.randn(w, w, m, m, m, dtype=torch.cfloat) * 0.04)
            self.proj = nn.Conv3d(w, 2, 1)
        elif kind == "mlp7_large":
            h = 184
            self.net = nn.Sequential(nn.Linear(2 * k + 1, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))
        elif kind == "lgno7_large":
            h = 184
            self.net = nn.Sequential(nn.Linear(k + 1, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, k))
        else:
            raise ValueError(kind)

    def _spec3d(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = torch.fft.rfftn(x, dim=(-3, -2, -1))
        m = w.shape[-1]
        out = torch.zeros_like(xf)
        out[:, :, :m, :m, :m] = torch.einsum("bcxyz,cdxyz->bdxyz", xf[:, :, :m, :m, :m], w)
        return torch.fft.irfftn(out, s=x.shape[-3:], dim=(-3, -2, -1))

    def _extract(self, f: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [torch.roll(f, shifts=(-dx, -dy, -dz), dims=(-3, -2, -1)) for dx, dy, dz in self.offsets],
            dim=-1,
        )

    def forward(self, psi_ri: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        B = psi_ri.shape[0]
        Vb = V.expand(B, -1, -1, -1)
        if self.kind.startswith("fno3d"):
            x = torch.cat([psi_ri, Vb.unsqueeze(1)], dim=1)
            h = self.lift(x)
            h = F.gelu(self._spec3d(h, self.spec1) + self.w1(h))
            h = self._spec3d(h, self.spec2) + self.w2(h)
            return self.proj(h)
        zr = self._extract(psi_ri[:, 0])
        zi = self._extract(psi_ri[:, 1])
        if self.kind == "mlp7_large":
            return self.net(torch.cat([zr, zi, Vb.unsqueeze(-1)], dim=-1)).permute(0, 4, 1, 2, 3)
        cr = self.net(torch.cat([zr, Vb.unsqueeze(-1)], dim=-1))
        ci = self.net(torch.cat([zi, Vb.unsqueeze(-1)], dim=-1))
        return torch.stack([(cr * zr).sum(-1), (ci * zi).sum(-1)], dim=1)


class Spec3D_Extra(nn.Module):
    """Parameter-matched 3D LOINN, GNO, CNO, and DeepONet baselines."""

    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        self.offsets_7 = OFFSETS_7
        if kind == "loinn":
            h = 14
            self.net = nn.Sequential(
                nn.Linear(15, h), nn.SiLU(),
                nn.Linear(h, h), nn.SiLU(),
                nn.Linear(h, h), nn.SiLU(),
                nn.Linear(h, 2),
            )
        elif kind == "gno":
            h = 7  # 730 real DOF (>= LGNO 655)
            self.offsets = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
            d_buf = torch.tensor(self.offsets, dtype=torch.float32).view(6, 1, 3, 1, 1, 1)
            self.register_buffer("d_buf", d_buf)
            self.lift = nn.Conv3d(3, h, 1)
            self.msgs = nn.ModuleList(
                [nn.Sequential(nn.Conv3d(2 * h + 3, h, 1), nn.SiLU(), nn.Conv3d(h, h, 1)) for _ in range(2)]
            )
            self.upds = nn.ModuleList(
                [nn.Sequential(nn.Conv3d(2 * h, h, 1), nn.SiLU(), nn.Conv3d(h, h, 1)) for _ in range(2)]
            )
            self.proj = nn.Conv3d(h, 2, 1)
        elif kind == "cno":
            h = 3
            self.lift = nn.Conv3d(3, h, 1)
            self.blocks = nn.ModuleList([
                nn.ModuleList([nn.Conv3d(h, h, 3, padding=0), nn.Conv3d(h, h, 3, padding=0)])
                for _ in range(2)
            ])
            self.proj = nn.Conv3d(h, 2, 1)
        elif kind == "deeponet":
            h, p = 8, 6
            self.pool = nn.AdaptiveAvgPool3d((3, 3, 3))
            self.branch = nn.Sequential(
                nn.Linear(3 * 27, h), nn.SiLU(),
                nn.Linear(h, h), nn.SiLU(),
                nn.Linear(h, 2 * p),
            )
            self.trunk = nn.Sequential(
                nn.Linear(3, h), nn.SiLU(),
                nn.Linear(h, h), nn.SiLU(),
                nn.Linear(h, p),
            )
            self.bias = nn.Parameter(torch.zeros(2))
            self.p = p
        else:
            raise ValueError(kind)

    def forward(self, psi_ri: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        B = psi_ri.shape[0]
        Vb = V.expand(B, -1, -1, -1).unsqueeze(1)
        x = torch.cat([psi_ri, Vb], dim=1)
        if self.kind == "loinn":
            zr = torch.stack(
                [torch.roll(psi_ri[:, 0], shifts=(-dx, -dy, -dz), dims=(-3, -2, -1)) for dx, dy, dz in self.offsets_7],
                dim=-1,
            )
            zi = torch.stack(
                [torch.roll(psi_ri[:, 1], shifts=(-dx, -dy, -dz), dims=(-3, -2, -1)) for dx, dy, dz in self.offsets_7],
                dim=-1,
            )
            inp = torch.cat([zr, zi, Vb.squeeze(1).unsqueeze(-1)], dim=-1)
            return self.net(inp).permute(0, 4, 1, 2, 3)
        if self.kind == "gno":
            h = self.lift(x)
            for msg, upd in zip(self.msgs, self.upds):
                ms = []
                for idx_off, off in enumerate(self.offsets):
                    neigh = torch.roll(h, shifts=off, dims=(2, 3, 4))
                    d = self.d_buf[idx_off].expand(B, 3, 16, 16, 16)
                    ms.append(msg(torch.cat([h, neigh, d], dim=1)))
                agg = torch.stack(ms, dim=0).mean(dim=0)
                h = F.silu(h + upd(torch.cat([h, agg], dim=1)))
            return self.proj(h)
        if self.kind == "cno":
            h = self.lift(x)
            for c1, c2 in self.blocks:
                y = F.silu(c1(F.pad(h, (1, 1, 1, 1, 1, 1), mode="circular")))
                y = c2(F.pad(y, (1, 1, 1, 1, 1, 1), mode="circular"))
                h = F.silu(h + y)
            return self.proj(h)
        feat = self.pool(x).reshape(B, -1)
        br = self.branch(feat).view(B, 2, self.p)
        ax = torch.arange(16, device=x.device, dtype=x.dtype) / 16.0
        mx, my, mz = torch.meshgrid(ax, ax, ax, indexing="ij")
        coords = torch.stack([mx.reshape(-1), my.reshape(-1), mz.reshape(-1)], dim=1)
        tr = self.trunk(coords)
        return (torch.einsum("bcp,np->bcn", br, tr) + self.bias.view(1, 2, 1)).view(B, 2, 16, 16, 16)
