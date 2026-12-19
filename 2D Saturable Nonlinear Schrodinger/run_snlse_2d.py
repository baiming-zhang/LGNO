"""Case 10: 2D Saturable Nonlinear Schrodinger Equation (SNLSE) -- 16-Method Comparison.

Evaluates non-polynomial, spatially inhomogeneous Hamiltonian prediction:
    H_nl(psi; V) = -kappa * Laplacian(psi) + (V(x,y) + g * |psi|^2 / (1 + sigma * |psi|^2)) * psi
generated via an independent 2D Fourier spectral Strang split-step solver (zero FD overlap).

Includes all 16 evaluations from Table D.5:
  - 4 closed-form FP64 OLS / polynomial baselines:
      ols_linear_9pt (9), ols_linear_9pt_plus_V (10), ols_quad_11 (77), ols_cubic_11 (363)
  - 10 parameter-matched neural baselines (>= 417 real DOF each, 5 seeds 42--46, FP64 Adam + L-BFGS):
      lgno_fold (417), gno (542), pdenet (652), stencil_net (506), local_mlp (470),
      loinn (508), fno (492), cno (618), barsinai_flux (426), deeponet (419)
  - 2 internal LGNO architectural ablations:
      lgno_dynbias (430, +b w/o zero-state consistency), lgno_unfolded (568, w/o folding)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT.parent
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))

from matched_baselines_common import (  # noqa: E402
    MatchedCNO,
    MatchedFNO,
    MatchedGNO,
    real_dof,
)

KAPPA = 0.15
G_NL = 12.0
SIG_NL = 1.5
DT = 5e-3
OFFSETS_9 = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
SEEDS = [42, 43, 44, 45, 46]

OLS_KEYS = [
    "ols_linear_9pt",
    "ols_linear_9pt_plus_V",
    "ols_quad_11",
    "ols_cubic_11",
    "ols_phase_equiv_cubic",
    "ols_phase_equiv_quintic",
    "spline_phase_equiv_26",
]
NEURAL_KEYS = [
    "lgno_fold",
    "lgno_dynbias",
    "lgno_unfolded",
    "loinn",
    "stencil_net",
    "pdenet",
    "local_mlp",
    "barsinai_flux",
    "gno",
    "fno",
    "cno",
    "deeponet",
]


def rel_l2(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.linalg.norm(pred - target) / (np.linalg.norm(target) + 1e-20))


def summarize(vals: list[float]) -> dict[str, object]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "median": float(np.median(arr)),
        "values": [float(v) for v in vals],
    }


def _poly_features_np(X: np.ndarray, degree: int) -> np.ndarray:
    """Build linear + quadratic (+ cubic) monomials without constant bias (zero-consistent)."""
    feats = [X]
    k = X.shape[1]
    if degree >= 2:
        quad = [X[:, i : i + 1] * X[:, j : j + 1] for i, j in combinations_with_replacement(range(k), 2)]
        feats.append(np.concatenate(quad, axis=1))
    if degree >= 3:
        cub = [
            X[:, i : i + 1] * X[:, j : j + 1] * X[:, m : m + 1]
            for i, j, m in combinations_with_replacement(range(k), 3)
        ]
        feats.append(np.concatenate(cub, axis=1))
    return np.concatenate(feats, axis=1)


def _solve_lstsq(X: np.ndarray, Y: np.ndarray, ridge: float = 0.0) -> np.ndarray:
    """Solve min ||X W - Y||_F^2 (+ ridge ||W||^2) in FP64."""
    if ridge > 0.0:
        xtx = X.T @ X + (ridge * X.shape[0]) * np.eye(X.shape[1], dtype=np.float64)
        xty = X.T @ Y
        return np.linalg.solve(xtx, xty)
    xtx = X.T @ X
    xty = X.T @ Y
    try:
        if np.linalg.cond(xtx) < 1e12:
            return np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError:
        pass
    w, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    return w


def gen_snlse_2d_data(n: int = 24, L: float = 2.0 * np.pi, dt: float = DT, ood_amp: float = 1.3):
    g1 = np.linspace(-L / 2.0, L / 2.0, n, endpoint=False, dtype=np.float64)
    X, Y = np.meshgrid(g1, g1, indexing="ij")
    V = 0.4 * (X ** 2 + 1.2 * Y ** 2) + 0.8 * np.sin(X) * np.cos(2.0 * Y)
    k1 = 2.0 * np.pi * np.fft.fftfreq(n, d=L / n)
    KX, KY = np.meshgrid(k1, k1, indexing="ij")
    K2 = KX ** 2 + KY ** 2
    kin_phase = np.exp(-1j * KAPPA * K2 * dt)

    def apply_H(psi: np.ndarray) -> np.ndarray:
        lap = np.fft.ifft2(-K2 * np.fft.fft2(psi))
        dens = np.abs(psi) ** 2
        return -KAPPA * lap + (V + G_NL * dens / (1.0 + SIG_NL * dens)) * psi

    def evolve(x0: float, y0: float, kx0: float, ky0: float, sig: float, amp: float = 1.0, steps: int = 160):
        psi = np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2.0 * sig ** 2)) * np.exp(1j * (kx0 * X + ky0 * Y))
        psi = amp * psi / np.sqrt(np.mean(np.abs(psi) ** 2))
        ps, hps = [], []
        for _ in range(steps):
            ps.append(psi.copy())
            hps.append(apply_H(psi))
            dens = np.abs(psi) ** 2
            psi = np.exp(-0.5j * (V + G_NL * dens / (1.0 + SIG_NL * dens)) * dt) * psi
            psi = np.fft.ifft2(kin_phase * np.fft.fft2(psi))
            dens = np.abs(psi) ** 2
            psi = np.exp(-0.5j * (V + G_NL * dens / (1.0 + SIG_NL * dens)) * dt) * psi
        return np.stack(ps, axis=0), np.stack(hps, axis=0)

    def to_ri(arr: np.ndarray) -> np.ndarray:
        return np.stack([arr.real, arr.imag], axis=1).astype(np.float64)

    p_tr, hp_tr = evolve(0.0, 0.0, 1.0, 0.0, 1.1, amp=1.0, steps=160)
    ics = [(0.5, -0.4, 1.0, 0.8, 1.0), (-0.5, 0.4, -1.0, 0.7, 1.2), (0.3, 0.5, 0.6, -1.0, 0.95), (-0.4, -0.5, 0.9, 0.9, 1.15)]
    un_list = [evolve(*c, amp=1.0, steps=40) for c in ics]
    oo_list = [evolve(*c, amp=ood_amp, steps=40) for c in ics]
    p_un = np.concatenate([u[0] for u in un_list], axis=0)
    hp_un = np.concatenate([u[1] for u in un_list], axis=0)
    p_oo = np.concatenate([o[0] for o in oo_list], axis=0)
    hp_oo = np.concatenate([o[1] for o in oo_list], axis=0)

    psi0_un_ri = np.stack([to_ri(u[0][:1])[0] for u in un_list], axis=0)
    cur = psi0_un_ri[:, 0] + 1j * psi0_un_ri[:, 1]
    traj = [to_ri(cur)]
    for _ in range(80):
        def dpsi_dt(p):
            return -1j * np.stack([apply_H(p[b]) for b in range(p.shape[0])], axis=0)
        k1 = dpsi_dt(cur)
        k2 = dpsi_dt(cur + 0.5 * dt * k1)
        k3 = dpsi_dt(cur + 0.5 * dt * k2)
        k4 = dpsi_dt(cur + dt * k3)
        cur = cur + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        traj.append(to_ri(cur))
    true_rk4 = np.stack(traj, axis=1)

    return (
        V.astype(np.float64),
        to_ri(p_tr[:80]),
        to_ri(hp_tr[:80]),
        to_ri(p_tr[80:]),
        to_ri(hp_tr[80:]),
        to_ri(p_un),
        to_ri(hp_un),
        to_ri(p_oo),
        to_ri(hp_oo),
        true_rk4,
    )


class SNLSELocal(nn.Module):
    """Covers lgno_fold (417), lgno_dynbias (430), lgno_unfolded (568), stencil_net (506), loinn (508), local_mlp (470)."""

    def __init__(self, kind: str) -> None:
        super().__init__()
        self.kind = kind
        if kind == "lgno_fold":
            self.net = nn.Sequential(nn.Linear(11, 12), nn.SiLU(), nn.Linear(12, 12), nn.SiLU(), nn.Linear(12, 9))
        elif kind in ("lgno_dynbias", "dynamic_filter"):
            self.net = nn.Sequential(nn.Linear(11, 12), nn.SiLU(), nn.Linear(12, 12), nn.SiLU(), nn.Linear(12, 10))
        elif kind == "lgno_unfolded":
            self.net = nn.Sequential(nn.Linear(19, 11), nn.SiLU(), nn.Linear(11, 11), nn.SiLU(), nn.Linear(11, 18))
        elif kind == "local_mlp":
            self.net = nn.Sequential(nn.Linear(19, 13), nn.SiLU(), nn.Linear(13, 13), nn.SiLU(), nn.Linear(13, 2))
        elif kind == "stencil_net":
            self.skip = nn.Linear(18, 2, bias=False)
            self.net = nn.Sequential(nn.Linear(19, 13), nn.SiLU(), nn.Linear(13, 13), nn.SiLU(), nn.Linear(13, 2))
        elif kind == "loinn":
            self.net = nn.Sequential(
                nn.Linear(19, 11), nn.SiLU(), nn.Linear(11, 11), nn.SiLU(),
                nn.Linear(11, 11), nn.SiLU(), nn.Linear(11, 2),
            )
        else:
            raise ValueError(kind)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        if kind == "stencil_net":
            nn.init.zeros_(self.skip.weight)

    def forward(self, psi_ri: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        b = psi_ri.shape[0]
        vb = V.expand(b, -1, -1, -1)
        zr = torch.cat([torch.roll(psi_ri[:, 0:1], (-dy, -dx), (-2, -1)) for dy, dx in OFFSETS_9], dim=1)
        zi = torch.cat([torch.roll(psi_ri[:, 1:2], (-dy, -dx), (-2, -1)) for dy, dx in OFFSETS_9], dim=1)
        if self.kind in ("lgno_fold", "lgno_dynbias", "dynamic_filter"):
            fr = torch.cat([zr, psi_ri[:, 1:2], vb], dim=1).permute(0, 2, 3, 1)
            fi = torch.cat([zi, psi_ri[:, 0:1], vb], dim=1).permute(0, 2, 3, 1)
            zrf, zif = zr.permute(0, 2, 3, 1), zi.permute(0, 2, 3, 1)
            or_, oi_ = self.net(fr), self.net(fi)
            if self.kind == "lgno_fold":
                return torch.stack([(or_ * zrf).sum(-1), (oi_ * zif).sum(-1)], dim=1)
            return torch.stack([(or_[..., :9] * zrf).sum(-1) + or_[..., 9], (oi_[..., :9] * zif).sum(-1) + oi_[..., 9]], dim=1)
        if self.kind == "lgno_unfolded":
            z_all = torch.cat([zr, zi], dim=1).permute(0, 2, 3, 1)
            c = self.net(torch.cat([zr, zi, vb], dim=1).permute(0, 2, 3, 1))
            return torch.stack([(c[..., :9] * z_all[..., :9]).sum(-1), (c[..., 9:] * z_all[..., 9:]).sum(-1)], dim=1)
        feat = torch.cat([zr, zi, vb], dim=1).permute(0, 2, 3, 1)
        out = self.net(feat)
        if self.kind == "stencil_net":
            out = out + self.skip(torch.cat([zr, zi], dim=1).permute(0, 2, 3, 1))
        return out.permute(0, 3, 1, 2).contiguous()


class BarSinaiConservativeFlux2DSNLSE(nn.Module):
    """Folded conservative face-flux difference on 2x3 faces (426 real DOF >= 417)."""

    def __init__(self, hidden: int = 14) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 6),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _comp_flux(self, u: torch.Tensor, u_oth: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        u_ip = torch.roll(u, (-1, 0), (-2, -1))
        zx = torch.cat([
            torch.roll(u, (0, 1), (-2, -1)), u, torch.roll(u, (0, -1), (-2, -1)),
            torch.roll(u_ip, (0, 1), (-2, -1)), u_ip, torch.roll(u_ip, (0, -1), (-2, -1)),
        ], dim=1)
        o_fx = 0.5 * (u_oth + torch.roll(u_oth, (-1, 0), (-2, -1)))
        v_fx = 0.5 * (V + torch.roll(V, (-1, 0), (-2, -1)))
        fx_in = torch.cat([zx, o_fx, v_fx], dim=1).permute(0, 2, 3, 1)
        Fx = (self.net(fx_in) * zx.permute(0, 2, 3, 1)).sum(-1, keepdim=True).permute(0, 3, 1, 2)

        u_jp = torch.roll(u, (0, -1), (-2, -1))
        zy = torch.cat([
            torch.roll(u, (1, 0), (-2, -1)), u, torch.roll(u, (-1, 0), (-2, -1)),
            torch.roll(u_jp, (1, 0), (-2, -1)), u_jp, torch.roll(u_jp, (-1, 0), (-2, -1)),
        ], dim=1)
        o_fy = 0.5 * (u_oth + torch.roll(u_oth, (0, -1), (-2, -1)))
        v_fy = 0.5 * (V + torch.roll(V, (0, -1), (-2, -1)))
        fy_in = torch.cat([zy, o_fy, v_fy], dim=1).permute(0, 2, 3, 1)
        Fy = (self.net(fy_in) * zy.permute(0, 2, 3, 1)).sum(-1, keepdim=True).permute(0, 3, 1, 2)

        return (Fx - torch.roll(Fx, (1, 0), (-2, -1))) + (Fy - torch.roll(Fy, (0, 1), (-2, -1)))

    def forward(self, psi_ri: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        vb = V.expand(psi_ri.shape[0], -1, -1, -1)
        rr = self._comp_flux(psi_ri[:, 0:1], psi_ri[:, 1:2], vb)
        ri = self._comp_flux(psi_ri[:, 1:2], psi_ri[:, 0:1], vb)
        return torch.cat([rr, ri], dim=1)


class PDENet2DSNLSE(nn.Module):
    """Learnable 3x3 derivative filter bank (12 filters on Re/Im) + V -> MLP (652 real DOF >= 417)."""

    def __init__(self, hidden: int = 14) -> None:
        super().__init__()
        self.filters = nn.Conv2d(2, 12, kernel_size=3, padding=0, bias=False)
        base_k = torch.tensor([
            [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
            [[0, 0, 0], [-0.5, 0, 0.5], [0, 0, 0]],
            [[0, -0.5, 0], [0, 0, 0], [0, 0.5, 0]],
            [[0, 0, 0], [1, -2, 1], [0, 0, 0]],
            [[0, 1, 0], [0, -2, 0], [0, 1, 0]],
            [[0.25, 0, -0.25], [0, 0, 0], [-0.25, 0, 0.25]],
        ], dtype=torch.float32)
        with torch.no_grad():
            self.filters.weight.zero_()
            self.filters.weight[:6, 0].copy_(base_k)
            self.filters.weight[6:, 1].copy_(base_k)
        self.mlp = nn.Sequential(nn.Linear(13, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2))
        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, psi_ri: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        vb = V.expand(psi_ri.shape[0], -1, -1, -1)
        f = self.filters(F.pad(psi_ri, (1, 1, 1, 1), mode="circular"))
        feats = torch.cat([f, vb], dim=1).permute(0, 2, 3, 1)
        return self.mlp(feats).permute(0, 3, 1, 2).contiguous()


class DeepONet2DSNLSE(nn.Module):
    """2D DeepONet mapping [Re, Im, V] with 3x3 pooling -> [Re H, Im H] (419 real DOF >= 417)."""

    def __init__(self, pool_size: int = 3, hidden: int = 6, p: int = 5) -> None:
        super().__init__()
        self.p = p
        self.pool = nn.AdaptiveAvgPool2d((pool_size, pool_size))
        self.branch = nn.Sequential(
            nn.Linear(3 * pool_size * pool_size, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2 * p),
        )
        self.trunk = nn.Sequential(
            nn.Linear(2, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, p),
        )
        self.bias = nn.Parameter(torch.zeros(2))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.zeros_(self.branch[-1].weight)
        nn.init.zeros_(self.branch[-1].bias)
        self.register_buffer("_coords", torch.empty(0), persistent=False)

    def forward(self, psi_ri: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        b, _, h, w = psi_ri.shape
        x = torch.cat([psi_ri, V.expand(b, -1, -1, -1)], dim=1)
        sensors = self.pool(x).reshape(b, -1)
        br = self.branch(sensors).view(b, 2, self.p)
        if self._coords.numel() != h * w * 2 or self._coords.device != x.device:
            axes = [torch.arange(n, device=x.device, dtype=x.dtype) / n for n in (h, w)]
            g0, g1 = torch.meshgrid(*axes, indexing="ij")
            self._coords = torch.stack([g0.reshape(-1), g1.reshape(-1)], dim=1)
        tr = self.trunk(self._coords)
        return (torch.einsum("bcp,np->bcn", br, tr) + self.bias.view(1, 2, 1)).view(b, 2, h, w)


class Global2DAdapter(nn.Module):
    def __init__(self, core: nn.Module) -> None:
        super().__init__()
        self.core = core

    def forward(self, psi_ri: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        return self.core(torch.cat([psi_ri, V.expand(psi_ri.shape[0], -1, -1, -1)], dim=1))


def build_model(kind: str, device: torch.device) -> nn.Module:
    if kind in ("lgno_fold", "lgno_unfolded", "lgno_dynbias", "dynamic_filter", "stencil_net", "loinn", "local_mlp"):
        return SNLSELocal(kind).to(device)
    if kind == "barsinai_flux":
        return BarSinaiConservativeFlux2DSNLSE(hidden=14).to(device)
    if kind == "pdenet":
        return PDENet2DSNLSE(hidden=14).to(device)
    if kind == "deeponet":
        return DeepONet2DSNLSE(pool_size=3, hidden=6, p=5).to(device)
    if kind == "gno":
        core = MatchedGNO(3, 2, hidden=6, layers=2, ndim=2)
    elif kind == "fno":
        core = MatchedFNO(3, 2, hidden=5, modes=2, depth=2, ndim=2, use_grid=False)
    elif kind == "cno":
        core = MatchedCNO(3, 2, hidden=4, depth=2, ndim=2)
    else:
        raise ValueError(kind)
    nn.init.zeros_(core.proj.weight)
    nn.init.zeros_(core.proj.bias)
    return Global2DAdapter(core).to(device)


def run_ols_baselines(
    ols_keys: list[str],
    V: np.ndarray,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_fut: np.ndarray,
    y_fut: np.ndarray,
    x_un: np.ndarray,
    y_un: np.ndarray,
    x_oo: np.ndarray,
    y_oo: np.ndarray,
    true_rk4: np.ndarray,
) -> dict:
    amp_tr = np.sqrt(x_tr[:, 0] ** 2 + x_tr[:, 1] ** 2)
    knots = np.linspace(0.0, float(np.percentile(amp_tr, 99.5)) * 1.15, 16)
    kdx = knots[1] - knots[0]

    def build_ols_snlse(xri: np.ndarray, key: str) -> np.ndarray:
        u_self = np.concatenate([xri[:, 0], xri[:, 1]], axis=0)
        u_oth = np.concatenate([xri[:, 1], xri[:, 0]], axis=0)
        z9 = np.stack([np.roll(u_self, (-dy, -dx), (-2, -1)) for dy, dx in OFFSETS_9], axis=-1)
        Vb = np.broadcast_to(V[None, ..., None], (*u_self.shape, 1))
        uc = u_self[..., None]
        uo = u_oth[..., None]
        if key == "ols_linear_9pt":
            return z9.reshape(-1, 9)
        if key == "ols_linear_9pt_plus_V":
            return np.concatenate([z9, uc * Vb], axis=-1).reshape(-1, 10)
        if key == "ols_quad_11":
            return _poly_features_np(np.concatenate([z9, uo, Vb], axis=-1).reshape(-1, 11), 2)
        if key == "ols_cubic_11":
            return _poly_features_np(np.concatenate([z9, uo, Vb], axis=-1).reshape(-1, 11), 3)
        amp2 = uc ** 2 + uo ** 2
        if key == "ols_phase_equiv_cubic":
            return np.concatenate([z9, uc * Vb, amp2 * uc], axis=-1).reshape(-1, 11)
        if key == "ols_phase_equiv_quintic":
            return np.concatenate([z9, uc * Vb, amp2 * uc, (amp2 ** 2) * uc], axis=-1).reshape(-1, 12)
        if key == "spline_phase_equiv_26":
            r_clip = np.clip(np.sqrt(amp2)[..., 0], knots[0], knots[-1])
            hat = np.maximum(0.0, 1.0 - np.abs(r_clip[..., None] - knots) / kdx)
            return np.concatenate([z9, uc * Vb, hat * uc], axis=-1).reshape(-1, 10 + len(knots))
        raise ValueError(key)

    def _apply_H(W: np.ndarray, key: str, psi_ri: np.ndarray) -> np.ndarray:
        A = build_ols_snlse(psi_ri, key)
        b = psi_ri.shape[0]
        out = (A @ W).reshape(2 * b, V.shape[0], V.shape[1])
        return np.stack([out[:b], out[b:]], axis=1)

    Ytr_f = np.concatenate([y_tr[:, 0], y_tr[:, 1]], axis=0).reshape(-1, 1)
    psi0_un = true_rk4[:, 0]
    mass0_un = np.sum(psi0_un[:, 0] ** 2 + psi0_un[:, 1] ** 2, axis=(-2, -1))
    zero_in = np.zeros((1, 2, V.shape[0], V.shape[1]), dtype=np.float64)

    res = {}
    for key in ols_keys:
        Atr = build_ols_snlse(x_tr, key)
        W = _solve_lstsq(Atr, Ytr_f, ridge=1e-8)
        fut_l2 = rel_l2(_apply_H(W, key, x_fut), y_fut)
        un_l2 = rel_l2(_apply_H(W, key, x_un), y_un)
        oo_l2 = rel_l2(_apply_H(W, key, x_oo), y_oo)
        zero_rms = float(np.sqrt(np.mean(_apply_H(W, key, zero_in) ** 2)))

        cur = psi0_un.copy()
        traj = [cur.copy()]
        fin = True
        for _ in range(80):
            def rhs_ols(p):
                hp = _apply_H(W, key, p)
                return np.stack([hp[:, 1], -hp[:, 0]], axis=1)
            k1 = rhs_ols(cur)
            k2 = rhs_ols(cur + 0.5 * DT * k1)
            k3 = rhs_ols(cur + 0.5 * DT * k2)
            k4 = rhs_ols(cur + DT * k3)
            cur = cur + (DT / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not np.isfinite(cur).all() or np.max(np.abs(cur)) > 1e4:
                fin = False
                break
            traj.append(cur.copy())
        rl2, mdrift = None, None
        if fin:
            t_arr = np.stack(traj, axis=1)
            rl2 = rel_l2(t_arr[:, 1:], true_rk4[:, 1:])
            massT = np.sum(t_arr[:, -1, 0] ** 2 + t_arr[:, -1, 1] ** 2, axis=(-2, -1))
            mdrift = float(np.max(np.abs(massT / mass0_un - 1.0)))
        res[key] = {
            "dof": int(W.size),
            "future_80_l2": fut_l2,
            "unseen_4ic_l2": un_l2,
            "ood_l2": oo_l2,
            "rk4_complete": fin,
            "rk4_l2": rl2,
            "mass_drift": mdrift,
            "zero_rms": zero_rms,
        }
        r_str = f"{rl2:.4f}" if fin else "BLOWUP"
        print(f"[SNLSE-OLS] {key:24s} dof={W.size:3d} fut={fut_l2:.4f} unseen={un_l2:.4f} ood={oo_l2:.4f} rk4={r_str} zero={zero_rms:.2e}", flush=True)
    return res


def parse_models_arg(arg: str) -> tuple[list[str], list[str]]:
    tokens = [m.strip() for m in arg.split(",") if m.strip()]
    if not tokens or "all" in tokens:
        return list(OLS_KEYS), list(NEURAL_KEYS)
    ols_sel: list[str] = []
    nn_sel: list[str] = []
    for tok in tokens:
        if tok == "ols":
            ols_sel.extend(OLS_KEYS)
        elif tok == "neural":
            nn_sel.extend(NEURAL_KEYS)
        elif tok in OLS_KEYS:
            ols_sel.append(tok)
        elif tok in NEURAL_KEYS or tok == "dynamic_filter":
            nn_sel.append("lgno_dynbias" if tok == "dynamic_filter" else tok)
        else:
            raise ValueError(f"Unknown model key '{tok}'. Choose from {OLS_KEYS + NEURAL_KEYS + ['all', 'ols', 'neural']}.")
    return list(dict.fromkeys(ols_sel)), list(dict.fromkeys(nn_sel))


def main() -> None:
    parser = argparse.ArgumentParser(description="Case 10: Run 2D SNLSE 16-method benchmark.")
    parser.add_argument(
        "--models",
        type=str,
        default="all",
        help="Comma-separated model keys, 'ols', 'neural', or 'all' (default: all 16 models).",
    )
    parser.add_argument("--ood-amp", type=float, default=1.3, help="Amplitude multiplier for OOD evaluation.")
    parser.add_argument("--restarts", type=int, default=3, help="Adam restarts selected by training MSE before L-BFGS.")
    parser.add_argument("--low-amp", action="store_true", help="Also evaluate weak-field amplitudes (0.2x, 0.1x, 0.05x, 0.01x) and zero-calibrated dynbias.")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    ols_sel, nn_sel = parse_models_arg(args.models)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    V, x_tr, y_tr, x_fut, y_fut, x_un, y_un, x_oo, y_oo, true_rk4 = gen_snlse_2d_data(n=24, ood_amp=args.ood_amp)

    out: dict[str, object] = {"ood_amp": args.ood_amp, "restarts": args.restarts, "seeds": args.seeds}
    if ols_sel:
        out["ols"] = run_ols_baselines(ols_sel, V, x_tr, y_tr, x_fut, y_fut, x_un, y_un, x_oo, y_oo, true_rk4)

    neural_res = {}
    if nn_sel:
        for k in nn_sel:
            assert real_dof(build_model(k, device)) >= 417
        Vt = torch.tensor(V[None, None], dtype=torch.float64, device=device)
        xtr_t = torch.tensor(x_tr, dtype=torch.float64, device=device)
        ytr_t = torch.tensor(y_tr, dtype=torch.float64, device=device)
        xfu_t = torch.tensor(x_fut, dtype=torch.float64, device=device)
        xun_t = torch.tensor(x_un, dtype=torch.float64, device=device)
        xoo_t = torch.tensor(x_oo, dtype=torch.float64, device=device)
        psi0_t = torch.tensor(true_rk4[:, 0], dtype=torch.float64, device=device)
        zero_t = torch.zeros((1, 2, 24, 24), dtype=torch.float64, device=device)
        norm_y = ytr_t.square().mean()
        mass0_un = np.sum(true_rk4[:, 0, 0] ** 2 + true_rk4[:, 0, 1] ** 2, axis=(-2, -1))

        for key in nn_sel:
            futs, uns, oos, zres, rks, mds, secs = [], [], [], [], [], [], []
            low_amp_raw: dict[str, list[float]] = {str(a): [] for a in (0.2, 0.1, 0.05, 0.01)}
            low_amp_zcal: dict[str, list[float]] = {str(a): [] for a in (1.0, 0.2, 0.1, 0.05, 0.01)}
            low_amp_rk4_raw: list[float] = []
            low_amp_md_raw: list[float] = []
            low_amp_rk4_zcal: list[float] = []
            low_amp_md_zcal: list[float] = []
            low_sets = (
                {str(a): gen_snlse_2d_data(n=24, ood_amp=a)[7:9] for a in (0.2, 0.1, 0.05, 0.01)}
                if args.low_amp
                else {}
            )
            if args.low_amp:
                # Reference 200-step 0.1x amplitude weak-field RK4 trajectory (T=1.0)
                k1_w = 2.0 * np.pi * np.fft.fftfreq(24, d=(2.0 * np.pi) / 24)
                KX_w, KY_w = np.meshgrid(k1_w, k1_w, indexing="ij")
                K2_w = KX_w ** 2 + KY_w ** 2
                p0_w = 0.1 * (true_rk4[:, 0, 0] + 1j * true_rk4[:, 0, 1])
                c_w = p0_w.copy()
                tr_w = [np.stack([c_w.real, c_w.imag], axis=1)]
                for _ in range(200):
                    def _dw(p):
                        out_w = []
                        for bi in range(p.shape[0]):
                            pb = p[bi]
                            lap_w = np.fft.ifft2(-K2_w * np.fft.fft2(pb))
                            d_w = np.abs(pb) ** 2
                            out_w.append(-1j * (-KAPPA * lap_w + (V + G_NL * d_w / (1.0 + SIG_NL * d_w)) * pb))
                        return np.stack(out_w, axis=0)
                    k1r = _dw(c_w); k2r = _dw(c_w + 0.5 * DT * k1r); k3r = _dw(c_w + 0.5 * DT * k2r); k4r = _dw(c_w + DT * k3r)
                    c_w = c_w + (DT / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
                    tr_w.append(np.stack([c_w.real, c_w.imag], axis=1))
                true_rk4_01 = np.stack(tr_w, axis=1)
                psi0_01_t = torch.tensor(true_rk4_01[:, 0], dtype=torch.float64, device=device)
                mass0_01 = np.sum(true_rk4_01[:, 0, 0] ** 2 + true_rk4_01[:, 0, 1] ** 2, axis=(-2, -1))
            dof = 0
            for seed in args.seeds:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.monotonic()
                best_state = None
                best_tr_l = float("inf")
                for r in range(args.restarts):
                    init_seed = seed + 100 * r
                    torch.manual_seed(init_seed)
                    np.random.seed(init_seed)
                    cand = build_model(key, device).double().train()
                    dof = real_dof(cand)
                    opt = torch.optim.Adam(cand.parameters(), lr=5e-3)
                    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-3, total_steps=2500)
                    for _ in range(2500):
                        opt.zero_grad(set_to_none=True)
                        loss = (cand(xtr_t, Vt) - ytr_t).square().mean() / norm_y
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0)
                        opt.step()
                        sched.step()
                    with torch.no_grad():
                        tr_l = float(((cand(xtr_t, Vt) - ytr_t).square().mean() / norm_y).item())
                    if np.isfinite(tr_l) and tr_l < best_tr_l:
                        best_tr_l = tr_l
                        best_state = {k: v.detach().clone() for k, v in cand.state_dict().items()}
                model = build_model(key, device).double().train()
                assert best_state is not None
                model.load_state_dict(best_state)
                pre = {k: v.detach().clone() for k, v in model.state_dict().items()}
                pre_l = best_tr_l
                opt_l = torch.optim.LBFGS(
                    model.parameters(), lr=1.0, max_iter=200, history_size=50,
                    line_search_fn="strong_wolfe", tolerance_grad=1e-11, tolerance_change=1e-13,
                )
                def cl():
                    opt_l.zero_grad(set_to_none=True)
                    l = (model(xtr_t, Vt) - ytr_t).square().mean() / norm_y
                    l.backward()
                    return l
                try:
                    opt_l.step(cl)
                    with torch.no_grad():
                        post_l = float(((model(xtr_t, Vt) - ytr_t).square().mean() / norm_y).item())
                    if not np.isfinite(post_l) or post_l > pre_l:
                        model.load_state_dict(pre)
                except Exception:
                    model.load_state_dict(pre)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                secs.append(time.monotonic() - t0)

                model.eval()
                with torch.no_grad():
                    futs.append(rel_l2(model(xfu_t, Vt).cpu().numpy(), y_fut))
                    uns.append(rel_l2(model(xun_t, Vt).cpu().numpy(), y_un))
                    oos.append(rel_l2(model(xoo_t, Vt).cpu().numpy(), y_oo))
                    zres.append(float(model(zero_t, Vt).square().mean().sqrt().item()))
                    cur = psi0_t.clone()
                    traj = [cur.cpu().numpy()]
                    fin = True
                    for _ in range(80):
                        def r(p):
                            hp = model(p, Vt)
                            return torch.cat([hp[:, 1:2], -hp[:, 0:1]], dim=1)
                        k1 = r(cur)
                        k2 = r(cur + 0.5 * DT * k1)
                        k3 = r(cur + 0.5 * DT * k2)
                        k4 = r(cur + DT * k3)
                        cur = cur + (DT / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                        if not torch.isfinite(cur).all() or float(cur.abs().max().item()) > 1e4:
                            fin = False
                            break
                        traj.append(cur.cpu().numpy())
                    rl2, md = None, None
                    if fin:
                        t_arr = np.stack(traj, axis=1)
                        rl2 = rel_l2(t_arr[:, 1:], true_rk4[:, 1:])
                        massT = np.sum(t_arr[:, -1, 0] ** 2 + t_arr[:, -1, 1] ** 2, axis=(-2, -1))
                        md = float(np.max(np.abs(massT / mass0_un - 1.0)))
                    rks.append(rl2)
                    mds.append(md)
                    if args.low_amp:
                        z0_out = model(zero_t, Vt)
                        for a_str, (xa, ya) in low_sets.items():
                            xt_a = torch.tensor(xa, dtype=torch.float64, device=device)
                            pa = model(xt_a, Vt)
                            low_amp_raw[a_str].append(rel_l2(pa.cpu().numpy(), ya))
                            low_amp_zcal[a_str].append(rel_l2((pa - z0_out).cpu().numpy(), ya))
                        low_amp_zcal["1.0"].append(rel_l2((model(xun_t, Vt) - z0_out).cpu().numpy(), y_un))
                        # 200-step 0.1x amplitude weak-field RK4 rollout (T=1.0)
                        for zcal_flag, rl_list, md_list in [(False, low_amp_rk4_raw, low_amp_md_raw), (True, low_amp_rk4_zcal, low_amp_md_zcal)]:
                            cw = psi0_01_t.clone()
                            tw = [cw.cpu().numpy()]
                            for _ in range(200):
                                def rw(p):
                                    hp = model(p, Vt) - (z0_out if zcal_flag else 0.0)
                                    return torch.cat([hp[:, 1:2], -hp[:, 0:1]], dim=1)
                                k1 = rw(cw); k2 = rw(cw + 0.5 * DT * k1); k3 = rw(cw + 0.5 * DT * k2); k4 = rw(cw + DT * k3)
                                cw = cw + (DT / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                                tw.append(cw.cpu().numpy())
                            ta = np.stack(tw, axis=1)
                            rl_list.append(rel_l2(ta[:, 1:], true_rk4_01[:, 1:]))
                            mT = np.sum(ta[:, -1, 0] ** 2 + ta[:, -1, 1] ** 2, axis=(-2, -1))
                            md_list.append(float(np.max(np.abs(mT / mass0_01 - 1.0))))

            fin_r = [r for r in rks if r is not None]
            fin_m = [m for m in mds if m is not None]
            neural_res[key] = {
                "dof": dof,
                "future_80_l2": summarize(futs),
                "unseen_4ic_l2": summarize(uns),
                "ood_l2": summarize(oos),
                "zero_state_rms": summarize(zres),
                "rk4_complete": len(fin_r),
                "rk4_n": len(args.seeds),
                "rk4_l2": summarize(fin_r) if len(fin_r) == len(args.seeds) else None,
                "mass_drift": summarize(fin_m) if len(fin_m) == len(args.seeds) else None,
                "train_sec": summarize(secs),
            }
            if args.low_amp:
                neural_res[key]["low_amp"] = {a: summarize(v) for a, v in low_amp_raw.items()}
                neural_res[key]["low_amp_zcal"] = {a: summarize(v) for a, v in low_amp_zcal.items()}
                neural_res[key]["low_amp_01x_rk4_200"] = {"raw_l2": summarize(low_amp_rk4_raw), "raw_md": summarize(low_amp_md_raw),
                                                          "zcal_l2": summarize(low_amp_rk4_zcal), "zcal_md": summarize(low_amp_md_zcal)}
            r_str = f"{np.mean(fin_r):.4f}" if len(fin_r) == len(args.seeds) else f"{len(fin_r)}/{len(args.seeds)}"
            print(
                f"[SNLSE-NN]  {key:15s} dof={dof:3d} fut={neural_res[key]['future_80_l2']['mean']:.4f} "
                f"unseen={neural_res[key]['unseen_4ic_l2']['mean']:.4f} "
                f"ood={neural_res[key]['ood_l2']['mean']:.4f} rk4={r_str} "
                f"zero={neural_res[key]['zero_state_rms']['mean']:.2e} t={neural_res[key]['train_sec']['mean']:.1f}s",
                flush=True,
            )
    out["neural"] = neural_res
    out_file = args.output / "summary.json"
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
