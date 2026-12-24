"""1D and 2D Analytic Laplacian Stencil Recovery & 7-Method Parameter-Matched Benchmark.

Uses float64 Adam warmup + L-BFGS to evaluate:
  - 1D N=64, M=64 and 2D N=32, M=32 parameter-matched 7-method cohorts
  - Stencil recovery h^2 * G^theta / kappa vs classical FD weights
  - Exact derivative-moment projection (5-pt 1D LGNO) and zero-shot cross-grid transfer
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from matched_baselines_common import (  # noqa: E402
    MatchedCNO,
    MatchedDeepONet,
    MatchedFNO,
    MatchedGNO,
    MatchedLGNO,
    MatchedLOINN,
    MatchedMLP,
    real_dof,
)

KAPPA = 0.1
SEEDS = [42, 43, 44, 45, 46]


def gen_1d_fields(seeds: list[int], n: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.arange(n, dtype=np.float64) / n
    us, ys = [], []
    for s in seeds:
        rng = np.random.default_rng(s)
        a = rng.normal(size=4) / (np.arange(1, 5) ** 2)
        b = rng.normal(size=4) / (np.arange(1, 5) ** 2)
        u = np.full(n, 0.15, dtype=np.float64)
        d2 = np.zeros(n, dtype=np.float64)
        for k, (ak, bk) in enumerate(zip(a, b), 1):
            w = 2.0 * np.pi * k
            u += ak * np.cos(w * x) + bk * np.sin(w * x)
            d2 += -(w ** 2) * (ak * np.cos(w * x) + bk * np.sin(w * x))
        us.append(u)
        ys.append(KAPPA * d2)
    return np.stack(us), np.stack(ys)


def gen_2d_fields(seeds: list[int], n: int) -> tuple[np.ndarray, np.ndarray]:
    g = np.arange(n, dtype=np.float64) / n
    X, Y = np.meshgrid(g, g, indexing="ij")
    modes = [(1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2), (2, 1), (1, 2)]
    us, ys = [], []
    for s in seeds:
        rng = np.random.default_rng(s)
        u = np.full((n, n), 0.15, dtype=np.float64)
        lap = np.zeros((n, n), dtype=np.float64)
        for kx, ky in modes:
            scale = 1.0 / (kx * kx + ky * ky)
            a, b = rng.normal() * scale, rng.normal() * scale
            ang = 2.0 * np.pi * (kx * X + ky * Y)
            w2 = (2.0 * np.pi) ** 2 * (kx * kx + ky * ky)
            u += a * np.cos(ang) + b * np.sin(ang)
            lap += -w2 * (a * np.cos(ang) + b * np.sin(ang))
        us.append(u)
        ys.append(KAPPA * lap)
    return np.stack(us), np.stack(ys)


class MomentLGNO1D(nn.Module):
    """5-pt 1D LGNO with exact 0th, 1st, and 2nd derivative-moment projection."""

    def __init__(self, hidden: int = 4):
        super().__init__()
        self.k = 5
        self.net = nn.Sequential(
            nn.Linear(5, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 5),
        ).double()
        r = torch.arange(-2, 3, dtype=torch.float64)
        A = torch.stack([torch.ones_like(r), r, r ** 2], dim=0)
        self.register_buffer("A", A)
        self.register_buffer("P", torch.linalg.pinv(A))
        self.register_buffer("target_mom", torch.tensor([0.0, 0.0, 2.0], dtype=torch.float64))

    def patches(self, u: torch.Tensor) -> torch.Tensor:
        return torch.stack([torch.roll(u, -j, dims=-1) for j in range(-2, 3)], dim=-1)

    def coeffs_from_z(self, z: torch.Tensor) -> torch.Tensor:
        c = self.net(z)
        return c + (self.target_mom - c @ self.A.T) @ self.P.T

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.patches(x[:, 0])
        return (self.coeffs_from_z(z) * z).sum(-1).unsqueeze(1)


class UnprojLGNO5_1D(nn.Module):
    """5-pt 1D LGNO without derivative-moment projection (control decoupling width from projection)."""

    def __init__(self, hidden: int = 4):
        super().__init__()
        self.k = 5
        self.net = nn.Sequential(
            nn.Linear(5, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 5),
        ).double()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.stack([torch.roll(x[:, 0], -j, dims=-1) for j in range(-2, 3)], dim=-1)
        return (self.net(z) * z).sum(-1).unsqueeze(1)


def build_matched(dim: int, method: str) -> nn.Module:
    if dim == 1:
        if method == "lgno":
            return MatchedLGNO(1, 1, hidden=4, ndim=1).double()
        if method == "lgno5_unproj":
            return UnprojLGNO5_1D(hidden=4)
        if method == "moment5":
            return MomentLGNO1D(hidden=4)
        if method == "mlp":
            return MatchedMLP(1, 1, hidden=5, ndim=1).double()
        if method == "loinn":
            return MatchedLOINN(1, 1, hidden=4, ndim=1).double()
        if method == "fno":
            return MatchedFNO(1, 1, hidden=4, modes=2, depth=1, ndim=1).double()
        if method == "gno":
            return MatchedGNO(1, 1, hidden=3, layers=2, ndim=1).double()
        if method == "cno":
            return MatchedCNO(1, 1, hidden=2, depth=2, ndim=1).double()
        if method == "deeponet":
            return MatchedDeepONet(1, 1, pool_size=8, hidden=6, p=4, trunk_depth=2, ndim=1).double()
    if dim == 2:
        if method == "lgno":
            return MatchedLGNO(1, 1, hidden=8, ndim=2).double()
        if method == "mlp":
            return MatchedMLP(1, 1, hidden=10, ndim=2).double()
        if method == "loinn":
            return MatchedLOINN(1, 1, hidden=8, ndim=2).double()
        if method == "fno":
            return MatchedFNO(1, 1, hidden=5, modes=2, depth=1, ndim=2).double()
        if method == "gno":
            return MatchedGNO(1, 1, hidden=4, layers=2, ndim=2).double()
        if method == "cno":
            return MatchedCNO(1, 1, hidden=3, depth=2, ndim=2).double()
        if method == "deeponet":
            return MatchedDeepONet(1, 1, pool_size=4, hidden=8, p=4, trunk_depth=2, ndim=2).double()
    raise ValueError((dim, method))


def _fit_one(args: tuple[int, str, int, int, int]) -> dict:
    torch.set_num_threads(1)
    dim, method, n_grid, m_funcs, seed = args
    torch.manual_seed(seed)
    np.random.seed(seed)

    if dim == 1:
        u_tr, y_tr = gen_1d_fields(list(range(2000, 2000 + m_funcs)), n_grid)
        u_te, y_te = gen_1d_fields(list(range(5000, 5016)), n_grid)
        adam_steps, lbfgs_iter = 300, 400
    else:
        u_tr, y_tr = gen_2d_fields(list(range(3000, 3000 + m_funcs)), n_grid)
        u_te, y_te = gen_2d_fields(list(range(6000, 6016)), n_grid)
        adam_steps, lbfgs_iter = 250, 350

    ut = torch.tensor(u_tr, dtype=torch.float64).unsqueeze(1)
    yt = torch.tensor(y_tr, dtype=torch.float64).unsqueeze(1)
    scale = KAPPA * (n_grid ** 2)
    norm_y = yt.square().mean()
    model = build_matched(dim, method)

    t0 = time.monotonic()
    opt_a = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(adam_steps):
        opt_a.zero_grad(set_to_none=True)
        loss = (scale * model(ut) - yt).square().mean() / norm_y
        loss.backward()
        opt_a.step()

    opt_l = torch.optim.LBFGS(
        model.parameters(), lr=1.0, max_iter=lbfgs_iter, history_size=50,
        line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-14,
    )

    def closure():
        opt_l.zero_grad(set_to_none=True)
        loss = (scale * model(ut) - yt).square().mean() / norm_y
        loss.backward()
        return loss

    opt_l.step(closure)
    train_sec = round(time.monotonic() - t0, 3)

    model.eval()
    with torch.no_grad():
        pred = (scale * model(torch.tensor(u_te, dtype=torch.float64).unsqueeze(1))).squeeze(1).numpy()
        l2 = float(np.linalg.norm(pred - y_te) / np.linalg.norm(y_te))

        cross = None
        if dim == 1 and method in ("lgno", "lgno5_unproj", "moment5"):
            cross = {}
            for nt in (32, 64, 128, 256):
                uc, yc = gen_1d_fields(list(range(5000, 5016)), nt)
                pc = ((KAPPA * (nt ** 2)) * model(torch.tensor(uc, dtype=torch.float64).unsqueeze(1))).squeeze(1).numpy()
                cross[str(nt)] = float(np.linalg.norm(pc - yc) / np.linalg.norm(yc))

    return {
        "case": f"lap{dim}d",
        "m_funcs": m_funcs,
        "method": method,
        "seed": seed,
        "dof": real_dof(model),
        "train_sec": train_sec,
        "l2": l2,
        "cross_grid": cross,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="1D and 2D Analytic Laplacian L-BFGS benchmark.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    methods = ["lgno", "lgno5_unproj", "moment5", "mlp", "loinn", "cno", "gno", "fno", "deeponet"]
    jobs: list[tuple[int, str, int, int, int]] = []
    for m in methods:
        for s in SEEDS:
            jobs.append((1, m, 64, 64, s))
    for m in [x for x in methods if x not in ("moment5", "lgno5_unproj")]:
        for s in SEEDS:
            jobs.append((2, m, 32, 32, s))
    for m in ("lgno", "lgno5_unproj", "moment5"):
        for s in SEEDS:
            jobs.append((1, m, 64, 16, s))

    t0 = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(_fit_one, jobs))

    summary = []
    for dim in (1, 2):
        case_name = f"lap{dim}d"
        m_main = 64 if dim == 1 else 32
        for m in [x for x in methods if not (dim == 2 and x in ("moment5", "lgno5_unproj"))]:
            rs = [r for r in records if r["case"] == case_name and r["m_funcs"] == m_main and r["method"] == m]
            l2s = [r["l2"] for r in rs]
            ts = [r["train_sec"] for r in rs]
            row = {
                "case": case_name,
                "m_funcs": m_main,
                "method": m,
                "dof": rs[0]["dof"],
                "l2_mean": float(np.mean(l2s)),
                "l2_sd": float(np.std(l2s, ddof=0)),
                "train_sec_mean": float(np.mean(ts)),
            }
            summary.append(row)
            print(f"[{case_name} M={m_main}] {m:10s} dof={row['dof']:3d} l2={row['l2_mean']:.5f}+-{row['l2_sd']:.5f} time={row['train_sec_mean']:.2f}s")

    cross_grid_m16 = {}
    for m in ("lgno", "lgno5_unproj", "moment5"):
        rs = [r for r in records if r["case"] == "lap1d" and r["m_funcs"] == 16 and r["method"] == m]
        cross_grid_m16[m] = {
            "dof": rs[0]["dof"],
            "errors": {
                str(nt): {
                    "mean": float(np.mean([r["cross_grid"][str(nt)] for r in rs])),
                    "std": float(np.std([r["cross_grid"][str(nt)] for r in rs], ddof=0)),
                }
                for nt in (32, 64, 128, 256)
            },
        }

    out_file = args.output / "summary.json"
    out_file.write_text(
        json.dumps(
            {
                "elapsed_sec": round(time.monotonic() - t0, 2),
                "summary": summary,
                "cross_grid_m16": cross_grid_m16,
                "raw": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
