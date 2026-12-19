"""Case 10: 3D Discrete Graph Schrodinger (16^3) -- Pure Prior-Free LGNO (NO +V*psi) vs 6 >=DOF Baselines.

Evaluates strictly held-out future frames 1,000-4,999 across 5 seeds [42..46].
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "3D Spectral Schrodinger"))

from aligned_baseline_common import LocalPatchMLP  # noqa: E402
from matched_baselines_common import real_dof  # noqa: E402
import schrodinger_3d_core as s3d  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [42, 43, 44, 45, 46]
METHODS = ["lgno", "gno", "mlpconv", "loinn", "cno", "fno", "deeponet"]


class PureFoldedLGNO3D7pt(nn.Module):
    """Prior-free component-folded 7-pt 3D LGNO (927 DOF): V enters coefficient net, NO hardcoded +V*psi."""

    def __init__(self, hidden: int = 23) -> None:
        super().__init__()
        self.offs = [(0, 0, 0), (-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]
        self.net = nn.Sequential(nn.Linear(8, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 7))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def _ext(self, f: torch.Tensor) -> torch.Tensor:
        return torch.stack([torch.roll(f, shifts=o, dims=(-3, -2, -1)) for o in self.offs], dim=-1)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        zr, zi = self._ext(u[:, 0]), self._ext(u[:, 1])
        vc = u[:, 2].unsqueeze(-1)
        cr = self.net(torch.cat([zr, vc], dim=-1))
        ci = self.net(torch.cat([zi, vc], dim=-1))
        return torch.stack([(cr * zr).sum(-1), (ci * zi).sum(-1)], dim=1)


class Wrap3DFromU(nn.Module):
    def __init__(self, core: nn.Module) -> None:
        super().__init__()
        self.core = core

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.core(u[:, :2], u[:, 2])


class WidenedGNO3D(nn.Module):
    def __init__(self, hidden: int = 9) -> None:
        super().__init__()
        self.offsets = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
        self.register_buffer("d_buf", torch.tensor(self.offsets, dtype=torch.float32).view(6, 1, 3, 1, 1, 1))
        self.lift = nn.Conv3d(3, hidden, 1)
        self.msgs = nn.ModuleList([nn.Sequential(nn.Conv3d(2 * hidden + 3, hidden, 1), nn.SiLU(), nn.Conv3d(hidden, hidden, 1)) for _ in range(2)])
        self.upds = nn.ModuleList([nn.Sequential(nn.Conv3d(2 * hidden, hidden, 1), nn.SiLU(), nn.Conv3d(hidden, hidden, 1)) for _ in range(2)])
        self.proj = nn.Conv3d(hidden, 2, 1)

    def forward(self, psi_ri: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        b = psi_ri.shape[0]
        h = self.lift(torch.cat([psi_ri, V.expand(b, -1, -1, -1).unsqueeze(1)], dim=1))
        for msg, upd in zip(self.msgs, self.upds):
            ms = [msg(torch.cat([h, torch.roll(h, shifts=off, dims=(2, 3, 4)), self.d_buf[i].expand(b, 3, 16, 16, 16)], dim=1)) for i, off in enumerate(self.offsets)]
            h = F.silu(h + upd(torch.cat([h, torch.stack(ms, dim=0).mean(dim=0)], dim=1)))
        return self.proj(h)


class WidenedFNO3D(nn.Module):
    def __init__(self, w: int = 6, m: int = 2) -> None:
        super().__init__()
        self.lift = nn.Conv3d(3, w, 1)
        self.w1, self.w2 = nn.Conv3d(w, w, 1), nn.Conv3d(w, w, 1)
        self.spec1 = nn.Parameter(torch.randn(w, w, m, m, m, dtype=torch.cfloat) * 0.04)
        self.spec2 = nn.Parameter(torch.randn(w, w, m, m, m, dtype=torch.cfloat) * 0.04)
        self.proj = nn.Conv3d(w, 2, 1)

    def _spec3d(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = torch.fft.rfftn(x, dim=(-3, -2, -1))
        m = w.shape[-1]
        out = torch.zeros_like(xf)
        out[:, :, :m, :m, :m] = torch.einsum("bcxyz,cdxyz->bdxyz", xf[:, :, :m, :m, :m], w)
        return torch.fft.irfftn(out, s=x.shape[-3:], dim=(-3, -2, -1))

    def forward(self, psi_ri: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        b = psi_ri.shape[0]
        h = self.lift(torch.cat([psi_ri, V.expand(b, -1, -1, -1).unsqueeze(1)], dim=1))
        h = F.gelu(self._spec3d(h, self.spec1) + self.w1(h))
        return self.proj(self._spec3d(h, self.spec2) + self.w2(h))


def summarize(vals: list[float]) -> dict[str, object]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0)), "median": float(np.median(arr)), "values": [float(v) for v in vals]}


def main() -> None:
    parser = argparse.ArgumentParser(description="3D Discrete Graph Schrodinger (prior-free LGNO, 5 seeds, held-out frames 1000-4999).")
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--test-data", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    tr = torch.load(args.train_data, map_location="cpu", weights_only=False)
    te = torch.load(args.test_data, map_location="cpu", weights_only=False)
    u_tr = tr["u"][0].permute(4, 0, 1, 2, 3).contiguous().float().to(DEVICE)
    f_tr = tr["f"][0].permute(4, 0, 1, 2, 3).contiguous().float().to(DEVICE)
    u_te = te["u"][0].permute(4, 0, 1, 2, 3).contiguous().float()
    f_te_d = te["f"][0].permute(4, 0, 1, 2, 3).contiguous().double()
    norm_all, norm_fut = float(torch.norm(f_te_d)), float(torch.norm(f_te_d[1000:]))

    builders = {
        "lgno":     lambda: PureFoldedLGNO3D7pt(hidden=23),                        # 927 DOF (pure prior-free)
        "deeponet": lambda: Wrap3DFromU(s3d.Spec3D_Extra("deeponet")),             # 996 DOF
        "cno":      lambda: Wrap3DFromU(s3d.Spec3D_Extra("cno")),                  # 1,004 DOF
        "mlpconv":  lambda: LocalPatchMLP(3, 2, hidden=11, ndim=3, depth=3),       # 1,058 DOF
        "loinn":    lambda: LocalPatchMLP(3, 2, hidden=10, ndim=3, depth=4),       # 1,062 DOF
        "gno":      lambda: Wrap3DFromU(WidenedGNO3D(hidden=9)),                   # 1,154 DOF
        "fno":      lambda: Wrap3DFromU(WidenedFNO3D(w=6, m=2)),                   # 1,274 DOF
    }

    bs = 32
    total_steps = args.epochs * ((len(u_tr) + bs - 1) // bs)
    out = {"seeds": args.seeds, "methods": {}}
    for key in args.methods:
        all5k, fut4k, secs = [], [], []
        dof = 0
        for seed in args.seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            m = builders[key]().to(DEVICE)
            dof = real_dof(m)
            opt = torch.optim.Adam(m.parameters(), lr=1e-2)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-2, total_steps=total_steps)
            best_loss, best_state = float("inf"), None
            t0 = time.monotonic()
            for _ in range(args.epochs):
                m.train()
                perm = torch.randperm(len(u_tr), device=DEVICE)
                ep_loss = 0.0
                for st in range(0, len(u_tr), bs):
                    idx = perm[st : st + bs]
                    opt.zero_grad(set_to_none=True)
                    loss = (m(u_tr[idx]) - f_tr[idx]).square().mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    ep_loss += float(loss.item()) * len(idx)
                ep_loss /= len(u_tr)
                if ep_loss < best_loss:
                    best_loss = ep_loss
                    best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            secs.append(time.monotonic() - t0)
            if best_state is not None:
                m.load_state_dict(best_state)
            m.eval()
            preds = []
            with torch.no_grad():
                for st in range(0, len(u_te), 128):
                    preds.append(m(u_te[st : st + 128].to(DEVICE)).cpu())
            p_d = torch.cat(preds, dim=0).double()
            all5k.append(float(torch.norm(p_d - f_te_d) / norm_all))
            fut4k.append(float(torch.norm(p_d[1000:] - f_te_d[1000:]) / norm_fut))
        out["methods"][key] = {"dof": dof, "future_4000_l2": summarize(fut4k), "all_5000_l2": summarize(all5k), "train_sec": summarize(secs)}
        print(f"[Disc3D] {key:9s} dof={dof:4d} fut4k={out['methods'][key]['future_4000_l2']['mean']:.5f}({out['methods'][key]['future_4000_l2']['std']:.5f})", flush=True)

    (args.output / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
