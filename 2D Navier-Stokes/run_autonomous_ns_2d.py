"""Case 6: Autonomous 2D Incompressible Navier-Stokes (Vorticity-Streamfunction, 32^2).

100% leakage-free autonomous RK4 benchmark:
  d_t omega = -(u * d_x + v * d_y) omega + nu * Lap(omega),  -Lap(psi) = omega,  (u,v) = curl^{-1}(omega).
Reference trajectories are generated via a 2/3-dealiased 2D Fourier pseudospectral solver + RK4.
During rollout, (u, v) is recovered via 2D FFT strictly from the CURRENT predicted omega at every stage.
Zero future frames and zero teacher forcing are used.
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

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from matched_baselines_common import MatchedCNO, MatchedDeepONet, MatchedFNO, MatchedGNO, real_dof  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [42, 43, 44, 45, 46]
OFFS_9 = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
METHODS = ["lgno", "mlpconv", "loinn", "gno", "cno", "fno", "deeponet"]


def rel_l2(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.linalg.norm(pred - target) / (np.linalg.norm(target) + 1e-20))


def summarize(vals: list[float]) -> dict[str, object]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0)), "median": float(np.median(arr)), "values": [float(v) for v in vals]}


def gen_ns2d_vorticity(n: int = 32, nu: float = 1e-3, dt: float = 0.01, steps: int = 200):
    k1 = np.fft.fftfreq(n, d=1.0 / n)
    KX, KY = np.meshgrid(k1, k1, indexing="ij")
    K2 = KX ** 2 + KY ** 2
    inv_K2 = np.where(K2 > 0, 1.0 / np.where(K2 > 0, K2, 1.0), 0.0)
    kmax = n // 3
    dealias = (np.abs(KX) <= kmax) & (np.abs(KY) <= kmax)

    def vel_from_w(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        psih = np.fft.fft2(w) * inv_K2
        return np.fft.ifft2(1j * KY * psih).real, np.fft.ifft2(-1j * KX * psih).real

    def rhs_spec(w: np.ndarray) -> np.ndarray:
        wh = np.fft.fft2(w)
        psih = wh * inv_K2
        u = np.fft.ifft2(1j * KY * psih).real
        v = np.fft.ifft2(-1j * KX * psih).real
        wx = np.fft.ifft2(1j * KX * wh).real
        wy = np.fft.ifft2(1j * KY * wh).real
        adv = np.fft.ifft2(np.fft.fft2(u * wx + v * wy) * dealias).real
        lap = np.fft.ifft2(-K2 * wh).real
        return -adv + nu * lap

    def make_ic(seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        wh = np.zeros((n, n), dtype=np.complex128)
        for kx in range(-3, 4):
            for ky in range(-3, 4):
                km2 = kx * kx + ky * ky
                if 1 <= km2 <= 9:
                    s = 1.0 / (km2 ** 0.75)
                    wh[kx % n, ky % n] = rng.normal(0.0, s) + 1j * rng.normal(0.0, s)
        w = np.fft.ifft2(wh).real
        w = w - w.mean()
        return w / (np.std(w) + 1e-12)

    def evolve(w0: np.ndarray, n_steps: int):
        w = w0.copy()
        states, rhs_list = [], []
        for _ in range(n_steps):
            u, v = vel_from_w(w)
            states.append(np.stack([w, u, v], axis=0))
            rhs_list.append(rhs_spec(w)[None])
            k1r = rhs_spec(w)
            k2r = rhs_spec(w + 0.5 * dt * k1r)
            k3r = rhs_spec(w + 0.5 * dt * k2r)
            k4r = rhs_spec(w + dt * k3r)
            w = w + (dt / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
        return np.stack(states, axis=0), np.stack(rhs_list, axis=0)

    st_tr, rh_tr = evolve(make_ic(100), steps)
    un_st, un_rh = [], []
    for s in [201, 202, 203, 204]:
        st, rh = evolve(make_ic(s), 100)
        un_st.append(st)
        un_rh.append(rh)
    return (
        st_tr[:100].astype(np.float32), rh_tr[:100].astype(np.float32),
        st_tr[100:].astype(np.float32), rh_tr[100:].astype(np.float32),
        np.stack(un_st, axis=0).astype(np.float32), np.stack(un_rh, axis=0).astype(np.float32),
        KX, KY, inv_K2,
    )


class LGNO2DNS(nn.Module):
    """Bias-free local stencil contraction (617 DOF): d_t omega = sum_j G_j(omega_stencil, u, v) * omega_j."""

    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(11, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 9))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x[:, 0]
        zw = torch.stack([torch.roll(w, shifts=(-dy, -dx), dims=(-2, -1)) for dy, dx in OFFS_9], dim=-1)
        uv = x[:, 1:3].permute(0, 2, 3, 1)
        return (self.net(torch.cat([zw, uv], dim=-1)) * zw).sum(dim=-1).unsqueeze(1)


class LocalMLP2DNS(nn.Module):
    def __init__(self, hidden: int = 16, depth: int = 3) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(27, hidden), nn.SiLU()]
        for _ in range(depth - 2):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.cat([torch.roll(x, shifts=(-dy, -dx), dims=(-2, -1)) for dy, dx in OFFS_9], dim=1).permute(0, 2, 3, 1)
        return self.net(z).permute(0, 3, 1, 2)


def build_ns_model(key: str) -> nn.Module:
    if key == "lgno":
        return LGNO2DNS(hidden=16)                                                # 617 DOF
    if key == "mlpconv":
        return LocalMLP2DNS(hidden=16, depth=3)                                   # 737 DOF
    if key == "loinn":
        return LocalMLP2DNS(hidden=14, depth=4)                                   # 827 DOF
    if key == "gno":
        return MatchedGNO(3, 1, hidden=7, layers=2, ndim=2)                       # 708 DOF
    if key == "cno":
        return MatchedCNO(3, 1, hidden=5, depth=2, ndim=2)                        # 946 DOF
    if key == "fno":
        return MatchedFNO(3, 1, hidden=5, modes=3, depth=2, ndim=2, use_grid=True)  # 996 DOF
    if key == "deeponet":
        return MatchedDeepONet(3, 1, pool_size=4, hidden=10, p=6, trunk_depth=2, ndim=2)  # 873 DOF
    raise ValueError(key)


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous 2D NS vorticity-streamfunction benchmark (5 seeds, >=617 DOF).")
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    x_tr_np, y_tr_np, x_fut_np, y_fut_np, x_un_np, y_un_np, KX, KY, inv_K2 = gen_ns2d_vorticity()
    x_tr = torch.tensor(x_tr_np, device=DEVICE)
    y_tr = torch.tensor(y_tr_np, device=DEVICE)
    norm_y = y_tr.square().mean()
    ikx = torch.tensor(1j * KX, dtype=torch.complex64, device=DEVICE)
    iky = torch.tensor(1j * KY, dtype=torch.complex64, device=DEVICE)
    inv_k2_t = torch.tensor(inv_K2, dtype=torch.float32, device=DEVICE)

    def state_from_w(w: torch.Tensor) -> torch.Tensor:
        psih = torch.fft.fft2(w[:, 0]) * inv_k2_t
        return torch.cat([w, torch.fft.ifft2(iky * psih).real.unsqueeze(1), torch.fft.ifft2(-ikx * psih).real.unsqueeze(1)], dim=1)

    def autonomous_rk4(m: nn.Module, w0: torch.Tensor, n_steps: int, dt: float = 0.01):
        cur = w0.clone()
        traj = [cur.cpu().numpy()]
        with torch.no_grad():
            for _ in range(n_steps - 1):
                k1 = m(state_from_w(cur))
                k2 = m(state_from_w(cur + 0.5 * dt * k1))
                k3 = m(state_from_w(cur + 0.5 * dt * k2))
                k4 = m(state_from_w(cur + dt * k3))
                cur = cur + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                if not torch.isfinite(cur).all() or float(cur.abs().max().item()) > 1e3:
                    return False, np.empty(0)
                traj.append(cur.cpu().numpy())
        return True, np.stack(traj, axis=1)

    w0_fut = torch.tensor(x_fut_np[0:1, 0:1], device=DEVICE)
    w_true_fut = x_fut_np[:, 0:1][None]
    w0_un = torch.tensor(x_un_np[:, 0, 0:1], device=DEVICE)
    w_true_un = x_un_np[:, :, 0:1]

    out = {"seeds": args.seeds, "methods": {}}
    for key in args.methods:
        fut_v, un_v, rhs_v, secs = [], [], [], []
        dof = 0
        for seed in args.seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            m = build_ns_model(key).to(DEVICE)
            dof = real_dof(m)
            opt = torch.optim.Adam(m.parameters(), lr=3e-3)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=args.steps)
            t0 = time.monotonic()
            for _ in range(args.steps):
                idx = torch.randint(0, len(x_tr), (20,), device=DEVICE)
                opt.zero_grad(set_to_none=True)
                loss = (m(x_tr[idx]) - y_tr[idx]).square().mean() / norm_y
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                sched.step()
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            secs.append(time.monotonic() - t0)
            m.eval()
            with torch.no_grad():
                p_rhs = m(torch.tensor(x_un_np.reshape(-1, 3, 32, 32), device=DEVICE)).cpu().numpy().reshape(y_un_np.shape)
            rhs_v.append(rel_l2(p_rhs, y_un_np))
            ok_f, tr_f = autonomous_rk4(m, w0_fut, 100)
            if ok_f:
                fut_v.append(rel_l2(tr_f[:, 1:], w_true_fut[:, 1:]))
            ok_u, tr_u = autonomous_rk4(m, w0_un, 100)
            if ok_u:
                un_v.append(rel_l2(tr_u[:, 1:], w_true_un[:, 1:]))
        out["methods"][key] = {
            "dof": dof,
            "future_rk4_l2": summarize(fut_v) if len(fut_v) == len(args.seeds) else None,
            "unseen_rk4_l2": summarize(un_v) if len(un_v) == len(args.seeds) else None,
            "unseen_rhs_l2": summarize(rhs_v),
            "train_sec": summarize(secs),
        }
        print(f"[NS2D-Auto] {key:9s} dof={dof:3d} fut={np.mean(fut_v):.5f} unseen={np.mean(un_v):.5f}", flush=True)

    (args.output / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
