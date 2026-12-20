"""Factorial zero-calibrated controls, multi-trajectory resampling, and capacity scaling:
  Part A: Zero-state-consistent MLP controls (F(u,c) = MLP(u,c) - MLP(0,c))
          - Case 8 (2D SNLSE, 5 seeds 42-46, FP64 best-of-3 Adam+L-BFGS):
              folded_zcal_mlp (436 DOF, identical inputs/folding/zero-consistency, NO contraction)
              direct_zcal_mlp (470 DOF, unfolded 19-in direct MLP minus zero-state)
              + full weak-field sweep (0.2x, 0.1x, 0.05x, 0.01x + 0.1x RK4 200-step)
          - Case 2 (1D Dissipative Wave, 5 seeds 42-46, 20k updates):
              direct_zcal_mlp (602 DOF, MLP(q) - MLP(0))
              + RK4 completion, cont/unseen Rel. L2, 512x512 Jacobian spectra, energy drift
  Part B: True independent data-resampling & multi-trajectory sample efficiency (20 unseen ICs)
          - Case 6 (2D Autonomous NS): M in {1, 2, 4, 8} x 5 independent training-IC resamples
              across LGNO (617), MLPConv (737), LOINN (827), GNO (708), FNO (996)
          - Case 8 (2D SNLSE): M in {1, 2, 4} x 5 independent training-IC resamples
              across LGNO (417), Folded Zero-Cal MLP (436), Local MLP (470), GNO (542), FNO (492)
  Part C: Multi-capacity scaling (~1k, ~10k, ~50k, ~100k DOF) + single-step GPU latency (ms)
          - Case 6 (2D Autonomous NS, 3 seeds 42-44, 20 unseen ICs): LGNO, MLPConv, LOINN, CNO, GNO, FNO
          - Case 8 (2D SNLSE, 3 seeds 42-44, unseen 4-IC + 1.3x OOD + RK4): LGNO, Folded ZCal MLP, Local MLP, GNO, FNO, CNO
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F

UPSTREAM = Path(__file__).resolve().parent
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))
sys.path.insert(0, str(UPSTREAM / "1D Dissipative Wave"))
sys.path.insert(0, str(UPSTREAM / "2D Saturable Nonlinear Schrodinger"))
sys.path.insert(0, str(UPSTREAM / "2D Navier-Stokes"))

import wave_core as wc  # noqa: E402
import run_snlse_2d as snlse  # noqa: E402
import run_autonomous_ns_2d as ns2d  # noqa: E402
from matched_baselines_common import MatchedCNO, MatchedFNO, MatchedGNO, real_dof  # noqa: E402

OUT_DIR = UPSTREAM / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OFFS_9 = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
KAPPA, G_NL, SIG_NL, DT_SNLSE = snlse.KAPPA, snlse.G_NL, snlse.SIG_NL, snlse.DT


def rel_l2_np(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.linalg.norm(pred - target) / (np.linalg.norm(target) + 1e-20))


def summarize(vals: list[float]) -> dict[str, object]:
    a = np.asarray(vals, dtype=np.float64)
    n = len(a)
    s1 = float(a.std(ddof=1)) if n > 1 else 0.0
    ci95 = float(stats.t.ppf(0.975, df=max(n - 1, 1)) * s1 / np.sqrt(n)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": float(a.mean()),
        "std": float(a.std(ddof=0)),
        "std_sample": s1,
        "median": float(np.median(a)),
        "ci95_half": ci95,
        "values": [float(v) for v in vals],
    }


def welch_mw(a_vals: list[float], b_vals: list[float]) -> dict[str, float]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    t_res = stats.ttest_ind(a, b, equal_var=False)
    mw = stats.mannwhitneyu(a, b, alternative="two-sided", method="exact")
    return {
        "welch_p": float(t_res.pvalue),
        "mannwhitney_p_exact": float(mw.pvalue),
        "diff_mean_b_minus_a": float(b.mean() - a.mean()),
    }


def measure_latency_ms(fn, warmup: int = 15, iters: int = 60) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            _ = fn()
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = fn()
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        return float((time.perf_counter() - t0) * 1000.0 / iters)


# ==============================================================================
# Flexible Local Models (Zero-Cal Controls & Multi-Capacity Scaling)
# ==============================================================================
class SNLSEModel(nn.Module):
    def __init__(self, kind: str, hidden: int = 12) -> None:
        super().__init__()
        self.kind = kind
        if kind == "lgno_fold":
            self.net = nn.Sequential(nn.Linear(11, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 9))
        elif kind == "folded_zcal_mlp":
            self.net = nn.Sequential(nn.Linear(11, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        elif kind in ("direct_zcal_mlp", "local_mlp"):
            self.net = nn.Sequential(nn.Linear(19, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2))
        else:
            raise ValueError(kind)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, psi_ri: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        b = psi_ri.shape[0]
        vb = V.expand(b, -1, -1, -1)
        zr = torch.cat([torch.roll(psi_ri[:, 0:1], (-dy, -dx), (-2, -1)) for dy, dx in OFFS_9], dim=1)
        zi = torch.cat([torch.roll(psi_ri[:, 1:2], (-dy, -dx), (-2, -1)) for dy, dx in OFFS_9], dim=1)
        if self.kind == "lgno_fold":
            fr = torch.cat([zr, psi_ri[:, 1:2], vb], dim=1).permute(0, 2, 3, 1)
            fi = torch.cat([zi, psi_ri[:, 0:1], vb], dim=1).permute(0, 2, 3, 1)
            return torch.stack([(self.net(fr) * zr.permute(0, 2, 3, 1)).sum(-1), (self.net(fi) * zi.permute(0, 2, 3, 1)).sum(-1)], dim=1)
        if self.kind == "folded_zcal_mlp":
            fr = torch.cat([zr, psi_ri[:, 1:2], vb], dim=1).permute(0, 2, 3, 1)
            fi = torch.cat([zi, psi_ri[:, 0:1], vb], dim=1).permute(0, 2, 3, 1)
            zeros_10 = torch.zeros_like(fr[..., :10])
            f0 = torch.cat([zeros_10, fr[..., 10:11]], dim=-1)
            b0 = self.net(f0)
            return torch.stack([(self.net(fr) - b0).squeeze(-1), (self.net(fi) - b0).squeeze(-1)], dim=1)
        if self.kind == "direct_zcal_mlp":
            feat = torch.cat([zr, zi, vb], dim=1).permute(0, 2, 3, 1)
            zeros_18 = torch.zeros_like(feat[..., :18])
            f0 = torch.cat([zeros_18, feat[..., 18:19]], dim=-1)
            return (self.net(feat) - self.net(f0)).permute(0, 3, 1, 2).contiguous()
        feat = torch.cat([zr, zi, vb], dim=1).permute(0, 2, 3, 1)
        return self.net(feat).permute(0, 3, 1, 2).contiguous()


class SNLSEWrap3(nn.Module):
    def __init__(self, core: nn.Module) -> None:
        super().__init__()
        self.core = core

    def forward(self, psi_ri: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        return self.core(torch.cat([psi_ri, V.expand(psi_ri.shape[0], -1, -1, -1)], dim=1))


class ZeroCalWaveMLP(nn.Module):
    """Exact 602-DOF direct 3-pt Local MLP with exact zero-state subtraction: MLP(q) - MLP(0)."""

    def __init__(self, width: int = 20) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        loc = wc.patches(q)
        y = self.net(loc) - self.net(torch.zeros_like(loc[:1, :1]))
        return y.transpose(1, 2)


# ==============================================================================
# PART A: Zero-State-Consistent Direct & Folded MLP Controls
# ==============================================================================
def _eval_snlse_rk4(model, psi0_t, Vt, true_rk4, mass0, steps: int = 80):
    cur = psi0_t.clone()
    traj = [cur.cpu().numpy()]
    fin = True
    with torch.no_grad():
        for _ in range(steps):
            def r(p):
                hp = model(p, Vt)
                return torch.cat([hp[:, 1:2], -hp[:, 0:1]], dim=1)
            k1 = r(cur)
            k2 = r(cur + 0.5 * DT_SNLSE * k1)
            k3 = r(cur + 0.5 * DT_SNLSE * k2)
            k4 = r(cur + DT_SNLSE * k3)
            cur = cur + (DT_SNLSE / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not torch.isfinite(cur).all() or float(cur.abs().max().item()) > 1e4:
                fin = False
                break
            traj.append(cur.cpu().numpy())
    if not fin:
        return False, None, None
    t_arr = np.stack(traj, axis=1)
    rl2 = rel_l2_np(t_arr[:, 1:], true_rk4[:, 1:])
    massT = np.sum(t_arr[:, -1, 0] ** 2 + t_arr[:, -1, 1] ** 2, axis=(-2, -1))
    md = float(np.max(np.abs(massT / mass0 - 1.0)))
    return True, rl2, md


def run_snlse_train_single(model, xtr_t, ytr_t, Vt, norm_y, adam_steps: int = 2500, lbfgs_iter: int = 200, lbfgs_hist: int = 50):
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-3, total_steps=adam_steps)
    for _ in range(adam_steps):
        opt.zero_grad(set_to_none=True)
        loss = (model(xtr_t, Vt) - ytr_t).square().mean() / norm_y
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    with torch.no_grad():
        pre_l = float(((model(xtr_t, Vt) - ytr_t).square().mean() / norm_y).item())
    pre_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if lbfgs_iter > 0:
        opt_l = torch.optim.LBFGS(
            model.parameters(), lr=1.0, max_iter=lbfgs_iter, history_size=lbfgs_hist,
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
                model.load_state_dict(pre_st)
        except Exception:
            model.load_state_dict(pre_st)
    with torch.no_grad():
        return float(((model(xtr_t, Vt) - ytr_t).square().mean() / norm_y).item())


def run_part_a() -> dict:
    print("\n=== [Part A] Zero-State-Consistent Direct & Folded MLP Controls ===", flush=True)
    # --- A1: Case 8 (2D SNLSE, 5 seeds 42-46, best-of-3 Adam + L-BFGS) ---
    V, x_tr, y_tr, x_fut, y_fut, x_un, y_un, x_oo, y_oo, true_rk4 = snlse.gen_snlse_2d_data(n=24, ood_amp=1.3)
    Vt = torch.tensor(V[None, None], dtype=torch.float64, device=DEVICE)
    xtr_t = torch.tensor(x_tr, dtype=torch.float64, device=DEVICE)
    ytr_t = torch.tensor(y_tr, dtype=torch.float64, device=DEVICE)
    xfu_t = torch.tensor(x_fut, dtype=torch.float64, device=DEVICE)
    xun_t = torch.tensor(x_un, dtype=torch.float64, device=DEVICE)
    xoo_t = torch.tensor(x_oo, dtype=torch.float64, device=DEVICE)
    psi0_t = torch.tensor(true_rk4[:, 0], dtype=torch.float64, device=DEVICE)
    zero_t = torch.zeros((1, 2, 24, 24), dtype=torch.float64, device=DEVICE)
    norm_y = ytr_t.square().mean()
    mass0_un = np.sum(true_rk4[:, 0, 0] ** 2 + true_rk4[:, 0, 1] ** 2, axis=(-2, -1))

    low_sets = {str(a): snlse.gen_snlse_2d_data(n=24, ood_amp=a)[7:9] for a in (0.2, 0.1, 0.05, 0.01)}
    # 0.1x RK4 200-step reference
    k1_w = 2.0 * np.pi * np.fft.fftfreq(24, d=(2.0 * np.pi) / 24)
    KX_w, KY_w = np.meshgrid(k1_w, k1_w, indexing="ij")
    K2_w = KX_w ** 2 + KY_w ** 2
    c_w = 0.1 * (true_rk4[:, 0, 0] + 1j * true_rk4[:, 0, 1])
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
        k1r = _dw(c_w); k2r = _dw(c_w + 0.5 * DT_SNLSE * k1r); k3r = _dw(c_w + 0.5 * DT_SNLSE * k2r); k4r = _dw(c_w + DT_SNLSE * k3r)
        c_w = c_w + (DT_SNLSE / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
        tr_w.append(np.stack([c_w.real, c_w.imag], axis=1))
    true_rk4_01 = np.stack(tr_w, axis=1)
    psi0_01_t = torch.tensor(true_rk4_01[:, 0], dtype=torch.float64, device=DEVICE)
    mass0_01 = np.sum(true_rk4_01[:, 0, 0] ** 2 + true_rk4_01[:, 0, 1] ** 2, axis=(-2, -1))

    snlse_out = {}
    for key, hid in [("folded_zcal_mlp", 15), ("direct_zcal_mlp", 13)]:
        futs, uns, oos, zres, rks, mds, secs = [], [], [], [], [], [], []
        low_d = {str(a): [] for a in (0.2, 0.1, 0.05, 0.01)}
        rk4_01_v, md_01_v = [], []
        dof = 0
        for seed in [42, 43, 44, 45, 46]:
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.monotonic()
            best_st, best_l = None, float("inf")
            for r in range(3):
                init_s = seed + 100 * r
                torch.manual_seed(init_s)
                np.random.seed(init_s)
                cand = SNLSEModel(key, hidden=hid).to(DEVICE).double().train()
                dof = real_dof(cand)
                tr_l = run_snlse_train_single(cand, xtr_t, ytr_t, Vt, norm_y, adam_steps=2500, lbfgs_iter=0)
                if np.isfinite(tr_l) and tr_l < best_l:
                    best_l = tr_l
                    best_st = {k: v.detach().clone() for k, v in cand.state_dict().items()}
            model = SNLSEModel(key, hidden=hid).to(DEVICE).double().train()
            assert best_st is not None
            model.load_state_dict(best_st)
            # L-BFGS refinement
            run_snlse_train_single(model, xtr_t, ytr_t, Vt, norm_y, adam_steps=1, lbfgs_iter=200)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            secs.append(time.monotonic() - t0)
            model.eval()
            with torch.no_grad():
                futs.append(rel_l2_np(model(xfu_t, Vt).cpu().numpy(), y_fut))
                uns.append(rel_l2_np(model(xun_t, Vt).cpu().numpy(), y_un))
                oos.append(rel_l2_np(model(xoo_t, Vt).cpu().numpy(), y_oo))
                zres.append(float(model(zero_t, Vt).square().mean().sqrt().item()))
                for a_s, (xa, ya) in low_sets.items():
                    pa = model(torch.tensor(xa, dtype=torch.float64, device=DEVICE), Vt).cpu().numpy()
                    low_d[a_s].append(rel_l2_np(pa, ya))
            ok, rl2, md = _eval_snlse_rk4(model, psi0_t, Vt, true_rk4, mass0_un, steps=80)
            if ok:
                rks.append(rl2)
                mds.append(md)
            ok1, rl2_1, md1 = _eval_snlse_rk4(model, psi0_01_t, Vt, true_rk4_01, mass0_01, steps=200)
            if ok1:
                rk4_01_v.append(rl2_1)
                md_01_v.append(md1)
            print(f"  [ZeroCal-SNLSE] {key:16s} s={seed} dof={dof} fut={futs[-1]:.4f} unseen={uns[-1]:.4f} ood={oos[-1]:.4f} rk4={rks[-1] if ok else -1:.4f} 0.01x={low_d['0.01'][-1]:.4f}", flush=True)
        snlse_out[key] = {
            "dof": dof,
            "future_80_l2": summarize(futs),
            "unseen_4ic_l2": summarize(uns),
            "ood_13_l2": summarize(oos),
            "zero_state_rms": summarize(zres),
            "rk4_complete": len(rks),
            "rk4_l2": summarize(rks) if len(rks) == 5 else None,
            "mass_drift": summarize(mds) if len(mds) == 5 else None,
            "low_amp": {a: summarize(v) for a, v in low_d.items()},
            "rk4_01_200_complete": len(rk4_01_v),
            "rk4_01_200_l2": summarize(rk4_01_v) if len(rk4_01_v) == 5 else None,
            "md_01_200": summarize(md_01_v) if len(md_01_v) == 5 else None,
            "train_sec": summarize(secs),
        }

    # --- A2: Case 2 (1D Wave, Direct Zero-Cal MLP, 602 DOF, 5 seeds 42-46) ---
    td = wc.training_data()
    x_w = torch.tensor(td["input"], device=DEVICE)
    y_w = torch.tensor(td["target"], device=DEVICE)
    q_rms_t = torch.tensor(td["q_rms"], dtype=torch.float32, device=DEVICE)
    h_grid = 1.0 / wc.N_GRID
    t_cont = np.linspace(0.25, 1.0, 97)
    t_ind = np.linspace(0.0, 1.0, 129)
    q_cont_true = torch.tensor(wc.trajectory(9000, t_cont)[None], dtype=torch.float64, device=DEVICE)
    q_ind_true = torch.tensor(np.stack([wc.trajectory(s, t_ind) for s in range(9100, 9108)], axis=0), dtype=torch.float64, device=DEVICE)
    q0_cont = torch.tensor(wc.trajectory(9000, np.array([0.25])), dtype=torch.float32, device=DEVICE)
    q0_ind = torch.tensor(np.stack([wc.trajectory(s, np.array([0.0]))[0] for s in range(9100, 9108)], axis=0), dtype=torch.float32, device=DEVICE)
    dt_w = 1.0 / 512.0

    def rk4_wave(m, q0, true_t, t0, t1):
        steps = int(round((t1 - t0) / dt_w))
        cur = q0.clone()
        saved = [cur.double()]
        with torch.no_grad():
            for s in range(1, steps + 1):
                def rhs(qp):
                    return m(qp / q_rms_t) * (q_rms_t / h_grid)
                k1 = rhs(cur)
                k2 = rhs(cur + 0.5 * dt_w * k1)
                k3 = rhs(cur + 0.5 * dt_w * k2)
                k4 = rhs(cur + dt_w * k3)
                cur = cur + (dt_w / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                if not torch.isfinite(cur).all() or float(cur.abs().max().item()) > 1e6:
                    return False, None
                if s % 4 == 0:
                    saved.append(cur.double())
        pred = torch.stack(saved, dim=1)
        return True, float(torch.linalg.vector_norm(pred - true_t) / torch.linalg.vector_norm(true_t))

    def wave_jacobian_max_re(m, q_base):
        q_flat = q_base.reshape(-1).detach().clone().requires_grad_(True)
        def rhs_vec(v):
            qp = v.view(1, 2, wc.N_GRID)
            return (m(qp / q_rms_t) * (q_rms_t / h_grid)).reshape(-1)
        J = torch.autograd.functional.jacobian(rhs_vec, q_flat).detach().cpu().numpy().astype(np.float64)
        eigs = np.linalg.eigvals(J)
        return float(np.max(eigs.real)), float(np.max(np.abs(eigs)) * dt_w)

    tf_v, c_v, i_v, z_v, re0_v, ret_v, abs_v, ed_v, wsecs = [], [], [], [], [], [], [], [], []
    c_ok, i_ok = 0, 0
    for seed in [42, 43, 44, 45, 46]:
        wc.set_seed(seed)
        m = ZeroCalWaveMLP(width=20).to(DEVICE)
        dof_w = real_dof(m)
        opt = torch.optim.Adam(m.parameters(), lr=3e-3)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=20000)
        t0 = time.monotonic()
        for _ in range(20000):
            idx = torch.randint(0, len(x_w), (16,), device=DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = (m(x_w[idx]) - y_w[idx]).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        wsecs.append(time.monotonic() - t0)
        m.eval()
        with torch.no_grad():
            tf_v.append(float(torch.linalg.vector_norm(m(x_w) - y_w) / torch.linalg.vector_norm(y_w)))
            z_v.append(float(m(torch.zeros((1, 2, wc.N_GRID), device=DEVICE)).square().mean().sqrt().item()))
        okc, lc = rk4_wave(m, q0_cont, q_cont_true, 0.25, 1.0)
        oki, li = rk4_wave(m, q0_ind, q_ind_true, 0.0, 1.0)
        if okc:
            c_ok += 1
            c_v.append(lc)
        if oki:
            i_ok += 1
            i_v.append(li)
        re0, abs0 = wave_jacobian_max_re(m, torch.zeros((1, 2, wc.N_GRID), device=DEVICE))
        ret, abst = wave_jacobian_max_re(m, q0_ind[0:1])
        re0_v.append(re0); ret_v.append(ret); abs_v.append(max(abs0, abst))
        print(f"  [ZeroCal-Wave] direct_zcal_mlp s={seed} dof={dof_w} okC={okc}({lc if okc else -1:.3f}) okI={oki}({li if oki else -1:.3f}) re0={re0:.2f} ret={ret:.2f}", flush=True)

    # Compare vs existing LGNO stats
    e9_nn = json.loads((UPSTREAM / "results/case8_snlse_and_audits_5seed.json").read_text(encoding="utf-8"))["snlse_2d"]["neural"]
    snlse_tests = {
        k: {
            "unseen_vs_lgno": welch_mw(e9_nn["lgno_fold"]["unseen_4ic_l2"]["values"], snlse_out[k]["unseen_4ic_l2"]["values"]),
            "ood_vs_lgno": welch_mw(e9_nn["lgno_fold"]["ood_13_l2"]["values"], snlse_out[k]["ood_13_l2"]["values"]),
        }
        for k in snlse_out
    }
    res = {
        "snlse_2d_zcal": snlse_out,
        "snlse_2d_stats_vs_lgno": snlse_tests,
        "wave_1d_direct_zcal_mlp": {
            "dof": 602,
            "tf_l2": summarize(tf_v),
            "cont_complete": c_ok,
            "cont_l2": summarize(c_v) if c_ok == 5 else None,
            "cont_values_raw": [float(v) for v in c_v],
            "ind_complete": i_ok,
            "ind_l2": summarize(i_v) if i_ok == 5 else None,
            "ind_values_raw": [float(v) for v in i_v],
            "zero_state_rms": summarize(z_v),
            "zero_max_re_eig": summarize(re0_v),
            "traj_max_re_eig": summarize(ret_v),
            "max_eig_abs_dt": summarize(abs_v),
            "train_sec": summarize(wsecs),
        },
    }
    (OUT_DIR / "controls_zero_cal_mlp.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[Saved] controls_zero_cal_mlp.json", flush=True)
    return res


# ==============================================================================
# PART B: Independent Multi-Trajectory Data Resampling (20 Unseen ICs)
# ==============================================================================
def _gen_ns_pool(n: int = 32, nu: float = 1e-3, dt: float = 0.01):
    k1 = np.fft.fftfreq(n, d=1.0 / n)
    KX, KY = np.meshgrid(k1, k1, indexing="ij")
    K2 = KX ** 2 + KY ** 2
    inv_K2 = np.where(K2 > 0, 1.0 / np.where(K2 > 0, K2, 1.0), 0.0)
    kmax = n // 3
    dealias = (np.abs(KX) <= kmax) & (np.abs(KY) <= kmax)

    def vel_from_w(w):
        psih = np.fft.fft2(w) * inv_K2
        return np.fft.ifft2(1j * KY * psih).real, np.fft.ifft2(-1j * KX * psih).real

    def rhs_spec(w):
        wh = np.fft.fft2(w)
        psih = wh * inv_K2
        u = np.fft.ifft2(1j * KY * psih).real
        v = np.fft.ifft2(-1j * KX * psih).real
        wx = np.fft.ifft2(1j * KX * wh).real
        wy = np.fft.ifft2(1j * KY * wh).real
        adv = np.fft.ifft2(np.fft.fft2(u * wx + v * wy) * dealias).real
        lap = np.fft.ifft2(-K2 * wh).real
        return -adv + nu * lap

    def make_ic(seed):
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

    def evolve(seed, n_steps=100):
        w = make_ic(seed)
        st, rh = [], []
        for _ in range(n_steps):
            u, v = vel_from_w(w)
            st.append(np.stack([w, u, v], axis=0))
            rh.append(rhs_spec(w)[None])
            k1r = rhs_spec(w)
            k2r = rhs_spec(w + 0.5 * dt * k1r)
            k3r = rhs_spec(w + 0.5 * dt * k2r)
            k4r = rhs_spec(w + dt * k3r)
            w = w + (dt / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
        return np.stack(st, axis=0).astype(np.float32), np.stack(rh, axis=0).astype(np.float32)

    # 20 distinct training trajectories (seeds 1000..1019) and 20 held-out test ICs (seeds 2000..2019)
    tr_pool = [evolve(1000 + i, 50) for i in range(20)]  # 50 frames each (stride-like diverse trajectories)
    te_list = [evolve(2000 + i, 100) for i in range(20)]
    te_st = np.stack([x[0] for x in te_list], axis=0)
    return tr_pool, te_st, KX, KY, inv_K2


def _gen_snlse_pool(n: int = 24, L: float = 2.0 * np.pi, dt: float = DT_SNLSE):
    g1 = np.linspace(-L / 2.0, L / 2.0, n, endpoint=False, dtype=np.float64)
    X, Y = np.meshgrid(g1, g1, indexing="ij")
    V = 0.4 * (X ** 2 + 1.2 * Y ** 2) + 0.8 * np.sin(X) * np.cos(2.0 * Y)
    k1 = 2.0 * np.pi * np.fft.fftfreq(n, d=L / n)
    KX, KY = np.meshgrid(k1, k1, indexing="ij")
    K2 = KX ** 2 + KY ** 2
    kin_phase = np.exp(-1j * KAPPA * K2 * dt)

    def apply_H(psi):
        lap = np.fft.ifft2(-K2 * np.fft.fft2(psi))
        dens = np.abs(psi) ** 2
        return -KAPPA * lap + (V + G_NL * dens / (1.0 + SIG_NL * dens)) * psi

    def evolve(seed, steps=40):
        rng = np.random.default_rng(seed)
        x0, y0 = rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6)
        kx0, ky0 = rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2)
        sig = rng.uniform(0.9, 1.25)
        psi = np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2.0 * sig ** 2)) * np.exp(1j * (kx0 * X + ky0 * Y))
        psi = psi / np.sqrt(np.mean(np.abs(psi) ** 2))
        ps, hps = [], []
        for _ in range(steps):
            ps.append(psi.copy())
            hps.append(apply_H(psi))
            dens = np.abs(psi) ** 2
            psi = np.exp(-0.5j * (V + G_NL * dens / (1.0 + SIG_NL * dens)) * dt) * psi
            psi = np.fft.ifft2(kin_phase * np.fft.fft2(psi))
            dens = np.abs(psi) ** 2
            psi = np.exp(-0.5j * (V + G_NL * dens / (1.0 + SIG_NL * dens)) * dt) * psi
        p_a = np.stack(ps, axis=0)
        h_a = np.stack(hps, axis=0)
        return np.stack([p_a.real, p_a.imag], axis=1), np.stack([h_a.real, h_a.imag], axis=1)

    tr_pool = [evolve(3000 + i, 40) for i in range(12)]
    te_list = [evolve(4000 + i, 40) for i in range(20)]
    te_x = np.concatenate([t[0] for t in te_list], axis=0)
    te_y = np.concatenate([t[1] for t in te_list], axis=0)
    return V, tr_pool, te_x, te_y


def run_part_b() -> dict:
    print("\n=== [Part B] Independent Multi-Trajectory Data Resampling (20 Unseen ICs) ===", flush=True)
    # --- B1: Case 6 NS: M in {1, 2, 4, 8} x 5 independent training-IC resamples ---
    tr_pool, te_st, KX, KY, inv_K2 = _gen_ns_pool()
    ikx = torch.tensor(1j * KX, dtype=torch.complex64, device=DEVICE)
    iky = torch.tensor(1j * KY, dtype=torch.complex64, device=DEVICE)
    inv_k2_t = torch.tensor(inv_K2, dtype=torch.float32, device=DEVICE)
    w0_20 = torch.tensor(te_st[:, 0, 0:1], device=DEVICE)
    w_true_20 = te_st[:, :, 0:1]

    def state_from_w(w):
        psih = torch.fft.fft2(w[:, 0]) * inv_k2_t
        return torch.cat([w, torch.fft.ifft2(iky * psih).real.unsqueeze(1), torch.fft.ifft2(-ikx * psih).real.unsqueeze(1)], dim=1)

    def rk4_ns(m, w0, n_steps=100, dt=0.01):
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

    ns_methods = ["lgno", "mlpconv", "loinn", "gno", "fno"]
    ns_m_list = [1, 2, 4, 8]
    ns_res = {}
    for M in ns_m_list:
        ns_res[str(M)] = {}
        # 5 independent disjoint/resampled training-IC draws
        rng = np.random.default_rng(700 + M)
        draws = [rng.choice(len(tr_pool), size=M, replace=False).tolist() for _ in range(5)]
        for key in ns_methods:
            vals, secs = [], []
            dof = 0
            for r_idx, idxs in enumerate(draws):
                x_tr = torch.tensor(np.concatenate([tr_pool[j][0] for j in idxs], axis=0), device=DEVICE)
                y_tr = torch.tensor(np.concatenate([tr_pool[j][1] for j in idxs], axis=0), device=DEVICE)
                norm_y = y_tr.square().mean()
                seed = 100 + 10 * M + r_idx
                torch.manual_seed(seed); np.random.seed(seed)
                m = ns2d.build_ns_model(key).to(DEVICE)
                dof = real_dof(m)
                opt = torch.optim.Adam(m.parameters(), lr=3e-3)
                sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=2500)
                t0 = time.monotonic()
                for _ in range(2500):
                    bi = torch.randint(0, len(x_tr), (20,), device=DEVICE)
                    opt.zero_grad(set_to_none=True)
                    loss = (m(x_tr[bi]) - y_tr[bi]).square().mean() / norm_y
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step(); sched.step()
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                secs.append(time.monotonic() - t0)
                m.eval()
                ok, tr = rk4_ns(m, w0_20, 100)
                if ok:
                    vals.append(rel_l2_np(tr[:, 1:], w_true_20[:, 1:]))
            ns_res[str(M)][key] = {
                "dof": dof,
                "complete": len(vals),
                "unseen_20ic_rk4": summarize(vals) if len(vals) == 5 else None,
                "train_sec_mean": float(np.mean(secs)),
            }
            if len(vals) == 5:
                s = ns_res[str(M)][key]["unseen_20ic_rk4"]
                print(f"  [Resample-NS] M={M} {key:8s} dof={dof:3d} mean={s['mean']:.5f}({s['std']:.5f}) med={s['median']:.5f}", flush=True)
            else:
                print(f"  [Resample-NS] M={M} {key:8s} dof={dof:3d} complete={len(vals)}/5", flush=True)

    # Compute Welch/MW vs LGNO for NS
    ns_stats = {}
    for M in ns_m_list:
        ms = str(M)
        if ns_res[ms]["lgno"]["unseen_20ic_rk4"] is None:
            continue
        lg_v = ns_res[ms]["lgno"]["unseen_20ic_rk4"]["values"]
        ns_stats[ms] = {
            k: welch_mw(lg_v, ns_res[ms][k]["unseen_20ic_rk4"]["values"])
            for k in ns_methods[1:] if ns_res[ms][k]["unseen_20ic_rk4"] is not None
        }

    # --- B2: Case 8 SNLSE: M in {1, 2, 4} x 5 independent training-IC resamples (20 unseen ICs) ---
    V, sn_pool, sn_te_x, sn_te_y = _gen_snlse_pool()
    Vt = torch.tensor(V[None, None], dtype=torch.float64, device=DEVICE)
    te_x_t = torch.tensor(sn_te_x, dtype=torch.float64, device=DEVICE)
    sn_models = [
        ("lgno_fold",       lambda: SNLSEModel("lgno_fold", hidden=12)),
        ("folded_zcal_mlp", lambda: SNLSEModel("folded_zcal_mlp", hidden=15)),
        ("local_mlp",       lambda: SNLSEModel("local_mlp", hidden=13)),
        ("gno",             lambda: SNLSEWrap3(MatchedGNO(3, 2, hidden=6, layers=2, ndim=2))),
        ("fno",             lambda: SNLSEWrap3(MatchedFNO(3, 2, hidden=5, modes=2, depth=2, ndim=2, use_grid=False))),
    ]
    sn_m_list = [1, 2, 4]
    sn_res = {}
    for M in sn_m_list:
        sn_res[str(M)] = {}
        rng = np.random.default_rng(900 + M)
        draws = [rng.choice(len(sn_pool), size=M, replace=False).tolist() for _ in range(5)]
        for key, builder in sn_models:
            vals, secs = [], []
            dof = 0
            for r_idx, idxs in enumerate(draws):
                xtr = torch.tensor(np.concatenate([sn_pool[j][0] for j in idxs], axis=0), dtype=torch.float64, device=DEVICE)
                ytr = torch.tensor(np.concatenate([sn_pool[j][1] for j in idxs], axis=0), dtype=torch.float64, device=DEVICE)
                norm_y = ytr.square().mean()
                seed = 500 + 10 * M + r_idx
                torch.manual_seed(seed); np.random.seed(seed)
                m = builder().to(DEVICE).double().train()
                dof = real_dof(m)
                t0 = time.monotonic()
                run_snlse_train_single(m, xtr, ytr, Vt, norm_y, adam_steps=2000, lbfgs_iter=150, lbfgs_hist=30)
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                secs.append(time.monotonic() - t0)
                m.eval()
                with torch.no_grad():
                    pred = m(te_x_t, Vt).cpu().numpy()
                vals.append(rel_l2_np(pred, sn_te_y))
            sn_res[str(M)][key] = {
                "dof": dof,
                "unseen_20ic_l2": summarize(vals),
                "train_sec_mean": float(np.mean(secs)),
            }
            s = sn_res[str(M)][key]["unseen_20ic_l2"]
            print(f"  [Resample-SNLSE] M={M} {key:16s} dof={dof:3d} mean={s['mean']:.5f}({s['std']:.5f}) med={s['median']:.5f}", flush=True)

    sn_stats = {}
    for M in sn_m_list:
        ms = str(M)
        lg_v = sn_res[ms]["lgno_fold"]["unseen_20ic_l2"]["values"]
        sn_stats[ms] = {
            k: welch_mw(lg_v, sn_res[ms][k]["unseen_20ic_l2"]["values"])
            for k, _ in sn_models[1:]
        }

    res = {
        "case6_ns_resampling_20ic": ns_res,
        "case6_ns_stats_vs_lgno": ns_stats,
        "case8_snlse_resampling_20ic": sn_res,
        "case8_snlse_stats_vs_lgno": sn_stats,
    }
    (OUT_DIR / "resampling_20ic_cases6_8.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[Saved] resampling_20ic_cases6_8.json", flush=True)
    return res


# ==============================================================================
# PART C: Multi-Capacity Scaling (~1k -> ~100k DOF) + GPU Inference Latency (ms)
# ==============================================================================
def build_ns_scaled(key: str, tier: str) -> nn.Module:
    # Tuned cleanly to ~1k, ~10k, ~50k, ~100k Real DOF
    cfg = {
        "lgno": {
            "1k":   lambda: ns2d.LGNO2DNS(hidden=22),      # ~1.0k
            "10k":  lambda: ns2d.LGNO2DNS(hidden=88),      # ~9.8k
            "50k":  lambda: ns2d.LGNO2DNS(hidden=210),     # ~48.6k
            "100k": lambda: ns2d.LGNO2DNS(hidden=305),     # ~99.5k
        },
        "mlpconv": {
            "1k":   lambda: ns2d.LocalMLP2DNS(hidden=20, depth=3),   # ~1.0k
            "10k":  lambda: ns2d.LocalMLP2DNS(hidden=85, depth=3),   # ~9.8k
            "50k":  lambda: ns2d.LocalMLP2DNS(hidden=208, depth=3),  # ~49.5k
            "100k": lambda: ns2d.LocalMLP2DNS(hidden=300, depth=3),  # ~99.0k
        },
        "loinn": {
            "1k":   lambda: ns2d.LocalMLP2DNS(hidden=16, depth=4),   # ~1.0k
            "10k":  lambda: ns2d.LocalMLP2DNS(hidden=63, depth=4),   # ~9.9k
            "50k":  lambda: ns2d.LocalMLP2DNS(hidden=151, depth=4),  # ~49.9k
            "100k": lambda: ns2d.LocalMLP2DNS(hidden=217, depth=4),  # ~100.3k
        },
        "cno": {
            "1k":   lambda: MatchedCNO(3, 1, hidden=5, depth=2, ndim=2),
            "10k":  lambda: MatchedCNO(3, 1, hidden=16, depth=2, ndim=2),
            "50k":  lambda: MatchedCNO(3, 1, hidden=37, depth=2, ndim=2),
            "100k": lambda: MatchedCNO(3, 1, hidden=52, depth=2, ndim=2),
        },
        "gno": {
            "1k":   lambda: MatchedGNO(3, 1, hidden=9, layers=2, ndim=2),
            "10k":  lambda: MatchedGNO(3, 1, hidden=28, layers=2, ndim=2),
            "50k":  lambda: MatchedGNO(3, 1, hidden=64, layers=2, ndim=2),
            "100k": lambda: MatchedGNO(3, 1, hidden=91, layers=2, ndim=2),
        },
        "fno": {
            "1k":   lambda: MatchedFNO(3, 1, hidden=5, modes=3, depth=2, ndim=2, use_grid=True),
            "10k":  lambda: MatchedFNO(3, 1, hidden=12, modes=4, depth=2, ndim=2, use_grid=True),
            "50k":  lambda: MatchedFNO(3, 1, hidden=19, modes=6, depth=2, ndim=2, use_grid=True),
            "100k": lambda: MatchedFNO(3, 1, hidden=26, modes=6, depth=2, ndim=2, use_grid=True),
        },
    }
    return cfg[key][tier]()


def build_snlse_scaled(key: str, tier: str) -> nn.Module:
    # Tuned cleanly to ~0.5k, ~5k, ~20k, ~50k Real DOF
    cfg = {
        "lgno_fold": {
            "0.5k": lambda: SNLSEModel("lgno_fold", hidden=12),
            "5k":   lambda: SNLSEModel("lgno_fold", hidden=61),
            "20k":  lambda: SNLSEModel("lgno_fold", hidden=131),
            "50k":  lambda: SNLSEModel("lgno_fold", hidden=213),
        },
        "folded_zcal_mlp": {
            "0.5k": lambda: SNLSEModel("folded_zcal_mlp", hidden=15),
            "5k":   lambda: SNLSEModel("folded_zcal_mlp", hidden=64),
            "20k":  lambda: SNLSEModel("folded_zcal_mlp", hidden=135),
            "50k":  lambda: SNLSEModel("folded_zcal_mlp", hidden=216),
        },
        "local_mlp": {
            "0.5k": lambda: SNLSEModel("local_mlp", hidden=13),
            "5k":   lambda: SNLSEModel("local_mlp", hidden=60),
            "20k":  lambda: SNLSEModel("local_mlp", hidden=130),
            "50k":  lambda: SNLSEModel("local_mlp", hidden=212),
        },
        "cno": {
            "0.5k": lambda: SNLSEWrap3(MatchedCNO(3, 2, hidden=4, depth=2, ndim=2)),
            "5k":   lambda: SNLSEWrap3(MatchedCNO(3, 2, hidden=12, depth=2, ndim=2)),
            "20k":  lambda: SNLSEWrap3(MatchedCNO(3, 2, hidden=23, depth=2, ndim=2)),
            "50k":  lambda: SNLSEWrap3(MatchedCNO(3, 2, hidden=37, depth=2, ndim=2)),
        },
        "gno": {
            "0.5k": lambda: SNLSEWrap3(MatchedGNO(3, 2, hidden=6, layers=2, ndim=2)),
            "5k":   lambda: SNLSEWrap3(MatchedGNO(3, 2, hidden=20, layers=2, ndim=2)),
            "20k":  lambda: SNLSEWrap3(MatchedGNO(3, 2, hidden=40, layers=2, ndim=2)),
            "50k":  lambda: SNLSEWrap3(MatchedGNO(3, 2, hidden=64, layers=2, ndim=2)),
        },
        "fno": {
            "0.5k": lambda: SNLSEWrap3(MatchedFNO(3, 2, hidden=5, modes=2, depth=2, ndim=2, use_grid=False)),
            "5k":   lambda: SNLSEWrap3(MatchedFNO(3, 2, hidden=9, modes=4, depth=2, ndim=2, use_grid=False)),
            "20k":  lambda: SNLSEWrap3(MatchedFNO(3, 2, hidden=18, modes=4, depth=2, ndim=2, use_grid=False)),
            "50k":  lambda: SNLSEWrap3(MatchedFNO(3, 2, hidden=22, modes=5, depth=2, ndim=2, use_grid=False)),
        },
    }
    return cfg[key][tier]()


def run_part_c() -> dict:
    print("\n=== [Part C] Multi-Capacity Scaling + GPU Inference Latency ===", flush=True)
    # --- C1: Case 6 NS (~1k, ~10k, ~50k, ~100k, 3 seeds 42-44, 20 unseen ICs) ---
    tr_ns_x, tr_ns_y, _, _, _, _, KX, KY, inv_K2 = ns2d.gen_ns2d_vorticity()
    x_tr = torch.tensor(tr_ns_x, device=DEVICE)
    y_tr = torch.tensor(tr_ns_y, device=DEVICE)
    norm_y = y_tr.square().mean()
    # Evaluate on 20 unseen ICs
    _, te_st, _, _, _ = _gen_ns_pool()
    ikx = torch.tensor(1j * KX, dtype=torch.complex64, device=DEVICE)
    iky = torch.tensor(1j * KY, dtype=torch.complex64, device=DEVICE)
    inv_k2_t = torch.tensor(inv_K2, dtype=torch.float32, device=DEVICE)
    w0_20 = torch.tensor(te_st[:, 0, 0:1], device=DEVICE)
    w_true_20 = te_st[:, :, 0:1]

    def state_from_w(w):
        psih = torch.fft.fft2(w[:, 0]) * inv_k2_t
        return torch.cat([w, torch.fft.ifft2(iky * psih).real.unsqueeze(1), torch.fft.ifft2(-ikx * psih).real.unsqueeze(1)], dim=1)

    def rk4_ns(m, w0, n_steps=100, dt=0.01):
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

    ns_probe = torch.zeros((4, 3, 32, 32), device=DEVICE)
    ns_cap = {}
    for tier in ["1k", "10k", "50k", "100k"]:
        ns_cap[tier] = {}
        for key in ["lgno", "mlpconv", "loinn", "cno", "gno", "fno"]:
            un_v, secs = [], []
            dof, lat = 0, 0.0
            for seed in [42, 43, 44]:
                torch.manual_seed(seed); np.random.seed(seed)
                m = build_ns_scaled(key, tier).to(DEVICE)
                dof = real_dof(m)
                opt = torch.optim.Adam(m.parameters(), lr=3e-3)
                sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=3000)
                t0 = time.monotonic()
                for _ in range(3000):
                    bi = torch.randint(0, len(x_tr), (20,), device=DEVICE)
                    opt.zero_grad(set_to_none=True)
                    loss = (m(x_tr[bi]) - y_tr[bi]).square().mean() / norm_y
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step(); sched.step()
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                secs.append(time.monotonic() - t0)
                m.eval()
                if seed == 42:
                    lat = measure_latency_ms(lambda: m(ns_probe))
                ok, tr = rk4_ns(m, w0_20, 100)
                if ok:
                    un_v.append(rel_l2_np(tr[:, 1:], w_true_20[:, 1:]))
            ns_cap[tier][key] = {
                "dof": dof,
                "complete": len(un_v),
                "unseen_20ic_rk4": summarize(un_v) if len(un_v) == 3 else None,
                "latency_ms_bs4": lat,
                "train_sec_mean": float(np.mean(secs)),
            }
            if len(un_v) == 3:
                s = ns_cap[tier][key]["unseen_20ic_rk4"]
                print(f"  [Scale-NS] {tier:4s} {key:8s} dof={dof:6d} mean={s['mean']:.5f}({s['std']:.5f}) lat={lat:.3f}ms", flush=True)
            else:
                print(f"  [Scale-NS] {tier:4s} {key:8s} dof={dof:6d} complete={len(un_v)}/3 lat={lat:.3f}ms", flush=True)

    # --- C2: Case 8 SNLSE (~0.5k, ~5k, ~20k, ~50k, 3 seeds 42-44, unseen 4-IC + 1.3x OOD + RK4) ---
    V, x_tr_s, y_tr_s, _, _, x_un_s, y_un_s, x_oo_s, y_oo_s, true_rk4 = snlse.gen_snlse_2d_data(n=24, ood_amp=1.3)
    Vt = torch.tensor(V[None, None], dtype=torch.float64, device=DEVICE)
    xtr_t = torch.tensor(x_tr_s, dtype=torch.float64, device=DEVICE)
    ytr_t = torch.tensor(y_tr_s, dtype=torch.float64, device=DEVICE)
    xun_t = torch.tensor(x_un_s, dtype=torch.float64, device=DEVICE)
    xoo_t = torch.tensor(x_oo_s, dtype=torch.float64, device=DEVICE)
    psi0_t = torch.tensor(true_rk4[:, 0], dtype=torch.float64, device=DEVICE)
    norm_ys = ytr_t.square().mean()
    mass0_un = np.sum(true_rk4[:, 0, 0] ** 2 + true_rk4[:, 0, 1] ** 2, axis=(-2, -1))
    sn_probe = torch.zeros((4, 2, 24, 24), dtype=torch.float64, device=DEVICE)

    sn_cap = {}
    for tier in ["0.5k", "5k", "20k", "50k"]:
        sn_cap[tier] = {}
        for key in ["lgno_fold", "folded_zcal_mlp", "local_mlp", "cno", "gno", "fno"]:
            uns, oos, rks, secs = [], [], [], []
            dof, lat = 0, 0.0
            for seed in [42, 43, 44]:
                torch.manual_seed(seed); np.random.seed(seed)
                m = build_snlse_scaled(key, tier).to(DEVICE).double().train()
                dof = real_dof(m)
                t0 = time.monotonic()
                run_snlse_train_single(m, xtr_t, ytr_t, Vt, norm_ys, adam_steps=2500, lbfgs_iter=150, lbfgs_hist=20)
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                secs.append(time.monotonic() - t0)
                m.eval()
                if seed == 42:
                    lat = measure_latency_ms(lambda: m(sn_probe, Vt))
                with torch.no_grad():
                    uns.append(rel_l2_np(m(xun_t, Vt).cpu().numpy(), y_un_s))
                    oos.append(rel_l2_np(m(xoo_t, Vt).cpu().numpy(), y_oo_s))
                ok, rl2, _ = _eval_snlse_rk4(m, psi0_t, Vt, true_rk4, mass0_un, steps=80)
                if ok:
                    rks.append(rl2)
            sn_cap[tier][key] = {
                "dof": dof,
                "unseen_4ic_l2": summarize(uns),
                "ood_13_l2": summarize(oos),
                "rk4_complete": len(rks),
                "rk4_l2": summarize(rks) if len(rks) == 3 else None,
                "latency_ms_bs4": lat,
                "train_sec_mean": float(np.mean(secs)),
            }
            rk_s = f"{np.mean(rks):.4f}" if len(rks) == 3 else f"{len(rks)}/3"
            print(f"  [Scale-SNLSE] {tier:4s} {key:16s} dof={dof:6d} unseen={np.mean(uns):.4f}({np.std(uns):.4f}) ood={np.mean(oos):.4f} rk4={rk_s} lat={lat:.3f}ms", flush=True)

    res = {"case6_ns_capacity_scaling": ns_cap, "case8_snlse_capacity_scaling": sn_cap}
    (OUT_DIR / "capacity_scaling_cases6_8.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[Saved] capacity_scaling_cases6_8.json", flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Zero-calibrated MLP controls, 20-IC resampling, and multi-capacity scaling.")
    p.add_argument("--part", choices=["all", "A", "B", "C"], default="all")
    p.add_argument("--print-dofs", action="store_true", help="CPU-only: print exact DOF table and exit.")
    args = p.parse_args()

    if args.print_dofs:
        print("=== SNLSE Zero-Cal DOF ===")
        for k, h in [("lgno_fold", 12), ("folded_zcal_mlp", 15), ("direct_zcal_mlp", 13), ("local_mlp", 13)]:
            print(f"  {k:<18} h={h:<3} dof={real_dof(SNLSEModel(k, h))}")
        print(f"  wave direct_zcal   w=20  dof={real_dof(ZeroCalWaveMLP(20))}")
        print("\n=== NS Scaled DOFs ===")
        for t in ["1k", "10k", "50k", "100k"]:
            print(f"  {t:>4}: " + "  ".join(f"{k}={real_dof(build_ns_scaled(k, t))}" for k in ["lgno", "mlpconv", "loinn", "cno", "gno", "fno"]))
        print("\n=== SNLSE Scaled DOFs ===")
        for t in ["0.5k", "5k", "20k", "50k"]:
            print(f"  {t:>4}: " + "  ".join(f"{k}={real_dof(build_snlse_scaled(k, t))}" for k in ["lgno_fold", "folded_zcal_mlp", "local_mlp", "cno", "gno", "fno"]))
        return

    print(f"Running controls-scaling part={args.part} on device={DEVICE}", flush=True)
    if args.part in ("all", "A"):
        run_part_a()
    if args.part in ("all", "B"):
        run_part_b()
    if args.part in ("all", "C"):
        run_part_c()


if __name__ == "__main__":
    main()
