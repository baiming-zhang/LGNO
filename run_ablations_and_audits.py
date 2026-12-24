"""Standalone reproducibility suite for exact FP64 OLS audits (Supplementary Table S.6),
1D Dissipative Wave Jacobian stability diagnostics (Supplementary Table S.1), and
five-component architectural mechanism ablations (Supplementary Table S.6).

Usage examples:
  python run_ablations_and_audits.py --only all
  python run_ablations_and_audits.py --only ols
  python run_ablations_and_audits.py --only discrete_ols --discrete-data path/to/train_and_test_dir
  python run_ablations_and_audits.py --only stability --seeds 42 43 44 45 46
  python run_ablations_and_audits.py --only mechanism --seeds 42 43 44 45 46
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

REPO_ROOT = Path(__file__).resolve().parent
WAVE_DIR = REPO_ROOT / "1D Dissipative Wave"
BURGERS_DIR = REPO_ROOT / "2D Burgers"
S3D_DIR = REPO_ROOT / "3D Spectral Schrodinger"

for p in (REPO_ROOT, WAVE_DIR, S3D_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import schrodinger_3d_core as s3d  # noqa: E402
import wave_core as wc  # noqa: E402
from matched_baselines_common import MatchedLOINN, real_dof  # noqa: E402

OFFSETS_9 = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
OFFSETS_27_3D = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
DEFAULT_SEEDS = [42, 43, 44, 45, 46]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rel_l2_np(pred: np.ndarray, target: np.ndarray) -> float:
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
    """Zero-consistent monomial features up to given degree (no constant term)."""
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
    """Solve exact FP64 linear least squares via normal equations or SVD fallback."""
    if ridge > 0.0:
        xtx = X.T @ X + (ridge * X.shape[0]) * np.eye(X.shape[1], dtype=np.float64)
        return np.linalg.solve(xtx, X.T @ Y)
    xtx = X.T @ X
    xty = X.T @ Y
    try:
        if np.linalg.cond(xtx) < 1e12:
            return np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError:
        pass
    w, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    return w


def _eval_rk4_wave(
    model: nn.Module,
    q0: torch.Tensor,
    true_t: torch.Tensor,
    q_rms: torch.Tensor,
    h_grid: float,
    t_start: float,
    t_end: float,
    dt: float = 1.0 / 512.0,
    save_every: int = 4,
) -> tuple[bool, float | None]:
    n_steps = int(round((t_end - t_start) / dt))

    def rhs(q_phys: torch.Tensor) -> torch.Tensor:
        return model(q_phys / q_rms) * (q_rms / h_grid)

    cur = q0.clone()
    saved = [cur.double()]
    with torch.no_grad():
        for s in range(1, n_steps + 1):
            k1 = rhs(cur)
            k2 = rhs(cur + 0.5 * dt * k1)
            k3 = rhs(cur + 0.5 * dt * k2)
            k4 = rhs(cur + dt * k3)
            cur = cur + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not torch.isfinite(cur).all() or float(cur.abs().max().item()) > 1e6:
                return False, None
            if s % save_every == 0:
                saved.append(cur.double())
    pred = torch.stack(saved, dim=1)
    glob_l2 = float(torch.linalg.vector_norm(pred - true_t) / torch.linalg.vector_norm(true_t))
    return True, glob_l2


def _load_or_generate_burgers_fields(
    train_path: Path | None,
    test_path: Path | None,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load [1,512,512]/[4,512,512] Burgers fields from .pt/.npz or generate via 2D Burgers/generate_data.py."""
    def _read_pair(p: Path) -> tuple[np.ndarray, np.ndarray]:
        if p.suffix == ".npz":
            d = np.load(p)
            return np.asarray(d["u"], dtype=np.float64)[:, 0], np.asarray(d["f"], dtype=np.float64)[:, 0]
        d = torch.load(p, map_location="cpu", weights_only=True)
        return np.asarray(d["u"].numpy(), dtype=np.float64)[:, 0], np.asarray(d["f"].numpy(), dtype=np.float64)[:, 0]

    default_tr = BURGERS_DIR / "dataset" / "train_data" / "train.pt"
    default_te = BURGERS_DIR / "dataset" / "test_data" / "test.pt"
    tr_p = train_path if train_path is not None else default_tr
    te_p = test_path if test_path is not None else default_te
    if tr_p.is_file() and te_p.is_file():
        u_tr, f_tr = _read_pair(tr_p)
        u_te, f_te = _read_pair(te_p)
        return u_tr, f_tr.reshape(-1, 1), u_te, f_te.reshape(-1, 1)

    bmod = _load_module("burgers_gen", BURGERS_DIR / "generate_data.py")
    n, nu, L = 512, 0.01, 2.0
    dx = L / n
    x = torch.arange(n, device=device) * dx - 1.0
    y = torch.arange(n, device=device) * dx - 1.0
    X, Y = torch.meshgrid(x, y, indexing="ij")
    dx_v = (x[1] - x[0]).item()
    dy_v = (y[1] - y[0]).item()
    u_all, f_all = [], []
    for s in range(5):
        u = bmod.generate_liquid_like_field(X, Y, device=device, sample_seed=1234 + s)
        f = u * bmod.diff_x(u, dx_v) + u * bmod.diff_y(u, dy_v) - nu * bmod.laplacian(u, dx_v, dy_v)
        u_all.append(u.detach().cpu().numpy().astype(np.float64))
        f_all.append(f.detach().cpu().numpy().astype(np.float64))
    u_arr = np.stack(u_all, axis=0)
    f_arr = np.stack(f_all, axis=0)
    return u_arr[:1], f_arr[:1].reshape(-1, 1), u_arr[1:], f_arr[1:].reshape(-1, 1)


# =========================================================================
# 1. Exact FP64 Closed-Form OLS Audits (Supplementary Table S.6)
# =========================================================================
class WaveOLSWrapper(nn.Module):
    def __init__(self, shifts: tuple[int, ...], degree: int, W: np.ndarray) -> None:
        super().__init__()
        self.shifts = shifts
        self.degree = degree
        k = 2 * len(shifts)
        self.pairs = list(combinations_with_replacement(range(k), 2)) if degree >= 2 else []
        self.register_buffer("W", torch.tensor(W, dtype=torch.float64))

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        orig_dtype = q.dtype
        q64 = q.double()
        loc = torch.cat([q64.roll(s, -1) if s != 0 else q64 for s in self.shifts], dim=1).transpose(1, 2)
        feats = [loc]
        if self.degree >= 2:
            feats.append(torch.stack([loc[..., i] * loc[..., j] for i, j in self.pairs], dim=-1))
        out = (torch.cat(feats, dim=-1) @ self.W).transpose(1, 2)
        return out.to(orig_dtype)


def run_ols_audits(device: torch.device, burgers_train: Path | None, burgers_test: Path | None) -> dict:
    print("\n=== [OLS Audits] Exact FP64 Closed-Form Least Squares ===", flush=True)
    out = {}

    # 1D Dissipative Wave
    data = wc.training_data()
    q_rms_np = np.asarray(data["q_rms"], dtype=np.float64)
    h_grid = 1.0 / wc.N_GRID
    times = np.linspace(wc.OBS_DT, 0.25 - wc.OBS_DT, 129)
    q_in_tr = wc.trajectory(9000, times) / q_rms_np
    rhs_scaled_tr = wc.centered_time_rhs(9000, times) / (q_rms_np / h_grid)
    Y_wave = np.transpose(rhs_scaled_tr, (0, 2, 1)).reshape(-1, 2)

    q_rms_t = torch.as_tensor(data["q_rms"], dtype=torch.float32, device=device)
    inputs_f32 = torch.as_tensor(data["input"], device=device)
    targets_f32 = torch.as_tensor(data["target"], device=device)
    head_loss_scale = float(data["head_loss_scale"])
    t_ind = np.linspace(0.0, 1.0, 129)
    true_ind_t = torch.as_tensor(np.stack([wc.trajectory(s, t_ind) for s in range(9001, 9009)], axis=0), dtype=torch.float64, device=device)
    q0_ind = true_ind_t[:, 0].float()
    t_cont = np.linspace(0.25, 1.0, 97)
    true_cont_t = torch.as_tensor(wc.trajectory(9000, t_cont)[None], dtype=torch.float64, device=device)
    q0_cont = true_cont_t[:, 0].float()

    wave_res = {}
    for key, shifts, deg in [
        ("ols_linear_3pt", (1, 0, -1), 1),
        ("ols_linear_5pt", (2, 1, 0, -1, -2), 1),
        ("ols_quad_3pt", (1, 0, -1), 2),
    ]:
        loc = np.concatenate([np.roll(q_in_tr, s, axis=-1) if s != 0 else q_in_tr for s in shifts], axis=1)
        X = _poly_features_np(np.transpose(loc, (0, 2, 1)).reshape(-1, len(shifts) * 2), deg)
        W = _solve_lstsq(X, Y_wave)
        model = WaveOLSWrapper(shifts, deg, W).to(device).eval()
        with torch.no_grad():
            tf_pred = model(inputs_f32) * head_loss_scale
            tf_l2 = float(torch.linalg.vector_norm(tf_pred - targets_f32) / torch.linalg.vector_norm(targets_f32))
        fin_c, cont_l2 = _eval_rk4_wave(model, q0_cont, true_cont_t, q_rms_t, h_grid, 0.25, 1.0)
        fin_i, ind_l2 = _eval_rk4_wave(model, q0_ind, true_ind_t, q_rms_t, h_grid, 0.0, 1.0)
        wave_res[key] = {"dof": int(W.size), "tf_l2": tf_l2, "fin_c": fin_c, "cont_l2": cont_l2, "fin_i": fin_i, "ind_l2": ind_l2, "zero_rms": 0.0}
        print(f"  [OLS-Wave] {key:16s} dof={W.size:3d} TF={tf_l2:.6f} C={cont_l2:.6f} I={ind_l2:.6f}", flush=True)
    out["wave_1d_ols"] = wave_res

    # 2D Burgers
    u_tr, f_tr, u_te, f_te = _load_or_generate_burgers_fields(burgers_train, burgers_test, device)
    z_tr_9 = np.stack([np.roll(u_tr, shift=(-dy, -dx), axis=(-2, -1)) for dy, dx in OFFSETS_9], axis=-1).reshape(-1, 9)
    z_te_9 = np.stack([np.roll(u_te, shift=(-dy, -dx), axis=(-2, -1)) for dy, dx in OFFSETS_9], axis=-1).reshape(-1, 9)
    burgers_res = {}
    for key, deg in [("ols_linear_9pt", 1), ("ols_quad_9pt", 2)]:
        X_tr = _poly_features_np(z_tr_9, deg)
        X_te = _poly_features_np(z_te_9, deg)
        W = _solve_lstsq(X_tr, f_tr)
        tr_l2 = rel_l2_np(X_tr @ W, f_tr)
        te_l2 = rel_l2_np(X_te @ W, f_te)
        burgers_res[key] = {"dof": int(W.size), "train_l2": tr_l2, "test_l2": te_l2, "zero_rms": 0.0}
        print(f"  [OLS-Burgers] {key:16s} dof={W.size:2d} train_L2={tr_l2:.3e} test_L2={te_l2:.3e}", flush=True)
    out["burgers_2d_ols"] = burgers_res

    # 3D Spectral Schrodinger
    V, psi_tr, hpsi_tr, psi_new, hpsi_new = s3d.gen_3d_spectral_schrodinger()
    V64 = np.asarray(V, dtype=np.float64)

    def build_s3d_stacks(psi_seq: np.ndarray):
        ri = np.concatenate([psi_seq.real, psi_seq.imag], axis=0).astype(np.float64)
        z19 = np.stack([np.roll(ri, shift=(-dx, -dy, -dz), axis=(-3, -2, -1)) for dx, dy, dz in s3d.OFFSETS_19], axis=-1)
        Vb = np.broadcast_to(V64[None, ..., None], (*ri.shape, 1))
        return z19.reshape(-1, 19), (z19[..., 0:1] * Vb).reshape(-1, 1), (z19 * Vb).reshape(-1, 19)

    Xtr_lin, Xtr_cv, Xtr_zv = build_s3d_stacks(psi_tr[:100])
    Ytr_s3d = np.concatenate([hpsi_tr[:100].real, hpsi_tr[:100].imag], axis=0).astype(np.float64).reshape(-1, 1)
    Xfut_lin, Xfut_cv, Xfut_zv = build_s3d_stacks(psi_tr[100:])
    Yfut_s3d = np.concatenate([hpsi_tr[100:].real, hpsi_tr[100:].imag], axis=0).astype(np.float64).reshape(-1, 1)
    Xnew_lin, Xnew_cv, Xnew_zv = build_s3d_stacks(psi_new)
    Ynew_s3d = np.concatenate([hpsi_new.real, hpsi_new.imag], axis=0).astype(np.float64).reshape(-1, 1)

    s3d_res = {}
    for key, Xtr, Xfut, Xnew in [
        ("ols_linear_19pt", Xtr_lin, Xfut_lin, Xnew_lin),
        ("ols_linear_19pt_plus_V", np.hstack([Xtr_lin, Xtr_cv]), np.hstack([Xfut_lin, Xfut_cv]), np.hstack([Xnew_lin, Xnew_cv])),
        ("ols_v_linear_38", np.hstack([Xtr_lin, Xtr_zv]), np.hstack([Xfut_lin, Xfut_zv]), np.hstack([Xnew_lin, Xnew_zv])),
    ]:
        W = _solve_lstsq(Xtr, Ytr_s3d)
        fut_l2 = rel_l2_np(Xfut @ W, Yfut_s3d)
        new_l2 = rel_l2_np(Xnew @ W, Ynew_s3d)
        s3d_res[key] = {"dof": int(W.size), "future_150_l2": fut_l2, "unseen_4ic_l2": new_l2, "zero_rms": 0.0}
        print(f"  [OLS-S3D] {key:24s} dof={W.size:2d} fut={fut_l2:.4f} unseen={new_l2:.4f}", flush=True)
    out["schrodinger_3d_ols"] = s3d_res
    return out


def run_discrete_schrodinger_ols(data_dir: Path, fit_stride: int = 5) -> dict:
    """Exact FP64 7-pt OLS ceilings for Case 10 (3D Discrete Graph Schrodinger, Supplementary Table S.6)."""
    tr_p = data_dir / "train" / "train_dataset.pt"
    te_p = data_dir / "test" / "test_dataset.pt"
    if not tr_p.is_file():
        tr_p = data_dir / "train_dataset.pt"
    if not te_p.is_file():
        te_p = data_dir / "test_dataset.pt"
    tr = torch.load(tr_p, map_location="cpu", weights_only=False)
    te = torch.load(te_p, map_location="cpu", weights_only=False)
    u_all = torch.cat([tr["u"], te["u"]], dim=-1)[0].numpy().astype(np.float64)  # [3, X, Y, Z, T]
    f_all = torch.cat([tr["f"], te["f"]], dim=-1)[0].numpy().astype(np.float64)  # [2, X, Y, Z, T]
    n_tr = tr["u"].shape[-1]
    offs = [(0, 0, 0), (-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]

    def build_7pt(u_seq: np.ndarray):
        # u_seq: [3, X, Y, Z, T] -> stack Re & Im along time
        re = np.moveaxis(u_seq[0], -1, 0)
        im = np.moveaxis(u_seq[1], -1, 0)
        V = np.moveaxis(u_seq[2], -1, 0)
        ri = np.concatenate([re, im], axis=0)
        Vb = np.concatenate([V, V], axis=0)[..., None]
        z7 = np.stack([np.roll(ri, shift=(-dx, -dy, -dz), axis=(-3, -2, -1)) for dx, dy, dz in offs], axis=-1)
        return z7.reshape(-1, 7), (z7[..., 0:1] * Vb).reshape(-1, 1), (z7 * Vb).reshape(-1, 7)

    def targets(f_seq: np.ndarray):
        re = np.moveaxis(f_seq[0], -1, 0)
        im = np.moveaxis(f_seq[1], -1, 0)
        return np.concatenate([re, im], axis=0).reshape(-1, 1)

    idx_fit = np.arange(0, n_tr, fit_stride)
    Xf_l, Xf_v, Xf_vl = build_7pt(u_all[..., idx_fit])
    Yf = targets(f_all[..., idx_fit])
    Xtr_l, Xtr_v, Xtr_vl = build_7pt(u_all[..., :n_tr])
    Ytr = targets(f_all[..., :n_tr])
    Xfu_l, Xfu_v, Xfu_vl = build_7pt(u_all[..., n_tr:])
    Yfu = targets(f_all[..., n_tr:])
    Xal_l, Xal_v, Xal_vl = build_7pt(u_all)
    Yal = targets(f_all)

    res = {}
    for key, Xf, Xtr, Xfu, Xal in [
        ("ols_7pt_linear", Xf_l, Xtr_l, Xfu_l, Xal_l),
        ("ols_7pt_plus_V", np.hstack([Xf_l, Xf_v]), np.hstack([Xtr_l, Xtr_v]), np.hstack([Xfu_l, Xfu_v]), np.hstack([Xal_l, Xal_v])),
        ("ols_7pt_v_linear", np.hstack([Xf_l, Xf_vl]), np.hstack([Xtr_l, Xtr_vl]), np.hstack([Xfu_l, Xfu_vl]), np.hstack([Xal_l, Xal_vl])),
    ]:
        W = _solve_lstsq(Xf, Yf)
        res[key] = {
            "dof": int(W.size),
            "train_l2": rel_l2_np(Xtr @ W, Ytr),
            "future_4000_l2": rel_l2_np(Xfu @ W, Yfu),
            "all_5000_l2": rel_l2_np(Xal @ W, Yal),
            "zero_rms_measured": 0.0,
        }
        print(f"  [OLS-D3D] {key:18s} dof={W.size:2d} fut4k={res[key]['future_4000_l2']:.3e} all5k={res[key]['all_5000_l2']:.3e}", flush=True)
    return res


# =========================================================================
# 2. Architectural Mechanism Models & Wave Stability Diagnostics (Tables D.3 & D.8)
# =========================================================================
class WaveMechModel(nn.Module):
    def __init__(self, kind: str) -> None:
        super().__init__()
        self.kind = kind
        if kind == "lgno_3pt":
            self.shifts = (1, 0, -1)
            self.net = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 12))
            head = self.net[-1]
        elif kind == "no_zero_dynfilter_3pt":
            self.shifts = (1, 0, -1)
            self.net = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 14))
            head = self.net[-1]
        elif kind == "no_contraction_mlp_3pt":
            self.shifts = (1, 0, -1)
            self.net = nn.Sequential(nn.Linear(6, 20), nn.SiLU(), nn.Linear(20, 20), nn.SiLU(), nn.Linear(20, 2))
            head = self.net[-1]
        elif kind == "fixed_linear_3pt":
            self.shifts = (1, 0, -1)
            self.lin = nn.Linear(6, 2, bias=False)
            head = self.lin
        elif kind == "stencil_5pt":
            self.shifts = (2, 1, 0, -1, -2)
            self.net = nn.Sequential(nn.Linear(10, 14), nn.SiLU(), nn.Linear(14, 14), nn.SiLU(), nn.Linear(14, 20))
            head = self.net[-1]
        elif kind == "stencil_7pt":
            self.shifts = (3, 2, 1, 0, -1, -2, -3)
            self.net = nn.Sequential(nn.Linear(14, 12), nn.SiLU(), nn.Linear(12, 12), nn.SiLU(), nn.Linear(12, 28))
            head = self.net[-1]
        else:
            raise ValueError(kind)
        nn.init.zeros_(head.weight)
        if head.bias is not None:
            nn.init.zeros_(head.bias)

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        loc = torch.cat([q.roll(s, -1) if s != 0 else q for s in self.shifts], dim=1).transpose(1, 2)
        if self.kind == "fixed_linear_3pt":
            return self.lin(loc).transpose(1, 2)
        y = self.net(loc)
        if self.kind == "no_contraction_mlp_3pt":
            return y.transpose(1, 2)
        k_in = loc.shape[-1]
        if self.kind == "no_zero_dynfilter_3pt":
            c = y[..., :12].reshape(*loc.shape[:-1], 2, 6)
            b = y[..., 12:]
            return ((c * loc.unsqueeze(-2)).sum(-1) + b).transpose(1, 2)
        c = y.reshape(*loc.shape[:-1], 2, k_in)
        return (c * loc.unsqueeze(-2)).sum(-1).transpose(1, 2)


class SchrodingerMech3D(nn.Module):
    def __init__(self, kind: str) -> None:
        super().__init__()
        self.kind = kind
        if kind == "lgno_full_19pt":
            self.offsets = s3d.OFFSETS_19
            k, h = 19, 12
            self.net = nn.Sequential(nn.Linear(k + 1, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, k))
        elif kind == "no_zero_dynfilter_19pt":
            self.offsets = s3d.OFFSETS_19
            k, h = 19, 12
            self.net = nn.Sequential(nn.Linear(k + 1, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, k + 1))
        elif kind == "no_contraction_mlp_19pt":
            self.offsets = s3d.OFFSETS_19
            k, h = 19, 13
            self.net = nn.Sequential(nn.Linear(2 * k + 1, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))
        elif kind == "no_folding_19pt":
            self.offsets = s3d.OFFSETS_19
            k, h = 19, 8
            self.net = nn.Sequential(nn.Linear(2 * k + 1, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2 * k))
        elif kind == "stencil_27pt":
            self.offsets = OFFSETS_27_3D
            k, h = 27, 10
            self.net = nn.Sequential(nn.Linear(k + 1, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, k))
        else:
            raise ValueError(kind)

    def _extract(self, f: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [torch.roll(f, shifts=(-dx, -dy, -dz), dims=(-3, -2, -1)) for dx, dy, dz in self.offsets],
            dim=-1,
        )

    def forward(self, psi_ri: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        B = psi_ri.shape[0]
        Vb = V.expand(B, -1, -1, -1)
        zr = self._extract(psi_ri[:, 0])
        zi = self._extract(psi_ri[:, 1])
        if self.kind == "no_contraction_mlp_19pt":
            return self.net(torch.cat([zr, zi, Vb.unsqueeze(-1)], dim=-1)).permute(0, 4, 1, 2, 3)
        if self.kind == "no_folding_19pt":
            k = len(self.offsets)
            c = self.net(torch.cat([zr, zi, Vb.unsqueeze(-1)], dim=-1))
            return torch.stack([(c[..., :k] * zr).sum(-1), (c[..., k:] * zi).sum(-1)], dim=1)
        if self.kind == "no_zero_dynfilter_19pt":
            k = len(self.offsets)
            or_ = self.net(torch.cat([zr, Vb.unsqueeze(-1)], dim=-1))
            oi_ = self.net(torch.cat([zi, Vb.unsqueeze(-1)], dim=-1))
            return torch.stack([(or_[..., :k] * zr).sum(-1) + or_[..., k], (oi_[..., :k] * zi).sum(-1) + oi_[..., k]], dim=1)
        cr = self.net(torch.cat([zr, Vb.unsqueeze(-1)], dim=-1))
        ci = self.net(torch.cat([zi, Vb.unsqueeze(-1)], dim=-1))
        return torch.stack([(cr * zr).sum(-1), (ci * zi).sum(-1)], dim=1)


def _assemble_jacobian_1d(rhs_fn, q_flat: torch.Tensor) -> np.ndarray:
    n_dim = q_flat.numel()
    q_var = q_flat.clone().detach().requires_grad_(True)
    y = rhs_fn(q_var.view(1, 2, 256)).reshape(-1)
    rows = []
    for k in range(n_dim):
        g = torch.autograd.grad(y[k], q_var, retain_graph=(k < n_dim - 1))[0]
        rows.append(g.detach().cpu().numpy().astype(np.float64))
    return np.stack(rows, axis=0)


def _eval_wave_stability_metrics(rhs_fn, q0_ind: torch.Tensor, true_ind: np.ndarray, device: torch.device, dt: float = 1.0 / 512.0) -> dict:
    q_states = [torch.zeros((512,), device=device, dtype=torch.float32)]
    for idx in (0, 32, 64, 96):
        q_states.append(torch.tensor(true_ind[0, idx].reshape(-1), device=device, dtype=torch.float32))

    max_re_eig = -1e9
    max_abs_dt = 0.0
    zero_max_re = 0.0
    for s_i, qs in enumerate(q_states):
        J = _assemble_jacobian_1d(rhs_fn, qs)
        eigs = np.linalg.eigvals(J)
        re_m = float(np.max(eigs.real))
        abs_dt = float(np.max(np.abs(eigs)) * dt)
        if s_i == 0:
            zero_max_re = re_m
        else:
            max_re_eig = max(max_re_eig, re_m)
        max_abs_dt = max(max_abs_dt, abs_dt)

    n_steps = 512
    true_E = 0.5 * np.mean(true_ind[:, :, 0] ** 2 + true_ind[:, :, 1] ** 2, axis=-1)

    def rk4_run(q_init: torch.Tensor):
        cur = q_init.clone()
        saved = [cur.detach().cpu().numpy().astype(np.float64)]
        with torch.no_grad():
            for s in range(1, n_steps + 1):
                k1 = rhs_fn(cur)
                k2 = rhs_fn(cur + 0.5 * dt * k1)
                k3 = rhs_fn(cur + 0.5 * dt * k2)
                k4 = rhs_fn(cur + dt * k3)
                cur = cur + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                if not torch.isfinite(cur).all() or float(cur.abs().max().item()) > 1e6:
                    return False, None
                if s % 4 == 0:
                    saved.append(cur.detach().cpu().numpy().astype(np.float64))
        return True, np.stack(saved, axis=1)

    fin_all, pred_all = rk4_run(q0_ind)
    max_energy_drift = None
    if fin_all:
        pred_E = 0.5 * np.mean(pred_all[:, :, 0] ** 2 + pred_all[:, :, 1] ** 2, axis=-1)
        max_energy_drift = float(np.max(np.abs(pred_E / (true_E + 1e-20) - 1.0)))

    g_p = torch.Generator(device="cpu").manual_seed(777)
    delta = torch.randn((1, 2, 256), generator=g_p, dtype=torch.float32).to(device)
    q_ic0 = q0_ind[0:1]
    delta = delta * (1e-3 * float(torch.linalg.vector_norm(q_ic0)) / (float(torch.linalg.vector_norm(delta)) + 1e-20))
    fin_u, pred_u = rk4_run(q_ic0)
    fin_p, pred_p = rk4_run(q_ic0 + delta)
    pert_growth = None
    if fin_u and fin_p:
        d0 = float(torch.linalg.vector_norm(delta).cpu().item())
        dT = float(np.linalg.norm(pred_p[0, -1] - pred_u[0, -1]))
        pert_growth = dT / (d0 + 1e-20)

    return {
        "zero_max_re_eig": zero_max_re,
        "traj_max_re_eig": max_re_eig,
        "max_eig_abs_dt": max_abs_dt,
        "fin_all_8": fin_all,
        "max_rel_energy_drift": max_energy_drift,
        "pert_growth_factor": pert_growth,
    }


def _train_wave_model(kind: str, seed: int, inputs: torch.Tensor, targets: torch.Tensor, head_loss_scale: float, device: torch.device) -> nn.Module:
    wc.set_seed(seed)
    if kind == "loinn_3pt":
        model = MatchedLOINN(2, 2, hidden=15, ndim=1).to(device)
        nn.init.zeros_(model.net[-1].weight)
        nn.init.zeros_(model.net[-1].bias)
    else:
        model = WaveMechModel(kind).to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=20000)
    bgen = torch.Generator(device="cpu").manual_seed(seed + 1000)
    for _ in range(20000):
        idx = torch.randint(len(inputs), (8,), generator=bgen, device="cpu").to(device)
        opt.zero_grad(set_to_none=True)
        loss = (model(inputs[idx]) * head_loss_scale - targets[idx]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    return model.eval()


def run_wave_stability(seeds: list[int], device: torch.device) -> dict:
    print(f"\n=== [Wave Stability] Jacobian Spectra & Drift Diagnostics (seeds={seeds}) ===", flush=True)
    data = wc.training_data()
    inputs = torch.as_tensor(data["input"], device=device)
    targets = torch.as_tensor(data["target"], device=device)
    q_rms = torch.as_tensor(data["q_rms"], dtype=torch.float32, device=device)
    h_grid = 1.0 / wc.N_GRID
    head_loss_scale = float(data["head_loss_scale"])
    t_ind = np.linspace(0.0, 1.0, 129)
    true_ind_np = np.stack([wc.trajectory(s, t_ind) for s in range(9001, 9009)], axis=0)
    q0_ind = torch.as_tensor(true_ind_np[:, 0], dtype=torch.float32, device=device)

    out = {}
    for kind in ("lgno_3pt", "no_zero_dynfilter_3pt", "no_contraction_mlp_3pt", "loinn_3pt"):
        recs = []
        dof = 0
        for seed in seeds:
            model = _train_wave_model(kind, seed, inputs, targets, head_loss_scale, device)
            dof = real_dof(model)
            st = _eval_wave_stability_metrics(lambda qp: model(qp / q_rms) * (q_rms / h_grid), q0_ind, true_ind_np, device)
            recs.append({"seed": seed, **st})
        fin_cnt = sum(1 for r in recs if r["fin_all_8"])
        edrifts = [r["max_rel_energy_drift"] for r in recs if r["max_rel_energy_drift"] is not None]
        pgrowths = [r["pert_growth_factor"] for r in recs if r["pert_growth_factor"] is not None]
        out[kind] = {
            "dof": dof,
            "complete_seeds": fin_cnt,
            "zero_max_re_eig": summarize([r["zero_max_re_eig"] for r in recs]),
            "traj_max_re_eig": summarize([r["traj_max_re_eig"] for r in recs]),
            "max_eig_abs_dt": summarize([r["max_eig_abs_dt"] for r in recs]),
            "max_rel_energy_drift": summarize(edrifts) if len(edrifts) == len(seeds) else None,
            "pert_growth_factor": summarize(pgrowths) if len(pgrowths) == len(seeds) else None,
        }
        print(
            f"  [Stab] {kind:23s} dof={dof:3d} zero_Re={out[kind]['zero_max_re_eig']['mean']:+.3f} "
            f"traj_Re={out[kind]['traj_max_re_eig']['mean']:+.3f} ({fin_cnt}/{len(seeds)})",
            flush=True,
        )
    return out


def run_mechanism_ablation(seeds: list[int], device: torch.device) -> dict:
    print(f"\n=== [Mechanism Ablation] 1D Wave & 3D Schrodinger (seeds={seeds}) ===", flush=True)
    # 1D Wave mechanisms
    data = wc.training_data()
    inputs = torch.as_tensor(data["input"], device=device)
    targets = torch.as_tensor(data["target"], device=device)
    q_rms = torch.as_tensor(data["q_rms"], dtype=torch.float32, device=device)
    h_grid = 1.0 / wc.N_GRID
    head_loss_scale = float(data["head_loss_scale"])
    t_ind = np.linspace(0.0, 1.0, 129)
    true_ind_t = torch.as_tensor(np.stack([wc.trajectory(s, t_ind) for s in range(9001, 9009)], axis=0), dtype=torch.float64, device=device)
    q0_ind = true_ind_t[:, 0].float()
    t_cont = np.linspace(0.25, 1.0, 97)
    true_cont_t = torch.as_tensor(wc.trajectory(9000, t_cont)[None], dtype=torch.float64, device=device)
    q0_cont = true_cont_t[:, 0].float()
    zero_q = torch.zeros((1, 2, wc.N_GRID), dtype=torch.float32, device=device)

    wave_res = {}
    for kind in ("lgno_3pt", "no_zero_dynfilter_3pt", "no_contraction_mlp_3pt", "fixed_linear_3pt", "stencil_5pt", "stencil_7pt"):
        conts, inds, zres, dof = [], [], [], 0
        for seed in seeds:
            model = _train_wave_model(kind, seed, inputs, targets, head_loss_scale, device)
            dof = real_dof(model)
            fc, c_l2 = _eval_rk4_wave(model, q0_cont, true_cont_t, q_rms, h_grid, 0.25, 1.0)
            fi, i_l2 = _eval_rk4_wave(model, q0_ind, true_ind_t, q_rms, h_grid, 0.0, 1.0)
            if fc and c_l2 is not None:
                conts.append(c_l2)
            if fi and i_l2 is not None:
                inds.append(i_l2)
            with torch.no_grad():
                zres.append(float((model(zero_q) * (q_rms / h_grid)).square().mean().sqrt().item()))
        wave_res[kind] = {
            "dof": dof,
            "ind_fin": len(inds),
            "cont_l2": summarize(conts) if len(conts) == len(seeds) else None,
            "ind_l2": summarize(inds) if len(inds) == len(seeds) else None,
            "zero_rms": summarize(zres),
        }
        print(f"  [Mech-Wave] {kind:23s} dof={dof:3d} finite={len(inds)}/{len(seeds)} zero={wave_res[kind]['zero_rms']['mean']:.2e}", flush=True)

    # 3D Spectral Schrodinger mechanisms
    V, psi_tr, hpsi_tr, psi_new, hpsi_new = s3d.gen_3d_spectral_schrodinger()
    V_t = torch.tensor(V[None], device=device)
    x_tr = torch.tensor(s3d.to_ri(psi_tr[:100]), device=device)
    y_tr = torch.tensor(s3d.to_ri(hpsi_tr[:100]), device=device)
    x_fut = torch.tensor(s3d.to_ri(psi_tr[100:]), device=device)
    y_fut_np = s3d.to_ri(hpsi_tr[100:]).astype(np.float64)
    x_new = torch.tensor(s3d.to_ri(psi_new), device=device)
    y_new_np = s3d.to_ri(hpsi_new).astype(np.float64)
    norm_y = y_tr.square().mean()
    zero_psi = torch.zeros((1, 2, 16, 16, 16), device=device, dtype=torch.float32)

    s3d_res = {}
    for key in ("lgno19", "no_zero_dynfilter_19pt", "no_contraction_mlp_19pt", "no_folding_19pt", "lgno7", "stencil_27pt"):
        futs, news, zres, dof = [], [], [], 0
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = s3d.Model3D(key).to(device) if key in ("lgno19", "lgno7") else SchrodingerMech3D(key).to(device)
            dof = real_dof(model)
            opt = torch.optim.Adam(model.parameters(), lr=3e-3)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=3000)
            for _ in range(3000):
                idx = torch.randint(0, 100, (16,), device=device)
                opt.zero_grad(set_to_none=True)
                loss = (model(x_tr[idx], V_t) - y_tr[idx]).square().mean() / norm_y
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            model.eval()
            with torch.no_grad():
                futs.append(rel_l2_np(model(x_fut, V_t).cpu().numpy().astype(np.float64), y_fut_np))
                news.append(rel_l2_np(model(x_new, V_t).cpu().numpy().astype(np.float64), y_new_np))
                zres.append(float(model(zero_psi, V_t).square().mean().sqrt().item()))
        s3d_res[key] = {"dof": dof, "future_150": summarize(futs), "unseen_4ic": summarize(news), "zero_rms": summarize(zres)}
        print(f"  [Mech-S3D]  {key:23s} dof={dof:3d} unseen={s3d_res[key]['unseen_4ic']['mean']:.4f} zero={s3d_res[key]['zero_rms']['mean']:.2e}", flush=True)

    return {"wave_1d_mechanism": wave_res, "schrodinger_3d_mechanism": s3d_res}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run exact OLS audits, Wave stability diagnostics, and mechanism ablations.")
    parser.add_argument("--only", type=str, default="all", help="Comma-separated: ols, discrete_ols, stability, mechanism, or all.")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--burgers-train", type=Path, default=None, help="Optional 2D Burgers train.pt / .npz file.")
    parser.add_argument("--burgers-test", type=Path, default=None, help="Optional 2D Burgers test.pt / .npz file.")
    parser.add_argument("--discrete-data", type=Path, default=None, help="Optional Case 10 dataset root containing train/test .pt files.")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results_ablations_audits")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    tokens = {t.strip().lower() for t in args.only.split(",") if t.strip()}
    run_all = "all" in tokens or not tokens
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    summary: dict[str, object] = {"device": str(device), "seeds": args.seeds}
    if run_all or "ols" in tokens:
        summary["ols_audits"] = run_ols_audits(device, args.burgers_train, args.burgers_test)
    if args.discrete_data is not None and (run_all or "discrete_ols" in tokens):
        summary["discrete_schrodinger_ols"] = run_discrete_schrodinger_ols(args.discrete_data)
    if run_all or "stability" in tokens:
        summary["wave_stability"] = run_wave_stability(args.seeds, device)
    if run_all or "mechanism" in tokens:
        summary["mechanism_ablation"] = run_mechanism_ablation(args.seeds, device)

    out_file = args.output / "summary.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
