"""Parameter-matched 7-method benchmark for 1D periodic dissipative wave propagation (RK4 rollout)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import wave_core as wc  # noqa: E402
from matched_baselines_common import (  # noqa: E402
    MatchedCNO,
    MatchedDeepONet,
    MatchedFNO,
    MatchedGNO,
    MatchedLOINN,
    real_dof,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [42, 43, 44, 45, 46]
ALL_METHODS = ["lgno", "mlp", "loinn", "cno", "deeponet", "fno", "gno"]


def build_wave_model(kind: str) -> nn.Module:
    if kind == "lgno":
        return wc.LocalWaveModel("LGNO")
    if kind == "mlp":
        return wc.LocalWaveModel("localMLP")
    if kind == "loinn":
        m = MatchedLOINN(2, 2, hidden=15, ndim=1)
        head = m.net[-1]
    elif kind == "deeponet":
        m = MatchedDeepONet(2, 2, pool_size=16, hidden=12, p=8, trunk_depth=2, ndim=1)
        head = m.branch[-1]
    elif kind == "gno":
        m = MatchedGNO(2, 2, hidden=7, layers=2, ndim=1)
        head = m.proj
    elif kind == "cno":
        m = MatchedCNO(2, 2, hidden=7, depth=2, ndim=1)
        head = m.proj
    elif kind == "fno":
        m = MatchedFNO(2, 2, hidden=6, modes=4, depth=2, ndim=1, use_grid=False)
        head = m.proj
    else:
        raise ValueError(f"Unknown method: {kind}")
    nn.init.zeros_(head.weight)
    if head.bias is not None:
        nn.init.zeros_(head.bias)
    return m


def eval_rk4(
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


def main() -> None:
    parser = argparse.ArgumentParser(description="1D Dissipative Wave 7-method matched-DOF benchmark.")
    parser.add_argument("--methods", nargs="+", default=ALL_METHODS)
    parser.add_argument("--updates", type=int, default=20000)
    parser.add_argument("--integrator-sweep", action="store_true", help="Run Euler/Heun/RK4 step-size sweep on frozen LGNO weights.")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    data = wc.training_data()
    inputs = torch.as_tensor(data["input"], device=DEVICE)
    targets = torch.as_tensor(data["target"], device=DEVICE)
    q_rms = torch.as_tensor(data["q_rms"], dtype=torch.float32, device=DEVICE)
    h_grid = 1.0 / wc.N_GRID
    head_loss_scale = float(data["head_loss_scale"])

    t_ind = np.linspace(0.0, 1.0, 129)
    true_ind_np = np.stack([wc.trajectory(s, t_ind) for s in range(9001, 9009)], axis=0)
    q0_ind = torch.as_tensor(true_ind_np[:, 0], dtype=torch.float32, device=DEVICE)
    true_ind_t = torch.as_tensor(true_ind_np, dtype=torch.float64, device=DEVICE)

    t_cont = np.linspace(0.25, 1.0, 97)
    true_cont_np = wc.trajectory(9000, t_cont)[None]
    q0_cont = torch.as_tensor(true_cont_np[:, 0], dtype=torch.float32, device=DEVICE)
    true_cont_t = torch.as_tensor(true_cont_np, dtype=torch.float64, device=DEVICE)

    t_all = time.monotonic()
    records = []
    for kind in args.methods:
        for seed in SEEDS:
            wc.set_seed(seed)
            model = build_wave_model(kind).to(DEVICE).train()
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=args.updates)
            bgen = torch.Generator(device="cpu").manual_seed(seed + 1000)

            t0 = time.monotonic()
            for _ in range(args.updates):
                idx = torch.randint(len(inputs), (8,), generator=bgen, device="cpu").to(DEVICE)
                opt.zero_grad(set_to_none=True)
                pred = model(inputs[idx]) * head_loss_scale
                loss = (pred - targets[idx]).square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            t_sec = time.monotonic() - t0

            model.eval()
            fin_c, cont_l2 = eval_rk4(model, q0_cont, true_cont_t, q_rms, h_grid, 0.25, 1.0)
            fin_i, ind_l2 = eval_rk4(model, q0_ind, true_ind_t, q_rms, h_grid, 0.0, 1.0)
            int_sweep = None
            if args.integrator_sweep and kind == "lgno":
                dt0 = 1.0 / 512.0
                int_sweep = {}
                for sch in ("euler", "heun", "rk4"):
                    int_sweep[sch] = {}
                    for mult in (0.25, 0.5, 1.0, 2.0, 4.0):
                        dt = dt0 * mult
                        n_st = int(round(1.0 / dt))
                        cur = q0_ind.clone()
                        ok = True
                        with torch.no_grad():
                            for _ in range(n_st):
                                rhs = lambda qp: model(qp / q_rms) * (q_rms / h_grid)
                                if sch == "euler":
                                    cur = cur + dt * rhs(cur)
                                elif sch == "heun":
                                    k1 = rhs(cur)
                                    cur = cur + 0.5 * dt * (k1 + rhs(cur + dt * k1))
                                else:
                                    k1 = rhs(cur)
                                    k2 = rhs(cur + 0.5 * dt * k1)
                                    k3 = rhs(cur + 0.5 * dt * k2)
                                    k4 = rhs(cur + dt * k3)
                                    cur = cur + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                                if not torch.isfinite(cur).all() or float(cur.abs().max().item()) > 1e3:
                                    ok = False
                                    break
                        e_end = float(torch.linalg.vector_norm(cur.double() - true_ind_t[:, -1]) / torch.linalg.vector_norm(true_ind_t[:, -1])) if ok else None
                        int_sweep[sch][f"{mult:g}x"] = {"finite": ok, "final_l2": e_end}
            records.append({
                "kind": kind,
                "seed": seed,
                "dof": real_dof(model),
                "train_sec": round(t_sec, 2),
                "fin_c": fin_c,
                "cont_l2": cont_l2,
                "fin_i": fin_i,
                "ind_l2": ind_l2,
                "integrator_sweep": int_sweep,
            })

        rs = [r for r in records if r["kind"] == kind]
        c_ok = [r["cont_l2"] for r in rs if r["fin_c"]]
        i_ok = [r["ind_l2"] for r in rs if r["fin_i"]]
        c_str = f"{np.mean(c_ok):.4f}+-{np.std(c_ok, ddof=0):.4f}" if len(c_ok) == 5 else f"{len(c_ok)}/5"
        i_str = f"{np.mean(i_ok):.4f}+-{np.std(i_ok, ddof=0):.4f}" if len(i_ok) == 5 else f"{len(i_ok)}/5"
        print(f"[Wave1D] {kind:10s} dof={rs[0]['dof']:4d} cont={c_str} unseen={i_str}", flush=True)

    summary = []
    for kind in args.methods:
        rs = [r for r in records if r["kind"] == kind]
        c_ok = [r["cont_l2"] for r in rs if r["fin_c"]]
        i_ok = [r["ind_l2"] for r in rs if r["fin_i"]]
        summary.append({
            "kind": kind,
            "dof": rs[0]["dof"],
            "train_sec_mean": float(np.mean([r["train_sec"] for r in rs])),
            "c_complete": len(c_ok),
            "c_l2_mean": float(np.mean(c_ok)) if len(c_ok) == 5 else None,
            "c_l2_sd": float(np.std(c_ok, ddof=0)) if len(c_ok) == 5 else None,
            "i_complete": len(i_ok),
            "i_l2_mean": float(np.mean(i_ok)) if len(i_ok) == 5 else None,
            "i_l2_sd": float(np.std(i_ok, ddof=0)) if len(i_ok) == 5 else None,
        })
    out_file = args.output / "summary.json"
    out_file.write_text(
        json.dumps({"elapsed_sec": round(time.monotonic() - t_all, 2), "summary": summary, "raw": records}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
