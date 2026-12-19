"""Parameter-matched 7-method benchmark on 2D Gray-Scott (T=150 continuation and 80 unseen-IC runs)."""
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

import gray_scott_core as gsc  # noqa: E402
from matched_baselines_common import (  # noqa: E402
    MatchedCNO,
    MatchedDeepONet,
    MatchedFNO,
    MatchedGNO,
    real_dof,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [42, 43, 44, 45, 46]
ALL_METHODS = ["lgno", "loinn", "cno", "gno", "mlpconv", "deeponet", "fno"]


def build_gs_model(kind: str, lgno_hidden: int = 20) -> nn.Module:
    if kind in ("lgno", "mlpconv"):
        return gsc.LocalGS(kind, hidden=lgno_hidden if kind == "lgno" else 32)
    if kind == "loinn":
        m = gsc.GS_LOINN(hidden=24)
        head = m.net[-1]
    elif kind == "deeponet":
        m = MatchedDeepONet(2, 2, pool_size=6, hidden=22, p=16, trunk_depth=2, ndim=2)
        head = m.branch[-1]
    elif kind == "fno":
        m = MatchedFNO(2, 2, hidden=10, modes=2, depth=2, ndim=2, use_grid=False)
        head = m.proj
    elif kind == "cno":
        m = MatchedCNO(2, 2, hidden=8, depth=2, ndim=2)
        head = m.proj
    elif kind == "gno":
        m = MatchedGNO(2, 2, hidden=12, layers=2, ndim=2)
        head = m.proj
    else:
        raise ValueError(f"Unknown method: {kind}")
    nn.init.zeros_(head.weight)
    if head.bias is not None:
        nn.init.zeros_(head.bias)
    return m


def rk4_gs(
    model: nn.Module,
    q0: torch.Tensor,
    q_rms: torch.Tensor,
    y_rms: torch.Tensor,
    steps: int,
    dt: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    def rhs(q: torch.Tensor) -> torch.Tensor:
        return model(q / q_rms) * y_rms

    cur = q0.clone()
    B = cur.shape[0]
    alive = torch.ones(B, dtype=torch.bool, device=cur.device)
    traj = [cur.double()]
    with torch.no_grad():
        for _ in range(steps):
            k1 = rhs(cur)
            k2 = rhs(cur + 0.5 * dt * k1)
            k3 = rhs(cur + 0.5 * dt * k2)
            k4 = rhs(cur + dt * k3)
            nxt = cur + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            bad = (~torch.isfinite(nxt).all(dim=(1, 2, 3))) | (nxt.abs().amax(dim=(1, 2, 3)) > 1e6)
            if bad.any():
                alive = alive & (~bad)
                if not alive.any():
                    return alive, None
                nxt = torch.where(alive.view(B, 1, 1, 1), nxt, torch.zeros_like(nxt))
            cur = nxt
            traj.append(cur.double())
    return alive, torch.stack(traj, dim=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="2D Gray-Scott matched-DOF benchmark.")
    parser.add_argument("--methods", nargs="+", default=ALL_METHODS)
    parser.add_argument("--updates", type=int, default=20000)
    parser.add_argument("--hidden", type=int, default=20, help="Hidden width for LGNO (default 20 -> 1,556 DOF).")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    x_tr_np, y_tr_np, c_true_np, ind_true_np = gsc.generate_gray_scott_dataset()
    q_rms_np = np.sqrt(np.mean(x_tr_np ** 2, axis=(0, 2, 3)))[None, :, None, None]
    y_rms_np = np.sqrt(np.mean(y_tr_np ** 2, axis=(0, 2, 3)))[None, :, None, None]
    x_tr = torch.tensor(x_tr_np / q_rms_np, dtype=torch.float32, device=DEVICE)
    y_tr = torch.tensor(y_tr_np / y_rms_np, dtype=torch.float32, device=DEVICE)
    q_rms = torch.tensor(q_rms_np, dtype=torch.float32, device=DEVICE)
    y_rms = torch.tensor(y_rms_np, dtype=torch.float32, device=DEVICE)

    c_true_t = torch.tensor(c_true_np, dtype=torch.float64, device=DEVICE)
    ind_true_t = torch.tensor(ind_true_np, dtype=torch.float64, device=DEVICE)
    q0_c = torch.tensor(c_true_np[0:1], dtype=torch.float32, device=DEVICE)
    q0_i = torch.tensor(ind_true_np[:, 0], dtype=torch.float32, device=DEVICE)

    t_all = time.monotonic()
    records = []
    for kind in args.methods:
        for seed in SEEDS:
            torch.manual_seed(seed)
            np.random.seed(seed)
            m = build_gs_model(kind, lgno_hidden=args.hidden).to(DEVICE).train()
            opt = torch.optim.Adam(m.parameters(), lr=1e-3)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=args.updates)
            bgen = torch.Generator(device="cpu").manual_seed(seed + 2000)

            t0 = time.monotonic()
            for _ in range(args.updates):
                idx = torch.randint(len(x_tr), (8,), generator=bgen, device="cpu").to(DEVICE)
                opt.zero_grad(set_to_none=True)
                loss = (m(x_tr[idx]) - y_tr[idx]).square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                sched.step()
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            t_sec = round(time.monotonic() - t0, 1)

            m.eval()
            with torch.no_grad():
                alive_c, pred_c = rk4_gs(m, q0_c, q_rms, y_rms, 150, dt=1.0)
                c150_ok = pred_c is not None and bool(alive_c[0])
                c150_l2 = (
                    float(torch.linalg.vector_norm(pred_c[0, 5:151:5] - c_true_t[5:151:5]) / torch.linalg.vector_norm(c_true_t[5:151:5]))
                    if c150_ok else None
                )
                alive_i, pred_i = rk4_gs(m, q0_i, q_rms, y_rms, 150, dt=1.0)
                i150_count = int(alive_i.sum().item())
                i150_l2 = (
                    float(torch.linalg.vector_norm(pred_i[:, 5:151:5] - ind_true_t[:, 5:151:5]) / torch.linalg.vector_norm(ind_true_t[:, 5:151:5]))
                    if i150_count == 16 and pred_i is not None else None
                )

            records.append({
                "kind": kind,
                "seed": seed,
                "dof": real_dof(m),
                "train_sec": t_sec,
                "c150_ok": c150_ok,
                "c150_l2": c150_l2,
                "i150_count": i150_count,
                "i150_l2": i150_l2,
            })

        rs = [r for r in records if r["kind"] == kind]
        c_ok = [r["c150_l2"] for r in rs if r["c150_ok"]]
        i_ok = [r["i150_l2"] for r in rs if r["i150_count"] == 16]
        c_s = f"{np.mean(c_ok):.3f}" if len(c_ok) == 5 else f"{len(c_ok)}/5"
        i_s = f"{np.mean(i_ok):.3f}" if len(i_ok) == 5 else f"{sum(r['i150_count'] for r in rs)}/80"
        print(f"[GrayScott-2D] {kind:10s} dof={rs[0]['dof']:4d} T150(cont={c_s}, unseen={i_s})", flush=True)

    out_file = args.output / "summary.json"
    out_file.write_text(json.dumps({"elapsed_sec": round(time.monotonic() - t_all, 2), "raw": records}, indent=2), encoding="utf-8")
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
