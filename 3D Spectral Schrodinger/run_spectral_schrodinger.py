"""3D Spectral Schrodinger (16^3 FFT) 7-Method Matched-DOF Benchmark & Capacity Ablation."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import schrodinger_3d_core as s3d  # noqa: E402
from matched_baselines_common import real_dof  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [42, 43, 44, 45, 46]
STEPS = 3000

MATCHED_METHODS = ["lgno19", "lgno7", "gno", "fno3d_tiny", "loinn", "mlp7", "cno", "deeponet"]
CAPACITY_METHODS = ["fno3d_small", "fno3d", "fno3d_wd1e2", "fno3d_wd1e1", "lgno7_large", "mlp7_large"]


def build_variant(kind: str) -> tuple[torch.nn.Module, float]:
    wd = 0.0
    if kind in ("lgno19", "lgno7", "mlp7", "fno3d"):
        return s3d.Model3D(kind).to(DEVICE), wd
    if kind in ("fno3d_tiny", "fno3d_small", "lgno7_large", "mlp7_large"):
        return s3d.CapacityModel3D(kind).to(DEVICE), wd
    if kind == "fno3d_wd1e2":
        return s3d.CapacityModel3D("fno3d").to(DEVICE), 1e-2
    if kind == "fno3d_wd1e1":
        return s3d.CapacityModel3D("fno3d").to(DEVICE), 1e-1
    return s3d.Spec3D_Extra(kind).to(DEVICE), wd


def main() -> None:
    parser = argparse.ArgumentParser(description="3D Spectral Schrodinger benchmark.")
    parser.add_argument("--with-capacity-ablation", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    V, psi_tr, hpsi_tr, psi_new, hpsi_new = s3d.gen_3d_spectral_schrodinger()
    V_t = torch.tensor(V[None], device=DEVICE)
    x_tr = torch.tensor(s3d.to_ri(psi_tr[:100]), device=DEVICE)
    y_tr = torch.tensor(s3d.to_ri(hpsi_tr[:100]), device=DEVICE)
    x_fut = torch.tensor(s3d.to_ri(psi_tr[100:]), device=DEVICE)
    y_fut = s3d.to_ri(hpsi_tr[100:]).astype(np.float64)
    x_new = torch.tensor(s3d.to_ri(psi_new), device=DEVICE)
    y_new = s3d.to_ri(hpsi_new).astype(np.float64)
    norm_y = y_tr.square().mean()

    kinds = list(MATCHED_METHODS) + (list(CAPACITY_METHODS) if args.with_capacity_ablation else [])
    summary = []
    for kind in kinds:
        futs, news, secs = [], [], []
        dof = 0
        for seed in args.seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model, wd = build_variant(kind)
            dof = real_dof(model)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=wd) if wd > 0 else torch.optim.Adam(model.parameters(), lr=3e-3)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=STEPS)

            t0 = time.monotonic()
            for _ in range(STEPS):
                idx = torch.randint(0, 100, (16,), device=DEVICE)
                opt.zero_grad(set_to_none=True)
                loss = (model(x_tr[idx], V_t) - y_tr[idx]).square().mean() / norm_y
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            secs.append(time.monotonic() - t0)

            model.eval()
            with torch.no_grad():
                p_fut = model(x_fut, V_t).cpu().numpy().astype(np.float64)
                p_new = model(x_new, V_t).cpu().numpy().astype(np.float64)
                futs.append(float(np.linalg.norm(p_fut - y_fut) / np.linalg.norm(y_fut)))
                news.append(float(np.linalg.norm(p_new - y_new) / np.linalg.norm(y_new)))

        row = {
            "kind": kind,
            "dof": dof,
            "train_sec_mean": float(np.mean(secs)),
            "future150_mean": float(np.mean(futs)),
            "future150_sd": float(np.std(futs, ddof=0)),
            "unseen4ic_mean": float(np.mean(news)),
            "unseen4ic_sd": float(np.std(news, ddof=0)),
        }
        summary.append(row)
        print(
            f"[Schrodinger3D] {kind:12s} dof={dof:6d} fut150={row['future150_mean']:.4f} "
            f"unseen4={row['unseen4ic_mean']:.4f}",
            flush=True,
        )

    out_file = args.output / "summary.json"
    out_file.write_text(json.dumps({"summary": summary}, indent=2), encoding="utf-8")
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
