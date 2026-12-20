"""3D Spectral Schrodinger observation-noise robustness ablation (3 seeds, 7 matched methods).

Evaluates:
  Protocol A (Noisy training observations -> clean 4-IC unseen test):
    sigma_tr in {0.00, 0.01, 0.02, 0.05, 0.10}
  Protocol B (Clean-trained & 2%-noise-trained models evaluated under noisy test inputs):
    sigma_te in {0.00, 0.01, 0.02, 0.05, 0.10}
"""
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
NOISE_LEVELS = [0.00, 0.01, 0.02, 0.05, 0.10]
SEEDS = [42, 43, 44]
STEPS = 3000
BATCH_SIZE = 16

METHODS = [
    ("lgno19", "LGNO"),
    ("gno", "GNO"),
    ("fno3d_tiny", "FNO"),
    ("loinn", "LOINN"),
    ("mlp7", "MLP"),
    ("cno", "CNO"),
    ("deeponet", "DeepONet"),
]


def build_model(key: str) -> torch.nn.Module:
    if key in ("lgno19", "mlp7"):
        return s3d.Model3D(key).to(DEVICE)
    if key == "fno3d_tiny":
        return s3d.CapacityModel3D("fno3d_tiny").to(DEVICE)
    return s3d.Spec3D_Extra(key).to(DEVICE)


def rel_l2(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.linalg.norm(pred - target) / np.linalg.norm(target))


def summarize(vals: list[float]) -> dict[str, object]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0)), "values": [float(v) for v in vals]}


def main() -> None:
    parser = argparse.ArgumentParser(description="3D Spectral Schrodinger observation-noise ablation.")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--output", type=Path, default=ROOT / "results_noise")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    V, psi_tr, hpsi_tr, psi_new, hpsi_new = s3d.gen_3d_spectral_schrodinger()
    V_t = torch.tensor(V[None], device=DEVICE)

    x_tr_clean = torch.tensor(s3d.to_ri(psi_tr[:100]), device=DEVICE)
    y_tr_clean = torch.tensor(s3d.to_ri(hpsi_tr[:100]), device=DEVICE)
    x_new_clean = torch.tensor(s3d.to_ri(psi_new), device=DEVICE)
    y_new_np = s3d.to_ri(hpsi_new).astype(np.float64)

    rms_x_tr = float(x_tr_clean.square().mean().sqrt().item())
    rms_y_tr = float(y_tr_clean.square().mean().sqrt().item())
    rms_x_new = float(x_new_clean.square().mean().sqrt().item())
    norm_y_clean = y_tr_clean.square().mean()

    eps_x_tr: dict[int, torch.Tensor] = {}
    eps_y_tr: dict[int, torch.Tensor] = {}
    eps_x_new: dict[int, torch.Tensor] = {}
    for seed in args.seeds:
        g_cpu = torch.Generator(device="cpu").manual_seed(10_000 + seed)
        eps_x_tr[seed] = torch.randn(x_tr_clean.shape, generator=g_cpu, dtype=x_tr_clean.dtype).to(DEVICE)
        eps_y_tr[seed] = torch.randn(y_tr_clean.shape, generator=g_cpu, dtype=y_tr_clean.dtype).to(DEVICE)
        eps_x_new[seed] = torch.randn(x_new_clean.shape, generator=g_cpu, dtype=x_new_clean.dtype).to(DEVICE)

    dof_map: dict[str, int] = {}
    proto_a = {f"{s:.2f}": {k: [] for k, _ in METHODS} for s in NOISE_LEVELS}
    proto_b_clean = {f"{s:.2f}": {k: [] for k, _ in METHODS} for s in NOISE_LEVELS}
    proto_b_n2 = {f"{s:.2f}": {k: [] for k, _ in METHODS} for s in NOISE_LEVELS}

    for sigma_tr in NOISE_LEVELS:
        s_key = f"{sigma_tr:.2f}"
        for seed in args.seeds:
            x_tr = x_tr_clean + sigma_tr * rms_x_tr * eps_x_tr[seed]
            y_tr = y_tr_clean + sigma_tr * rms_y_tr * eps_y_tr[seed]
            for key, _ in METHODS:
                torch.manual_seed(seed)
                np.random.seed(seed)
                model = build_model(key)
                if key not in dof_map:
                    dof_map[key] = real_dof(model)
                opt = torch.optim.Adam(model.parameters(), lr=3e-3)
                sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=STEPS)

                for _ in range(STEPS):
                    idx = torch.randint(0, 100, (BATCH_SIZE,), device=DEVICE)
                    opt.zero_grad(set_to_none=True)
                    loss = (model(x_tr[idx], V_t) - y_tr[idx]).square().mean() / norm_y_clean
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()

                model.eval()
                with torch.no_grad():
                    p_clean = model(x_new_clean, V_t).cpu().numpy().astype(np.float64)
                proto_a[s_key][key].append(rel_l2(p_clean, y_new_np))

                if abs(sigma_tr - 0.00) < 1e-9 or abs(sigma_tr - 0.02) < 1e-9:
                    bucket = proto_b_clean if abs(sigma_tr - 0.00) < 1e-9 else proto_b_n2
                    for sigma_te in NOISE_LEVELS:
                        te_key = f"{sigma_te:.2f}"
                        x_te = x_new_clean + sigma_te * rms_x_new * eps_x_new[seed]
                        with torch.no_grad():
                            p_te = model(x_te, V_t).cpu().numpy().astype(np.float64)
                        bucket[te_key][key].append(rel_l2(p_te, y_new_np))

        print(
            f"[Noise3D sigma_tr={s_key}] LGNO={np.mean(proto_a[s_key]['lgno19']):.4f} "
            f"GNO={np.mean(proto_a[s_key]['gno']):.4f} FNO={np.mean(proto_a[s_key]['fno3d_tiny']):.4f}",
            flush=True,
        )

    out = {
        "meta": {"elapsed_sec": round(time.monotonic() - t0, 2), "dof": dof_map, "seeds": args.seeds},
        "protocol_a_noisy_train_clean_test": {
            lvl: {k: summarize(v) for k, v in by_m.items() if v} for lvl, by_m in proto_a.items()
        },
        "protocol_b_clean_train_noisy_test": {
            lvl: {k: summarize(v) for k, v in by_m.items() if v} for lvl, by_m in proto_b_clean.items()
        },
        "protocol_b_n2_train_noisy_test": {
            lvl: {k: summarize(v) for k, v in by_m.items() if v} for lvl, by_m in proto_b_n2.items()
        },
    }
    out_file = args.output / "summary.json"
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
