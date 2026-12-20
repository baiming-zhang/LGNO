"""Case 4: 2D Burgers (512x512) -- Uniform 5-Seed Strict >=DOF 7-Method Benchmark."""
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

from aligned_baseline_common import CNONetND, FNONetND, build_model, init_module_weights, make_coords  # noqa: E402
from matched_baselines_common import real_dof  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [42, 43, 44, 45, 46]
METHODS = ["lgno", "loinn", "mlpconv", "fno", "cno", "gno", "deeponet"]


class BurgersLGNO(nn.Module):
    """Exact 3x3 periodic bias-free LGNO (hidden=8, 233 DOF)."""

    def __init__(self, hidden: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(9, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 9),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        offs = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        z = torch.cat([torch.roll(u, shifts=(dy, dx), dims=(2, 3)) for dy, dx in offs], dim=1)
        local = z.permute(0, 2, 3, 1)
        return (self.net(local) * local).sum(dim=-1, keepdim=True).permute(0, 3, 1, 2)


class SensorDeepONet2D(nn.Module):
    """Parameter-matched 2D DeepONet with 8x8 sensor pooling (373 DOF)."""

    def __init__(self, hidden: int = 4, p: int = 4) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((8, 8))
        self.branch = nn.Sequential(
            nn.Linear(64, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, p),
        )
        self.trunk = nn.Sequential(
            nn.Linear(2, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, p),
        )
        self.bias = nn.Parameter(torch.zeros(1))
        init_module_weights(self)
        self.register_buffer("_coords", torch.empty(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        br = self.branch(self.pool(x).reshape(b, 64))
        if self._coords.numel() != h * w * 2 or self._coords.device != x.device:
            self._coords = make_coords((h, w), x.device)
        tr = self.trunk(self._coords)
        return (torch.einsum("bp,np->bn", br, tr) + self.bias).view(b, 1, h, w)


def make_burgers_model(key: str) -> nn.Module:
    if key == "lgno":
        return BurgersLGNO(hidden=8)                                                # 233 DOF
    if key == "loinn":
        return build_model("oneshot", 1, 1, (512, 512), 8, ndim=2)                  # 233 DOF
    if key == "mlpconv":
        return build_model("MLPConv", 1, 1, (512, 512), 11, ndim=2)                 # 254 DOF
    if key == "fno":
        return FNONetND(1, 1, hidden=4, ndim=2, modes=2, depth=2, use_grid=True)    # 337 DOF
    if key == "cno":
        return CNONetND(1, 1, hidden=3, ndim=2, depth=2, use_grid=True)             # 352 DOF
    if key == "gno":
        return build_model("GNO", 1, 1, (512, 512), 4, ndim=2)                      # 373 DOF
    if key == "deeponet":
        return SensorDeepONet2D(hidden=4, p=4)                                      # 373 DOF
    raise ValueError(key)


def summarize(vals: list[float]) -> dict[str, object]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0)), "median": float(np.median(arr)), "values": [float(v) for v in vals]}


def load_npz_or_pt(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    if path.suffix == ".npz":
        d = np.load(path)
        return torch.from_numpy(d["u"]).float(), torch.from_numpy(d["f"]).float()
    d = torch.load(path, map_location="cpu", weights_only=True)
    return d["u"].float(), d["f"].float()


def main() -> None:
    parser = argparse.ArgumentParser(description="2D Burgers (512x512) 5-seed strict >=DOF benchmark.")
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--test-data", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--epochs", type=int, default=25000)
    parser.add_argument("--max-lr", type=float, default=5e-3)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    u_tr, f_tr = load_npz_or_pt(args.train_data)
    u_te, f_te = load_npz_or_pt(args.test_data)
    u_tr, f_tr, u_te = u_tr.to(DEVICE), f_tr.to(DEVICE), u_te.to(DEVICE)
    f_te_norm = float(torch.norm(f_te))

    out = {"meta": {"epochs": args.epochs, "max_lr": args.max_lr, "seeds": args.seeds}, "methods": {}}
    for key in args.methods:
        vals, secs = [], []
        dof = 0
        for seed in args.seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            m = make_burgers_model(key).to(DEVICE)
            dof = real_dof(m)
            opt = torch.optim.Adam(m.parameters(), lr=args.max_lr)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.max_lr, total_steps=args.epochs)
            best_loss, best_state = float("inf"), None
            t0 = time.monotonic()
            for _ in range(args.epochs):
                m.train()
                opt.zero_grad(set_to_none=True)
                loss = (m(u_tr) - f_tr).square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                sched.step()
                lv = float(loss.item())
                if lv < best_loss:
                    best_loss = lv
                    best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            secs.append(time.monotonic() - t0)
            if best_state is not None:
                m.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
            m.eval()
            with torch.no_grad():
                pred = torch.cat([m(u_te[i : i + 1]).cpu() for i in range(u_te.shape[0])], dim=0)
            vals.append(float(torch.norm(pred - f_te) / (f_te_norm + 1e-20)))
        out["methods"][key] = {"dof": dof, "global_l2": summarize(vals), "train_sec": summarize(secs)}
        print(f"[Burgers2D] {key:9s} dof={dof:3d} l2={out['methods'][key]['global_l2']['mean']:.4f}({out['methods'][key]['global_l2']['std']:.4f})", flush=True)

    (args.output / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
