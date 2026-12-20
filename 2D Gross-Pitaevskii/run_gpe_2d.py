"""Case 5: 2D Gross-Pitaevskii (64^2) -- Uniform 5-Seed Strict >=DOF 7-Method Benchmark (FP64)."""
from __future__ import annotations

import argparse
import importlib.util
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

from aligned_baseline_common import CNONetND, LocalPatchMLP  # noqa: E402
from matched_baselines_common import MatchedDeepONet, MatchedFNO, MatchedGNO, real_dof  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [42, 43, 44, 45, 46]
METHODS = ["lgno", "cno", "gno", "mlpconv", "loinn", "deeponet", "fno"]


def load_gpe_impl():
    spec = importlib.util.spec_from_file_location("gpe_impl", str(ROOT / "_lgno_impl.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def summarize(vals: list[float]) -> dict[str, object]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0)), "median": float(np.median(arr)), "values": [float(v) for v in vals]}


def main() -> None:
    parser = argparse.ArgumentParser(description="2D GPE (64^2) 5-seed strict >=DOF FP64 benchmark.")
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--test-data", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    gpe = load_gpe_impl()
    tr = torch.load(args.train_data, map_location="cpu", weights_only=False)
    te = torch.load(args.test_data, map_location="cpu", weights_only=False)
    u_tr = tr["u"].float().to(DEVICE)
    f_tr = tr["f"].float().to(DEVICE)
    if u_tr.dim() == 3:
        u_tr, f_tr = u_tr.unsqueeze(0), f_tr.unsqueeze(0)
    u_te, f_te = te["u"].float().to(DEVICE), te["f"].float().to(DEVICE)

    stats = gpe.compute_train_stats(u_tr, f_tr)
    f_tr_n = ((f_tr - stats["f_mean"]) / stats["f_std"]).double()
    u_tr_n = ((u_tr - stats["u_mean"]) / stats["u_std"]).double()
    u_te_n = ((u_te - stats["u_mean"]) / stats["u_std"]).double()
    u_tr_d, u_te_d = u_tr.double(), u_te.double()
    f_tr_d, f_te_d = f_tr.double(), f_te.double()
    fm, fs = stats["f_mean"].double(), stats["f_std"].double()

    builders = {
        "lgno":     (True,  lambda: gpe.NormalizedResidualLGNOAmp2(stats, hidden=12, depth=3, stencil="5pt")),  # 370
        "gno":      (False, lambda: MatchedGNO(3, 2, hidden=5, layers=2, ndim=2)),                                # 392
        "loinn":    (False, lambda: LocalPatchMLP(3, 2, hidden=9, ndim=2, depth=4)),                              # 452
        "mlpconv":  (False, lambda: LocalPatchMLP(3, 2, hidden=11, ndim=2, depth=3)),                             # 464
        "deeponet": (False, lambda: MatchedDeepONet(3, 2, pool_size=3, hidden=7, p=6, trunk_depth=2, ndim=2)),   # 475
        "cno":      (False, lambda: CNONetND(3, 2, hidden=5, ndim=2, depth=1, use_grid=True)),                    # 502
        "fno":      (False, lambda: MatchedFNO(3, 2, hidden=5, modes=2, depth=2, ndim=2, use_grid=True)),         # 502
    }

    out = {"seeds": args.seeds, "methods": {}}
    for key in args.methods:
        is_lgno, builder = builders[key]
        te_l2s, tr_l2s, secs = [], [], []
        dof = 0
        for seed in args.seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            m = builder().to(DEVICE).double()
            if is_lgno:
                for k in ("u_mean", "u_std", "f_mean", "f_std", "amp2_mean", "amp2_std"):
                    setattr(m, k, getattr(m, k).double())
            dof = real_dof(m)
            ut = u_tr_d if is_lgno else u_tr_n
            ute = u_te_d if is_lgno else u_te_n
            t0 = time.monotonic()
            opt = torch.optim.Adam(m.parameters(), lr=1e-2)
            for _ in range(1000):
                opt.zero_grad(set_to_none=True)
                ((m(ut) - f_tr_n).square().mean()).backward()
                opt.step()
            opt_l = torch.optim.LBFGS(m.parameters(), lr=1.0, max_iter=300, history_size=50, line_search_fn="strong_wolfe")
            def clos():
                opt_l.zero_grad(set_to_none=True)
                l = (m(ut) - f_tr_n).square().mean()
                l.backward()
                return l
            opt_l.step(clos)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            secs.append(time.monotonic() - t0)
            m.eval()
            with torch.no_grad():
                p_te = m(ute) * fs + fm
                p_tr = m(ut) * fs + fm
                te_l2s.append(float(torch.norm(p_te - f_te_d) / torch.norm(f_te_d)))
                tr_l2s.append(float(torch.norm(p_tr - f_tr_d) / torch.norm(f_tr_d)))
        out["methods"][key] = {"dof": dof, "test_l2": summarize(te_l2s), "train_l2": summarize(tr_l2s), "train_sec": summarize(secs)}
        print(f"[GPE2D] {key:9s} dof={dof:3d} test={out['methods'][key]['test_l2']['mean']:.5f}({out['methods'][key]['test_l2']['std']:.5f})", flush=True)

    (args.output / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
