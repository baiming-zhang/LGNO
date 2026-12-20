"""Compute independent Welch t-tests, exact Mann-Whitney U tests, and Holm-Bonferroni corrections.

Reads the saved per-seed JSON records in `results/` across all ten primary benchmarks
and either writes `results/statistical_tests.json` or verifies consistency via `--check`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def _load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def _welch_mw(a_vals: list[float], b_vals: list[float]) -> dict[str, float]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    na, nb = len(a), len(b)
    ma, mb = float(a.mean()), float(b.mean())
    va, vb = float(a.var(ddof=1)), float(b.var(ddof=1))
    se = float(np.sqrt(va / na + vb / nb))
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    t_res = stats.ttest_ind(a, b, equal_var=False)
    mw = stats.mannwhitneyu(a, b, alternative="two-sided", method="exact")
    ci_half = float(stats.t.ppf(0.975, df=df) * se)
    return {
        "n_a": na,
        "n_b": nb,
        "a_mean": ma,
        "a_sd_pop": float(a.std(ddof=0)),
        "a_sd_sample": float(a.std(ddof=1)),
        "a_median": float(np.median(a)),
        "b_mean": mb,
        "b_sd_pop": float(b.std(ddof=0)),
        "b_sd_sample": float(b.std(ddof=1)),
        "b_median": float(np.median(b)),
        "diff_mean_b_minus_a": mb - ma,
        "diff_welch_ci95_half": ci_half,
        "mean_ratio_b_over_a": mb / ma,
        "median_ratio_b_over_a": float(np.median(b) / np.median(a)),
        "welch_df": float(df),
        "welch_t_stat": float(t_res.statistic),
        "welch_p": float(t_res.pvalue),
        "mannwhitney_u": float(mw.statistic),
        "mannwhitney_p_exact": float(mw.pvalue),
        "all_a_below_b_max": bool(a.max() < b.min()),
        "descriptive_seed_wins": int(np.sum(a < b)),
    }


def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def compute_primary_cohort() -> list[dict]:
    c136 = _load("cases_1_3_6_10_and_sweeps.json")
    c2 = _load("case2_wave1d_baselines_5seed.json")
    c4 = _load("case4_burgers2d_5seed.json")
    c510 = _load("case5_gpe_and_case10_baselines.json")
    c7 = _load("case7_gray_scott_baselines_5seed.json")
    c8 = _load("case8_snlse_and_audits_5seed.json")
    c9 = _load("case9_spectral3d_and_ablations_5seed.json")

    pairs = [
        (
            "Case 1: 1D Analytic Laplacian (vs Local MLP)",
            "LGNO (51)", c136["laplacian_unified_1d_2d"]["lap1d_m64"]["lgno"]["l2"]["values"],
            "Local MLP (56)", c136["laplacian_unified_1d_2d"]["lap1d_m64"]["mlp"]["l2"]["values"],
        ),
        (
            "Case 2: 1D Dissipative Wave (unseen 8-IC vs DeepONet)",
            "LGNO (588)", c9["wave_1d_mechanism"]["lgno_3pt"]["ind_l2"]["values"],
            "DeepONet (1046)", [r["ind_l2"] for r in c2["raw"] if r["kind"] == "deeponet"],
        ),
        (
            "Case 3: 2D Analytic Laplacian (vs LOINN)",
            "LGNO (165)", c136["laplacian_unified_1d_2d"]["lap2d_m32"]["lgno"]["l2"]["values"],
            "LOINN (201)", c136["laplacian_unified_1d_2d"]["lap2d_m32"]["loinn"]["l2"]["values"],
        ),
        (
            "Case 4: 2D Burgers (vs MLPConv)",
            "LGNO (233)", c4["methods"]["lgno"]["global_l2"]["values"],
            "MLPConv (254)", c4["methods"]["mlpconv"]["global_l2"]["values"],
        ),
        (
            "Case 5: 2D Gross-Pitaevskii (vs CNO)",
            "LGNO (370)", c510["case5_gpe_2d"]["lgno"]["test_l2"]["values"],
            "CNO (432)", c510["case5_gpe_2d"]["cno"]["test_l2"]["values"],
        ),
        (
            "Case 6: 2D Autonomous Navier-Stokes (unseen RK4 vs MLPConv)",
            "LGNO (617)", c136["case6_autonomous_ns2d"]["lgno"]["unseen_rk4_l2"]["values"],
            "MLPConv (737)", c136["case6_autonomous_ns2d"]["mlpconv"]["unseen_rk4_l2"]["values"],
        ),
        (
            "Case 7: 2D Gray-Scott (unseen 80-IC T=150 vs LOINN)",
            "LGNO (1556)", [r["i150_l2"] for r in c510["case7_gray_scott_lgno_h20"]["per_seed"]],
            "LOINN (1662)", [r["i150_l2"] for r in c7["raw_gs"] if r["kind"] == "loinn"],
        ),
        (
            "Case 8: 2D Saturable NLSE (unseen 4-IC vs GNO)",
            "LGNO (417)", c8["snlse_2d"]["neural"]["lgno_fold"]["unseen_4ic_l2"]["values"],
            "GNO (542)", c8["snlse_2d"]["neural"]["gno"]["unseen_4ic_l2"]["values"],
        ),
        (
            "Case 9: 3D Spectral Schrodinger (unseen 4-IC vs GNO)",
            "LGNO (655)", c9["schrodinger_3d"]["lgno19"]["unseen_4ic"]["values"],
            "GNO (730)", c9["schrodinger_3d"]["gno"]["unseen_4ic"]["values"],
        ),
        (
            "Case 10: 3D Discrete Graph Schrodinger (held-out 1000-4999 vs GNO)",
            "LGNO (927)", c136["case10_discrete_schrodinger_lgno"]["future_4000_l2"]["values"],
            "GNO (1154)", c510["case10_discrete_schrodinger_3d_baselines"]["gno"]["future_4000_l2"]["values"],
        ),
    ]

    rows = []
    for label, a_name, a_vals, b_name, b_vals in pairs:
        row = {"comparison": label, "a_name": a_name, "b_name": b_name}
        row.update(_welch_mw(a_vals, b_vals))
        rows.append(row)

    w_holm = _holm_adjust([r["welch_p"] for r in rows])
    m_holm = _holm_adjust([r["mannwhitney_p_exact"] for r in rows])
    for r, wh, mh in zip(rows, w_holm, m_holm):
        r["welch_p_holm"] = wh
        r["mannwhitney_p_holm"] = mh
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute or verify statistical tests across the 10 primary benchmarks.")
    parser.add_argument("--output", type=Path, default=RESULTS / "statistical_tests.json")
    parser.add_argument("--check", action="store_true", help="Verify recomputed Welch/MW/Holm p-values against saved statistical_tests.json.")
    args = parser.parse_args()

    rows = compute_primary_cohort()
    if args.check:
        saved = _load("statistical_tests.json")["primary_cases"]
        max_diff = 0.0
        for r, s in zip(rows, saved):
            for k in ("welch_p", "mannwhitney_p_exact", "welch_p_holm", "mannwhitney_p_holm"):
                d = abs(r[k] - s[k])
                max_diff = max(max_diff, d)
                if d > 1e-9:
                    raise SystemExit(f"Mismatch on {r['comparison']} {k}: recomputed={r[k]} saved={s[k]}")
        w_sig = sum(r["welch_p"] < 0.05 for r in rows)
        m_sig = sum(r["mannwhitney_p_exact"] < 0.05 for r in rows)
        wh_sig = sum(r["welch_p_holm"] < 0.05 for r in rows)
        mh_sig = sum(r["mannwhitney_p_holm"] < 0.05 for r in rows)
        print(f"STATS_CHECK_OK max_diff={max_diff:.2e}  Welch<0.05={w_sig}/10  MW<0.05={m_sig}/10  Holm_Welch<0.05={wh_sig}/10  Holm_MW<0.05={mh_sig}/10")
        return

    out = _load("statistical_tests.json") if args.output.is_file() else {}
    out["meta"] = {
        "method": "Independent two-sample Welch t-test (unequal variance) and exact two-sided Mann-Whitney U test (n_a = n_b = 5; exact minimum attainable MW p = 2/252 = 0.007937). Seed indices are independent initializations on shared data, so no seed-pairing is assumed.",
        "multiple_testing": "Holm-Bonferroni adjusted p-values across the 10 primary cohorts.",
    }
    out["primary_cases"] = rows
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
