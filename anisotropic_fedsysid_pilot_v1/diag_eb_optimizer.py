"""
Read-only L-BFGS-B Convergence Diagnostic for 2-Group IV-EB (P5 Verification)
=============================================================================
Mirrors `iv_afedsysid.fit_iv_eb_blocks()` bit-for-bit WITHOUT modifying
a single line of frozen `iv_afedsysid.py` (v0.3.4-core-freeze), logging:
  - L-BFGS-B best-of-two `res.success` rate AND simultaneous `both_success` rate
  - Box-constrained KKT projected gradient inf-norm:
        ||x - proj_{[-25, 6]}(x - grad f(x))||_inf
  - Exact zero-variance truncation hit rates matching `best_x[b] < -20.0` (any block & both blocks)
    and upper-boundary (`>= 5.99`) hit rates
  - Two-start parameter difference `||x_1 - x_2||_inf`, absolute NLL difference `|f1 - f2|`,
    and relative NLL difference `|f1 - f2| / max(1, |f_best|)`
across 1,260 real 2-Group EB solves:
  1. Locked v7 (Base Yaw): 4 targets x 2 reps x 7 doses x 6 donors = 336 solves
  2. ETH NeuroBEM (H=5, N3 +3 Byz): 12 targets x 19 donors x 3 axes = 684 solves
  3. CMU ALFA (H=10, Clean): 5 flight days x 8 cross-day donors x 6 channels = 240 solves

Usage:
  python anisotropic_fedsysid_pilot_v1/diag_eb_optimizer.py
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

PILOT_DIR = Path(__file__).resolve().parent
ROOT = PILOT_DIR.parent
V7_DIR = ROOT / "federated_sysid_pilot_v7"
V7_RES = V7_DIR / "results"
OUT_PATH = PILOT_DIR / "phase2_results" / "eb_optimizer_diag.json"

sys.path.insert(0, str(V7_DIR))
sys.path.insert(0, str(PILOT_DIR))

from arx import design  # noqa: E402
from config import BASE  # noqa: E402
import iv_afedsysid as iv  # noqa: E402
import exp8_neurobem_real_v02 as e8  # noqa: E402
import exp9_alfa_real_v02 as e9  # noqa: E402
import exp10_phase2_unified_ablation_and_overhead as e10  # noqa: E402


def kkt_proj_grad_inf(x, g, lo=-25.0, hi=6.0):
    """Box-constrained KKT projected gradient norm ||x - proj_{[lo,hi]}(x - g)||_inf."""
    x_step = np.clip(x - g, lo, hi)
    return float(np.max(np.abs(x - x_step)))


def diagnose_one_eb(At_iv, bt_iv, st_iv, Sig_j, th_j, blocks, p_diag):
    rj = bt_iv - At_iv @ th_j
    Qj = max(0.0, float(st_iv - 2.0 * bt_iv @ th_j + th_j @ (At_iv @ th_j)))
    all_pen_cols = [i for b in blocks for i in b]
    grid = np.array([-25.0, -14.0, -10.0, -7.0, -5.0, -3.0, -1.0, 1.0])
    sc_vals = [
        iv.iv_eb_nll_and_grad(np.array([g]), [all_pen_cols], At_iv, bt_iv, st_iv, Sig_j, th_j, rj, Qj, p_diag)[0]
        for g in grid
    ]
    lv0 = grid[int(np.argmin(sc_vals))]
    B = len(blocks)
    runs = []
    for x0 in [np.full(B, max(lv0, -14.0)), np.full(B, -16.0)]:
        res = minimize(
            lambda x: iv.iv_eb_nll_and_grad(x, blocks, At_iv, bt_iv, st_iv, Sig_j, th_j, rj, Qj, p_diag),
            x0=x0, jac=True, method="L-BFGS-B", bounds=[(-25.0, 6.0)] * B,
            options={"maxiter": 35, "ftol": 1e-6},
        )
        runs.append(res)
    best = runs[0] if runs[0].fun <= runs[1].fun else runs[1]
    pg = kkt_proj_grad_inf(best.x, best.jac)
    f_diff = abs(float(runs[0].fun) - float(runs[1].fun))
    rel_f_diff = f_diff / max(1.0, abs(float(best.fun)))
    x_diff = float(np.max(np.abs(runs[0].x - runs[1].x)))
    # Strict < -20.0 matches iv_afedsysid.fit_iv_eb_blocks() line 569
    zero_any = bool(np.any(best.x < -20.0))
    zero_both = bool(np.all(best.x < -20.0))
    hi_hit = bool(np.any(best.x >= 5.99))
    nit = int(best.nit)
    return dict(
        success=bool(best.success),
        both_success=bool(runs[0].success and runs[1].success),
        status=int(best.status),
        msg=str(best.message),
        nit=nit,
        proj_grad_inf=pg,
        f_diff=f_diff,
        rel_f_diff=rel_f_diff,
        x_diff=x_diff,
        zero_trunc_any=zero_any,
        zero_trunc_both=zero_both,
        hi_hit=hi_hit,
    )


def summarize(records, name, breakdown):
    n = len(records)
    succ = sum(r["success"] for r in records) / n * 100.0
    both_succ = sum(r["both_success"] for r in records) / n * 100.0
    pgs = np.array([r["proj_grad_inf"] for r in records])
    nits = np.array([r["nit"] for r in records])
    fdiffs = np.array([r["f_diff"] for r in records])
    rfdiffs = np.array([r["rel_f_diff"] for r in records])
    xdiffs = np.array([r["x_diff"] for r in records])
    z_any = sum(r["zero_trunc_any"] for r in records) / n * 100.0
    z_both = sum(r["zero_trunc_both"] for r in records) / n * 100.0
    hi_r = sum(r["hi_hit"] for r in records) / n * 100.0
    agree_f = float(np.mean(fdiffs <= 1e-2) * 100.0)
    agree_strict = float(np.mean(fdiffs <= 1e-4) * 100.0)
    fail_reasons = Counter(r["msg"] for r in records if not r["success"])
    out = dict(
        n_solves=n,
        solve_breakdown=breakdown,
        kkt_definition="||x - proj_{[-25, 6]}(x - grad f(x))||_inf",
        zero_trunc_rule="best.x[b] < -20.0 -> tau^2 = 0 (matches iv_afedsysid.py L569)",
        rel_f_diff_definition="|f_1 - f_2| / max(1.0, |f_best|)",
        success_pct=round(succ, 2),
        both_success_pct=round(both_succ, 2),
        nit_med=float(np.median(nits)),
        nit_p95=float(np.quantile(nits, 0.95)),
        proj_grad_med=float(np.median(pgs)),
        proj_grad_p95=float(np.quantile(pgs, 0.95)),
        zero_trunc_any_block_pct=round(z_any, 2),
        zero_trunc_both_blocks_pct=round(z_both, 2),
        upper_bound_hit_pct=round(hi_r, 2),
        two_start_x_diff_med=float(np.median(xdiffs)),
        two_start_x_diff_p95=float(np.quantile(xdiffs, 0.95)),
        two_start_f_diff_med=float(np.median(fdiffs)),
        two_start_f_diff_p95=float(np.quantile(fdiffs, 0.95)),
        two_start_rel_f_diff_med=float(np.median(rfdiffs)),
        two_start_rel_f_diff_p95=float(np.quantile(rfdiffs, 0.95)),
        two_start_f_agree_1e2_pct=round(agree_f, 2),
        two_start_f_agree_1e4_pct=round(agree_strict, 2),
        fail_reasons=dict(fail_reasons),
    )
    print(f"  [{name:<22s}] n={n:4d} | succ/both={succ:5.1f}%/{both_succ:5.1f}% | "
          f"nit={out['nit_med']:.0f}/{out['nit_p95']:.0f} | "
          f"z_any/z_both/hi={z_any:4.1f}%/{z_both:4.1f}%/{hi_r:3.1f}% | "
          f"dx(med/p95)={out['two_start_x_diff_med']:.2f}/{out['two_start_x_diff_p95']:.2f} | "
          f"rel_df(med/p95)={out['two_start_rel_f_diff_med']:.2e}/{out['two_start_rel_f_diff_p95']:.2e}")
    return out


def main():
    t0 = time.time()
    results = {}
    with threadpool_limits(limits=1):
        # 1. Locked v7 (Base, rep 0..1, 7 doses x 4 targets x 6 donors = 336 solves)
        f = pd.read_csv(V7_RES / "flights.csv")
        tr = np.load(V7_RES / "train.npy", mmap_mode="r")
        cases = pd.read_csv(V7_RES / "cases.csv").query("split=='test' and target in @BASE and rep in [0, 1]").copy()
        blks = {}
        for key, g in f.query("split=='train' and device in @BASE and rep in [0, 1]").groupby(["device", "role", "rep", "dose"]):
            x, y = design(tr[g.row.to_numpy()])
            blks[key] = e10.build_v034_block([x[i] for i in range(len(x))], [y[i] for i in range(len(y))],
                                             e10.P_DIAG_36, need_iv=(key[1] == "local"))
        v7_recs = []
        for (target, rep, dose), g in cases.groupby(["target", "rep", "dose"]):
            bt = blks[(target, "local", rep, dose)]
            At_f, bt_f, st_f = bt["iv_full"]
            for r in g.itertuples():
                b = blks[(r.donor, r.relation, rep, 100 if r.relation == "rich" else 0)]
                v7_recs.append(diagnose_one_eb(At_f[2], bt_f[2], st_f[2], b["Sig_h"][2], b["th_h"][2],
                                               e10.UAV_BLOCKS_2GRP, e10.P_DIAG_36))
        results["v7_base_yaw"] = summarize(v7_recs, "Locked v7 (Base Yaw)", "4 targets x 2 reps x 7 doses x 6 donors = 336")

        # 2. ETH NeuroBEM (H=5, N3 +3 Byz, 12 targets x 19 donors x 3 axes = 684 solves)
        sess_segs, meta = e8.load_neurobem_sessions()
        d_nb = 43
        p_nb = iv.make_penalty_diag(d_nb, True)
        blk_nb = [list(range(1, 19)), list(range(19, d_nb))]
        meta_s = meta.sort_values("r_std").reset_index(drop=True)
        top30 = meta_s.iloc[-30:].reset_index(drop=True)
        rich_d = list(top30.iloc[1::2]["sess"])
        tgt_s = list(meta_s.iloc[:12]["sess"])
        low_d = list(meta_s.iloc[12:18]["sess"])
        raw_xy = {s: e8.build_arx_from_segs(sess_segs[s], H=5, use_dmot=True) for s in set(tgt_s + rich_d + low_d)}
        mu, sd = e8.fit_std([raw_xy[s] for s in tgt_s + rich_d[:10] + low_d])
        donors_nb = [e10.build_v034_block(*e8.std_xy(*raw_xy[s], mu, sd), p_nb, need_iv=False) for s in rich_d[:10] + low_d]
        for s in rich_d[10:13]:
            xl, yl = e8.build_arx_from_segs(sess_segs[s], H=5, use_dmot=True)
            yb = [y.copy() for y in yl]
            for y in yb:
                y[:, 2] *= 3.0
            b = e10.build_v034_block(*e8.std_xy(xl, yb, mu, sd), p_nb, need_iv=False)
            b["G"] *= 3.0
            b["h"] *= 3.0
            b["n"] *= 3
            for k in ["Aj_h", "bj_h"]:
                b[k] = [v * 3.0 for v in b[k]]
            b["Sig_h"] = [v / 3.0 for v in b["Sig_h"]]
            donors_nb.append(b)
        nb_recs = []
        for s in tgt_s:
            bt = e10.build_v034_block(*e8.std_xy(*raw_xy[s], mu, sd), p_nb, need_iv=True)
            At_f, bt_f, st_f = bt["iv_full"]
            for a in range(3):
                for b in donors_nb:
                    nb_recs.append(diagnose_one_eb(At_f[a], bt_f[a], st_f[a], b["Sig_h"][a], b["th_h"][a], blk_nb, p_nb))
        results["neurobem_h5_n3"] = summarize(nb_recs, "NeuroBEM (H=5, N3)", "12 targets x 19 donors x 3 axes = 684")

        # 3. CMU ALFA (H=10, Clean, 5 days x 8 cross-day donors x 6 channels = 240 solves)
        fdirs = sorted([x for x in e9.DEFAULT_ALFA_DIR.iterdir() if x.is_dir()])
        flights = [f for f in (e9.load_alfa_flight(d) for d in fdirs) if f is not None]
        d_al = 46
        p_al = iv.make_penalty_diag(d_al, True)
        blk_al = [list(range(1, 31)), list(range(31, 46))]
        days = sorted(set(f["day"] for f in flights))
        al_recs = []
        for day in days:
            dn = [f for f in flights if f["day"] == day and f["cat"] == "normal"]
            on = [f for f in flights if f["day"] != day and f["cat"] == "normal"]
            df = [f for f in flights if f["day"] == day and f["cat"] != "normal"]
            if not dn or not df:
                continue
            traw = e9.build_arx(dn[0], H=10, start_idx=0, end_idx=min(300, len(dn[0]["states"])))
            draws = [x for x in (e9.build_arx(fl, H=10) for fl in on) if x is not None]
            mu, sd, ysd = e9.fit_std([traw] + draws)
            tx, ty = e9.apply_std(traw[0], traw[1], mu, sd, ysd)
            bt = e10.build_v034_block([tx], [ty], p_al, min_lag=5, max_lag=12, res_iv_lag=5, need_iv=True)
            At_f, bt_f, st_f = bt["iv_full"]
            for x, y in draws:
                dx, dy = e9.apply_std(x, y, mu, sd, ysd)
                b = e10.build_v034_block([dx], [dy], p_al, min_lag=5, max_lag=12, res_iv_lag=5, need_iv=False)
                for a in range(6):
                    al_recs.append(diagnose_one_eb(At_f[a], bt_f[a], st_f[a], b["Sig_h"][a], b["th_h"][a], blk_al, p_al))
        results["alfa_h10_clean"] = summarize(al_recs, "CMU ALFA (H=10 Clean)", "5 flight days x 8 cross-day donors x 6 channels = 240")

    with open(OUT_PATH, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)
    print(f"\n[EB Diagnostic saved to {OUT_PATH} in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
