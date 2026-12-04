"""
Exp 6C: Zero-Regression Check of Frozen v0.3.4 (1st-Stage IV/Ridge Residuals + Growing-NW HAC
+ AdaptIV + 2Group + Robust Consensus Sum) on the exact locked v7 448-group benchmark
(4 held-out airframes T1-T4 x 2 controllers Base/Alt x 8 independent replicates x 7 doses 0..100%).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

PILOT_DIR = Path(__file__).resolve().parent
ROOT = PILOT_DIR.parent
V7_DIR = ROOT / "federated_sysid_pilot_v7"
V7_RES = V7_DIR / "results"

sys.path.insert(0, str(V7_DIR))
sys.path.insert(0, str(PILOT_DIR))
from arx import design, P, RIDGE, OFFSET  # noqa: E402
from config import HOLD  # noqa: E402
import iv_afedsysid as iv  # noqa: E402

UAV_BLOCKS_2GRP = [list(range(1, 16)), list(range(16, 36))]
P_DIAG = iv.make_penalty_diag(36, unpenalized_intercept=True)


def run_v7_check(res_source="iv", residual_iv_lag=5):
    t0 = time.time()
    f = pd.read_csv(V7_RES / "flights.csv")
    tr = np.load(V7_RES / "train.npy", mmap_mode="r")
    te = np.load(V7_RES / "test.npy", mmap_mode="r")
    cases = pd.read_csv(V7_RES / "cases.csv").query("split=='test'").copy()

    test_xy = {}
    for dev, g in f.query("split=='test' and device in @HOLD").groupby("device"):
        x, y = design(te[g.row.to_numpy()])
        test_xy[dev] = (x.reshape(-1, 36), y.reshape(-1, 3))

    blocks = {}
    for key, g in f.query("split=='train' and device in @HOLD").groupby(["device", "role", "rep", "dose"]):
        x, y = design(tr[g.row.to_numpy()])
        xf, yf = x.reshape(-1, 36), y.reshape(-1, 3)
        n = len(xf)
        G, h = xf.T @ xf, xf.T @ yf
        W_loc = iv.solve_ridge(G, h, n, RIDGE, P_DIAG)
        x_list = [x[i] for i in range(len(x))]
        y_list = [y[i] for i in range(len(y))]
        res_ridge = [y[i] - x[i] @ W_loc for i in range(len(x))]
        if res_source == "iv":
            res_hac, _ = iv.compute_first_stage_iv_residuals(x_list, y_list, RIDGE, P_DIAG, lag=residual_iv_lag)
        elif res_source == "ridge":
            res_hac = res_ridge
        else:
            raise ValueError(f"Unknown res_source: {res_source}")

        lags = iv.select_adaptive_iv_lag(res_hac, min_lag=5, max_lag=11)
        bws = [iv.newey_west_bandwidth(n, min_bw=L) for L in lags]
        s2_v2 = iv.hac_variance_flights_per_axis(res_hac, bws)
        Aj_l, bj_l, Sig_l, th_l = [], [], [], []
        for a in range(3):
            Aj, bj = G / s2_v2[a], h[:, a] / s2_v2[a]
            l0 = (n * RIDGE / s2_v2[a]) * P_DIAG; l0[0] = 1e-10
            Sj = np.linalg.inv(Aj + np.diag(l0)); Sj = 0.5 * (Sj + Sj.T)
            Aj_l.append(Aj); bj_l.append(bj); Sig_l.append(Sj); th_l.append(Sj @ bj)
        iv_v2 = None
        if key[1] == "local":
            At2, bt2, st2, _, _ = iv.build_iv_compressed_adaptive(x_list, y_list, res_hac, RIDGE, P_DIAG, min_lag=5, max_lag=11)
            iv_v2 = (At2, bt2, st2)
        blocks[key] = dict(n=n, G=G, h=h, W=W_loc, s2=s2_v2, Aj=Aj_l, bj=bj_l, Sig=Sig_l, th=th_l, iv=iv_v2, lags=lags)

    rows = []
    with threadpool_limits(limits=1):
        for (target, rep, dose), g in cases.groupby(["target", "rep", "dose"]):
            bt = blocks[(target, "local", rep, dose)]
            dblks = [blocks[(r.donor, r.relation, rep, 100 if r.relation == "rich" else 0)] for r in g.itertuples()]
            nt, s2t = bt["n"], bt["s2"]
            At_iv, bt_iv, st_iv = bt["iv"]
            x_te, y_te = test_xy[target]
            loc_y = float(np.sqrt(np.mean((y_te[:, 2] - x_te @ bt["W"][:, 2]) ** 2)))

            # Fit yaw axis (a=2) for v0.3.4 RobSum, Avg, Sum
            a = 2
            At, bt_v = bt["Aj"][a], bt["bj"][a]
            l0_t = (nt * RIDGE / s2t[a]) * P_DIAG
            items = []
            for b in dblks:
                d_2g, _ = iv.fit_iv_eb_blocks(At_iv[a], bt_iv[a], st_iv[a], b["Sig"][a], b["th"][a], UAV_BLOCKS_2GRP, P_DIAG)
                items.append(dict(Aj=b["Aj"][a], bj=b["bj"][a], delta_diag=d_2g, th=b["th"][a]))
            w_avg, _, _ = iv.anisotropic_federated_fusion(At, bt_v, l0_t, items, "avg")
            w_sum, _, _ = iv.anisotropic_federated_fusion(At, bt_v, l0_t, items, "sum")
            w_rob, _, _ = iv.anisotropic_federated_fusion(At, bt_v, l0_t, items, "robust_sum")
            ctrl = "alt" if target.endswith("_alt") else "base"
            for m, w in [("v0.3.4 2Grp(Avg)", w_avg), ("v0.3.4 2GrpSum", w_sum), ("v0.3.4 AdaptRobSum", w_rob)]:
                yr = float(np.sqrt(np.mean((y_te[:, 2] - x_te @ w) ** 2)))
                rows.append(dict(ctrl=ctrl, target=target, rep=rep, dose=dose, method=m, rmse=yr, gain=(loc_y - yr)*1000, neg=int(yr > loc_y)))

    df = pd.DataFrame(rows)
    rng_boot = np.random.default_rng(2026)
    print(f"\n=== Exp 6C: Frozen v0.3.4 Check on Locked v7 (448 groups, res={res_source}, lag={residual_iv_lag}) [{time.time()-t0:.1f}s] ===")
    for ctrl in ["base", "alt"]:
        sub = df[df["ctrl"] == ctrl]
        print(f"\n[{ctrl.upper()} — 224 groups = 4 airframes x 8 replicates x 7 doses]")
        print(f"{'Method':<20s} | {'Mean Gain (Rep 95% CI)':>26s} | {'NegTrans%':>10s} | {'Mean RMSE':>10s} | {'d0 Gain':>9s} | {'d25 Gain':>9s} | {'d100 Gain':>9s}")
        for m in ["v0.3.4 2Grp(Avg)", "v0.3.4 2GrpSum", "v0.3.4 AdaptRobSum"]:
            s = sub[sub["method"] == m]
            # Cluster-level bootstrap over the 8 independent replicates (not naive 224 i.i.d.!)
            rep_means = s.groupby("rep")["gain"].mean().to_numpy()
            boots = [float(np.mean(rep_means[rng_boot.integers(0, len(rep_means), size=len(rep_means))])) for _ in range(2000)]
            ci_lo, ci_hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
            print(f"{m:<20s} | {s.gain.mean():+6.2f}m [{ci_lo:+6.2f},{ci_hi:+6.2f}] | {s.neg.mean()*100:9.2f}% | {s.rmse.mean():10.5f} | "
                  f"{s[s.dose==0].gain.mean():+8.2f}m | {s[s.dose==25].gain.mean():+8.2f}m | {s[s.dose==100].gain.mean():+8.2f}m")


def main():
    ap = argparse.ArgumentParser(description="Exp 6C: Frozen v0.3.4 check on locked v7 benchmark")
    ap.add_argument("--res-source", choices=["iv", "ridge", "both"], default="iv")
    ap.add_argument("--res-iv-lag", type=int, default=5)
    args = ap.parse_args()
    sources = ["iv", "ridge"] if args.res_source == "both" else [args.res_source]
    for src in sources:
        run_v7_check(res_source=src, residual_iv_lag=args.res_iv_lag)


if __name__ == "__main__":
    main()
