"""
Exp 6C: Zero-Regression Check of v0.2 (AdaptIV + 2Group + Robust Consensus Sum)
on GPT's exact locked v7 448-group benchmark (T1-T4 Base & Alt, ALL 7 doses 0..100%).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(r"D:\UAV-Distributed-Diagnosis")
V7_DIR = ROOT / "federated_sysid_pilot_v7"
V7_RES = V7_DIR / "results"
PILOT_DIR = ROOT / "anisotropic_fedsysid_pilot_v1"

sys.path.insert(0, str(V7_DIR))
sys.path.insert(0, str(PILOT_DIR))
from arx import design, P, RIDGE, OFFSET  # noqa: E402
from config import HOLD  # noqa: E402
import iv_afedsysid as iv  # noqa: E402

UAV_BLOCKS_2GRP = [list(range(1, 16)), list(range(16, 36))]
P_DIAG = iv.make_penalty_diag(36, unpenalized_intercept=True)


def main():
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
        res_list = [y[i] - x[i] @ W_loc for i in range(len(x))]
        x_list = [x[i] for i in range(len(x))]
        y_list = [y[i] for i in range(len(y))]

        lags = iv.select_adaptive_iv_lag(res_list, min_lag=5, max_lag=11)
        s2_v2 = iv.hac_variance_flights_per_axis(res_list, lags)
        Aj_l, bj_l, Sig_l, th_l = [], [], [], []
        for a in range(3):
            Aj, bj = G / s2_v2[a], h[:, a] / s2_v2[a]
            l0 = (n * RIDGE / s2_v2[a]) * P_DIAG; l0[0] = 1e-10
            Sj = np.linalg.inv(Aj + np.diag(l0)); Sj = 0.5 * (Sj + Sj.T)
            Aj_l.append(Aj); bj_l.append(bj); Sig_l.append(Sj); th_l.append(Sj @ bj)
        iv_v2 = None
        if key[1] == "local":
            At2, bt2, st2, _, _ = iv.build_iv_compressed_adaptive(x_list, y_list, res_list, RIDGE, P_DIAG, min_lag=5, max_lag=11)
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

            # Fit yaw axis (a=2) for v0.2 RobSum, Avg, Sum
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
            for m, w in [("v0.2 2Grp(Avg)", w_avg), ("v0.2 2GrpSum", w_sum), ("v0.2 AdaptRobSum", w_rob)]:
                yr = float(np.sqrt(np.mean((y_te[:, 2] - x_te @ w) ** 2)))
                rows.append(dict(ctrl=ctrl, dose=dose, method=m, rmse=yr, gain=(loc_y - yr)*1000, neg=int(yr > loc_y)))

    df = pd.DataFrame(rows)
    print(f"\n=== Exp 6C: v0.2 Zero-Regression Check on Locked v7 (448 groups, ALL 7 doses) [{time.time()-t0:.1f}s] ===")
    for ctrl in ["base", "alt"]:
        sub = df[df["ctrl"] == ctrl]
        print(f"\n[{ctrl.upper()} — 224 groups]")
        print(f"{'Method':<18s} | {'Mean Gain':>10s} | {'NegTrans%':>10s} | {'Mean RMSE':>10s} | {'d0 Gain':>9s} | {'d25 Gain':>9s} | {'d100 Gain':>9s}")
        for m in ["v0.2 2Grp(Avg)", "v0.2 2GrpSum", "v0.2 AdaptRobSum"]:
            s = sub[sub["method"] == m]
            print(f"{m:<18s} | {s.gain.mean():+9.2f}m | {s.neg.mean()*100:9.2f}% | {s.rmse.mean():10.5f} | "
                  f"{s[s.dose==0].gain.mean():+8.2f}m | {s[s.dose==25].gain.mean():+8.2f}m | {s[s.dose==100].gain.mean():+8.2f}m")


if __name__ == "__main__":
    main()
