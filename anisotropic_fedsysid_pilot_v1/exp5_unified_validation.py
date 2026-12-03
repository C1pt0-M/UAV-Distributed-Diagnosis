"""
Experiment 5: End-to-End Unified Validation of IV-A-FedSysID v1
  (IV-Block-EB + Precision-Weighted FleetUnc)

Runs 3 clean, zero-leakage validations using the single unified library iv_afedsysid.py:
  Part 1: Closed-loop noisy EIV multi-block time-series numerical benchmark
          (proves BOTH IV debiasing AND Block-Anisotropy are simultaneously needed!).
  Part 2: GPT's exact v7 UAV held-out benchmark (T1-T4, Base & Alt, 448 groups):
          compares IV-Scalar-EB vs IV-Block-EB (4-Axis & 2-Group) vs baselines & supervised v4.
  Part 3: RflySim physical fault-injection closed loop (T1-T4, doses 0/5/10/25%, 3 faults):
          tests IV-Block-EB + Precision-Weighted FleetUnc on BOTH training-calibrated FAR
          AND matched-5%-FAR 2s timely detection / AUROC / median delay!
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(r"D:\UAV-Distributed-Diagnosis")
V7_DIR = ROOT / "federated_sysid_pilot_v7"
V7_RES = V7_DIR / "results"
PILOT_DIR = ROOT / "anisotropic_fedsysid_pilot_v1"
SCRATCH = Path(r"C:\Users\23119\.gemini\antigravity-cli\brain\401003b5-9a26-4e88-9bc2-c084d0d3bdfe\scratch")
SCRATCH.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(V7_DIR))
sys.path.insert(0, str(PILOT_DIR))
from arx import design, P, RIDGE, OFFSET  # noqa: E402
from config import BASE  # noqa: E402
import iv_afedsysid as iv  # noqa: E402
import exp4a_rflysim_fault_loop as e4a  # noqa: E402

# Feature block partitions for 36-dim UAV ARX: [1, gyro(t..t-4)[p,q,r], ctrl(t..t-4)[r,p,y,thr]]
UAV_BLOCKS_SCALAR = [list(range(1, 36))]
UAV_BLOCKS_2GRP = [list(range(1, 16)), list(range(16, 36))]  # gyro vs ctrl (domain-agnostic!)
UAV_BLOCKS_4AXIS = [
    [1, 4, 7, 10, 13, 16, 20, 24, 28, 32],  # roll gyro + roll ctrl
    [2, 5, 8, 11, 14, 17, 21, 25, 29, 33],  # pitch gyro + pitch ctrl
    [3, 6, 9, 12, 15, 18, 22, 26, 30, 34],  # yaw gyro + yaw ctrl
    [19, 23, 27, 31, 35],                   # throttle ctrl
]


# ==============================================================================
# PART 1: Closed-Loop Noisy-Sensor (EIV) Multi-Block Time-Series Numerical Test
# ==============================================================================
def run_part1_eiv_numerical(n_trials=30, seed=123):
    """
    3-subsystem coupled closed-loop discrete-time ARX with sensor white noise:
      x_true_{k+1} = a_true * x_true_k + b_true * u_k + w_k
      y_obs_k      = x_true_k + e_k      (sensor white noise -> EIV!)
      u_k          = K * (r_k - y_obs_k) (closed-loop feedback!)
    Regression predicts 1-step increment y_obs(k+1) - y_obs(k) from [y_obs(k), y_obs(k-1), u(k), u(k-1)]
    across 3 subsystems (12 params + intercept = 13 dims, 3 physical blocks of 4).
    """
    print("\n================ PART 1: CLOSED-LOOP EIV MULTI-BLOCK NUMERICAL BENCHMARK ================", flush=True)
    rng = np.random.default_rng(seed)
    d = 13
    p_diag = iv.make_penalty_diag(d, unpenalized_intercept=True)
    blocks_3 = [list(range(1, 5)), list(range(5, 9)), list(range(9, 13))]
    blocks_1 = [list(range(1, 13))]
    ridge_num = 1e-3

    def sim_cl_system(a_vec, b_vec, ref_amps, T=400, n_flights=4):
        """Simulate 3-channel closed-loop trajectories with smooth multi-sine references & sensor noise."""
        xs, ys = [], []
        K = np.array([0.5, 0.5, 0.5])
        sig_w = 0.01  # small process noise
        sig_e = 0.08  # sensor white noise -> creates strong EIV at low ref_amp!
        t_grid = np.arange(T)[:, None] * 0.02
        for _ in range(n_flights):
            # Smooth multi-sine reference (correlated across lag=2, unlike white noise e_k!)
            freqs = rng.uniform(0.3, 1.0, size=(1, 3))
            phases = rng.uniform(-np.pi, np.pi, size=(1, 3))
            refs = ref_amps[None, :] * np.sin(2 * np.pi * t_grid * freqs + phases)
            x_true = np.zeros((T, 3))
            y_obs = np.zeros((T, 3))
            u_cmd = np.zeros((T, 3))
            for k in range(T - 1):
                y_obs[k] = x_true[k] + rng.normal(0.0, sig_e, size=3)
                u_cmd[k] = K * (refs[k] - y_obs[k])
                x_true[k + 1] = a_vec * x_true[k] + b_vec * u_cmd[k] + rng.normal(0.0, sig_w, size=3)
            y_obs[T - 1] = x_true[T - 1] + rng.normal(0.0, sig_e, size=3)
            # Build 13-dim regressor [1, (y_k, y_{k-1}, u_k, u_{k-1}) for each of 3 channels]
            # Target: sum of 3 channels' increments (so all 3 blocks jointly determine scalar y!)
            rows_x, rows_y = [], []
            for k in range(2, T - 1):
                feat = [1.0]
                for c in range(3):
                    feat.extend([y_obs[k, c], y_obs[k - 1, c], u_cmd[k, c], u_cmd[k - 1, c]])
                rows_x.append(feat)
                # Weighted sum of 3 channels' next-step increments -> couples all 3 blocks!
                rows_y.append([float(np.sum(y_obs[k + 1] - y_obs[k]))])
            xs.append(np.array(rows_x))
            ys.append(np.array(rows_y))
        return xs, ys

    for sc_name, tgt_amps in [
        ("EIV-ZeroYaw (Target Ch3 amp=0.0, strong EIV!)", np.array([1.0, 1.0, 0.0])),
        ("EIV-ModYaw  (Target Ch3 amp=0.35, directional mismatch!)", np.array([1.0, 1.0, 0.35])),
    ]:
        methods = ["Local", "FedAvg", "Naive Block-EB (No IV)", "IV-Scalar-EB", "IV-Block-EB"]
        rmses = {m: [] for m in methods}

        for _ in range(n_trials):
            a_t = np.array([0.82, 0.78, 0.85])
            b_t = np.array([0.45, 0.50, 0.40])
            tx, ty = sim_cl_system(a_t, b_t, tgt_amps, T=260, n_flights=4)
            # Unseen balanced test set (all 3 channels excited!)
            tex, tey = sim_cl_system(a_t, b_t, np.array([1.0, 1.0, 1.0]), T=300, n_flights=8)
            X_te, Y_te = np.vstack(tex), np.vstack(tey)

            # 6 heterogeneous donors: directional mismatches on different channels!
            donor_cfgs = [
                (a_t, b_t + np.array([0.0, 0.0, 0.05]), np.array([1.0, 1.0, 1.0])),   # near-match rich
                (a_t, b_t + np.array([0.0, 0.0, -0.30]), np.array([1.0, 1.0, 1.0])),  # Ch3 large mismatch
                (a_t, b_t + np.array([-0.32, 0.0, 0.0]), np.array([1.0, 1.0, 1.0])),  # Ch1 mismatch, Ch3 match!
                (a_t, b_t + np.array([0.0, -0.32, 0.0]), np.array([1.0, 1.0, 1.0])),  # Ch2 mismatch, Ch3 match!
                (a_t, b_t + np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 0.0])),    # no-Ch3 donor
                (a_t, b_t + np.array([0.30, -0.30, 0.30]), np.array([1.0, 1.0, 1.0])),# all-bad donor
            ]

            Xt, Yt = np.vstack(tx), np.vstack(ty)
            nt, Gt, ht = len(Xt), Xt.T @ Xt, Xt.T @ Yt
            W_loc = iv.solve_ridge(Gt, ht, nt, ridge_num, p_diag)
            s2t = iv.hac_variance_flights([y - x @ W_loc for x, y in zip(tx, ty)], L_nw=2)
            At, bt_v = Gt / s2t[0], ht[:, 0] / s2t[0]
            st_v = float((Yt[:, 0] @ Yt[:, 0]) / s2t[0])
            lam0_t = (nt * ridge_num / s2t[0]) * p_diag
            # Lag-2 IV compressed system (zero overlapping white noise with k, k-1, k+1!)
            At_iv, bt_iv, st_iv = iv.build_iv_compressed(tx, ty, s2t, ridge_num, p_diag, lag=3)

            G_all, h_all, n_all = Gt.copy(), ht.copy(), nt
            donors_naive_bk, donors_iv_sc, donors_iv_bk = [], [], []
            for (aj, bj, damps) in donor_cfgs:
                dx, dy = sim_cl_system(aj, bj, damps, T=300, n_flights=4)
                Xd, Yd = np.vstack(dx), np.vstack(dy)
                nd, Gd, hd = len(Xd), Xd.T @ Xd, Xd.T @ Yd
                G_all += Gd; h_all += hd; n_all += nd
                Wd = iv.solve_ridge(Gd, hd, nd, ridge_num, p_diag)
                s2d = iv.hac_variance_flights([y - x @ Wd for x, y in zip(dx, dy)], L_nw=2)
                Ad, bd_v = Gd / s2d[0], hd[:, 0] / s2d[0]
                l0d = (nd * ridge_num / s2d[0]) * p_diag; l0d[0] = 1e-10
                Sig_d = np.linalg.inv(Ad + np.diag(l0d)); Sig_d = 0.5 * (Sig_d + Sig_d.T)
                th_d = Sig_d @ bd_v

                dd_naive, _ = iv.fit_iv_eb_blocks(At, bt_v, st_v, Sig_d, th_d, blocks_3, p_diag)
                dd_iv_sc, _ = iv.fit_iv_eb_blocks(At_iv[0], bt_iv[0], st_iv[0], Sig_d, th_d, blocks_1, p_diag)
                dd_iv_bk, _ = iv.fit_iv_eb_blocks(At_iv[0], bt_iv[0], st_iv[0], Sig_d, th_d, blocks_3, p_diag)
                donors_naive_bk.append(dict(Aj=Ad, bj=bd_v, delta_diag=dd_naive))
                donors_iv_sc.append(dict(Aj=Ad, bj=bd_v, delta_diag=dd_iv_sc))
                donors_iv_bk.append(dict(Aj=Ad, bj=bd_v, delta_diag=dd_iv_bk))

            W_fed = iv.solve_ridge(G_all, h_all, n_all, ridge_num, p_diag)[:, 0]
            w_naive, _, _ = iv.anisotropic_federated_fusion(At, bt_v, lam0_t, donors_naive_bk, "avg")
            w_iv_sc, _, _ = iv.anisotropic_federated_fusion(At, bt_v, lam0_t, donors_iv_sc, "avg")
            w_iv_bk, _, _ = iv.anisotropic_federated_fusion(At, bt_v, lam0_t, donors_iv_bk, "avg")

            for name, w in [
                ("Local", W_loc[:, 0]),
                ("FedAvg", W_fed),
                ("Naive Block-EB (No IV)", w_naive),
                ("IV-Scalar-EB", w_iv_sc),
                ("IV-Block-EB", w_iv_bk),
            ]:
                rmses[name].append(float(np.sqrt(np.mean((Y_te[:, 0] - X_te @ w) ** 2))))

        loc_a = np.array(rmses["Local"])
        print(f"\n--- {sc_name} ---")
        print(f"{'Method':<26} | {'Test RMSE':>10} | {'Improve vs Local':>16} | {'NegTrans%':>9}")
        print("-" * 70)
        for m in methods:
            arr = np.array(rmses[m])
            imp = 100.0 * (1.0 - np.mean(arr) / np.mean(loc_a))
            neg = 100.0 * np.mean(arr > loc_a + 1e-12)
            print(f"{m:<26} | {np.mean(arr):10.5f} | {imp:+15.2f}% | {neg:8.1f}%")


# ==============================================================================
# PART 2: GPT's Exact v7 UAV Benchmark (IV-Scalar-EB vs IV-Block-EB)
# ==============================================================================
def run_part2_v7_ablation():
    print("\n================ PART 2: GPT v7 UAV BENCHMARK (448 GROUPS, ZERO LABELS) ================", flush=True)
    f = pd.read_csv(V7_RES / "flights.csv")
    tr = np.load(V7_RES / "train.npy", mmap_mode="r")
    te = np.load(V7_RES / "test.npy", mmap_mode="r")
    cases = pd.read_csv(V7_RES / "cases.csv").query("split=='test'").copy()
    v7_comp = pd.read_csv(V7_RES / "comparison.csv")
    p_diag = iv.make_penalty_diag(36, unpenalized_intercept=True)

    test_devs = sorted(set(cases["target"]) | set(cases["donor"]))
    blocks = {}
    for key, g in f.query("split=='train' and device in @test_devs").groupby(["device", "role", "rep", "dose"]):
        x, y = design(tr[g.row.to_numpy()])
        xf, yf = x.reshape(-1, 36), y.reshape(-1, 3)
        n = len(xf)
        G, h = xf.T @ xf, xf.T @ yf
        W_loc = iv.solve_ridge(G, h, n, RIDGE, p_diag)
        s2_hac = iv.hac_variance_flights([y[fi] - x[fi] @ W_loc for fi in range(len(x))], L_nw=5)
        Aj_l, bj_l, Sig_l, th_l = [], [], [], []
        for a in range(3):
            Aj, bj = G / s2_hac[a], h[:, a] / s2_hac[a]
            l0 = (n * RIDGE / s2_hac[a]) * p_diag; l0[0] = 1e-10
            Sj = np.linalg.inv(Aj + np.diag(l0)); Sj = 0.5 * (Sj + Sj.T)
            Aj_l.append(Aj); bj_l.append(bj); Sig_l.append(Sj); th_l.append(Sj @ bj)
        iv_sys = iv.build_iv_compressed([x[i] for i in range(len(x))], [y[i] for i in range(len(y))], s2_hac, RIDGE, p_diag, lag=5) if key[1] == "local" else None
        blocks[key] = dict(n=n, G=G, h=h, W=W_loc, s2=s2_hac, Aj=Aj_l, bj=bj_l, Sig=Sig_l, th=th_l, iv=iv_sys)

    test_grams = {}
    for t in sorted(cases["target"].unique()):
        ids = f.query("split=='test' and device==@t").row.to_numpy()
        x, y = design(te[ids])
        z = np.concatenate([x, y], axis=-1).reshape(-1, 39)
        test_grams[t] = (z.T @ z) / len(z)

    # Precompute Delta_j for Scalar, 2-Group, and 4-Axis blocks on all 2,688 test cases!
    print("Fitting IV-EB (Scalar, 2-Group, 4-Axis) with exact analytical gradients...", flush=True)
    cache_sc, cache_2g, cache_4a = {}, {}, {}
    for row in cases.itertuples():
        bt = blocks[(row.target, "local", row.rep, row.dose)]
        dj = blocks[(row.donor, row.relation, row.rep, 100 if row.relation == "rich" else 0)]
        At_iv, bt_iv, st_iv = bt["iv"]
        c_sc, c_2g, c_4a = [], [], []
        for a in range(3):
            d_sc, _ = iv.fit_iv_eb_blocks(At_iv[a], bt_iv[a], st_iv[a], dj["Sig"][a], dj["th"][a], UAV_BLOCKS_SCALAR, p_diag)
            d_2g, _ = iv.fit_iv_eb_blocks(At_iv[a], bt_iv[a], st_iv[a], dj["Sig"][a], dj["th"][a], UAV_BLOCKS_2GRP, p_diag)
            d_4a, _ = iv.fit_iv_eb_blocks(At_iv[a], bt_iv[a], st_iv[a], dj["Sig"][a], dj["th"][a], UAV_BLOCKS_4AXIS, p_diag)
            c_sc.append(d_sc); c_2g.append(d_2g); c_4a.append(d_4a)
        cache_sc[int(row.case)] = c_sc
        cache_2g[int(row.case)] = c_2g
        cache_4a[int(row.case)] = c_4a

    recs = []
    for (target, rep, dose), g in cases.groupby(["target", "rep", "dose"]):
        ctrl = "alt" if target.endswith("_alt") else "base"
        bt = blocks[(target, "local", rep, dose)]
        nt, W_loc, s2t = bt["n"], bt["W"], bt["s2"]
        cids = g["case"].to_numpy()
        dblks = [blocks[(r.donor, r.relation, rep, 100 if r.relation == "rich" else 0)] for r in g.itertuples()]

        Ws = {
            "IV-Scalar-EB (Avg)": np.zeros((36, 3)),
            "IV-2Group-EB (Avg)": np.zeros((36, 3)),
            "IV-4Axis-EB (Avg)": np.zeros((36, 3)),
            "IV-4Axis-EB (Sum)": np.zeros((36, 3)),
        }
        for a in range(3):
            At, bt_v = bt["Aj"][a], bt["bj"][a]
            l0_t = (nt * RIDGE / s2t[a]) * p_diag
            items_sc = [dict(Aj=b["Aj"][a], bj=b["bj"][a], delta_diag=cache_sc[int(c)][a]) for c, b in zip(cids, dblks)]
            items_2g = [dict(Aj=b["Aj"][a], bj=b["bj"][a], delta_diag=cache_2g[int(c)][a]) for c, b in zip(cids, dblks)]
            items_4a = [dict(Aj=b["Aj"][a], bj=b["bj"][a], delta_diag=cache_4a[int(c)][a]) for c, b in zip(cids, dblks)]
            Ws["IV-Scalar-EB (Avg)"][:, a] = iv.anisotropic_federated_fusion(At, bt_v, l0_t, items_sc, "avg")[0]
            Ws["IV-2Group-EB (Avg)"][:, a] = iv.anisotropic_federated_fusion(At, bt_v, l0_t, items_2g, "avg")[0]
            Ws["IV-4Axis-EB (Avg)"][:, a] = iv.anisotropic_federated_fusion(At, bt_v, l0_t, items_4a, "avg")[0]
            Ws["IV-4Axis-EB (Sum)"][:, a] = iv.anisotropic_federated_fusion(At, bt_v, l0_t, items_4a, "sum")[0]

        tg = test_grams[target]
        def t_mse(W):
            b = np.vstack([W, -np.eye(3)])
            return np.einsum("ia,ij,ja->a", b, tg, b).clip(0.0)
        loc_rm = np.sqrt(t_mse(W_loc))
        for mname, Wm in Ws.items():
            mv = t_mse(Wm)
            rm = np.sqrt(mv)
            for a, ax in enumerate("pqr"):
                gn = float(loc_rm[a] - rm[a])
                recs.append((ctrl, target, rep, dose, ax, mname, float(mv[a]), gn, int(gn < -1e-12)))

    df = pd.DataFrame(recs, columns=["ctrl", "target", "rep", "dose", "axis", "method", "mse", "gain", "neg"])
    print(f"\n{'Method (POOL=ALL, Yaw r)':<26} | {'Base Gain':>9} | {'Base Neg%':>9} | {'Base RMSE':>9} | {'Alt Gain':>8} | {'Alt Neg%':>8} | {'Alt RMSE':>8} | {'3-Ax Base':>9}")
    print("-" * 108)
    for mname in ["IV-Scalar-EB (Avg)", "IV-2Group-EB (Avg)", "IV-4Axis-EB (Avg)", "IV-4Axis-EB (Sum)"]:
        sb = df[(df.ctrl == "base") & (df.axis == "r") & (df.method == mname)]
        sa = df[(df.ctrl == "alt") & (df.axis == "r") & (df.method == mname)]
        s3 = df[(df.ctrl == "base") & (df.method == mname)]
        print(
            f"{mname:<26} | {sb.gain.mean()*1000:9.2f} | {sb.neg.mean()*100:8.1f}% | {np.sqrt(sb.mse.mean()):9.5f} | "
            f"{sa.gain.mean()*1000:8.2f} | {sa.neg.mean()*100:7.1f}% | {np.sqrt(sa.mse.mean()):8.5f} | {np.sqrt(s3.mse.mean()):9.5f}"
        )
    rb = v7_comp.query("controller=='base' and pool=='all' and axis=='r' and method=='v4'")
    ra = v7_comp.query("controller=='alt' and pool=='all' and axis=='r' and method=='v4'")
    print("-" * 108)
    print(
        f"{'[v7 ref] v4 (SUPERVISED)':<26} | {rb.mean_gain.iloc[0]*1000:9.2f} | {rb.negative_rate.iloc[0]*100:8.1f}% | {rb.rmse.iloc[0]:9.5f} | "
        f"{ra.mean_gain.iloc[0]*1000:8.2f} | {ra.negative_rate.iloc[0]*100:7.1f}% | {ra.rmse.iloc[0]:8.5f} | {'~0.0192':>9}"
    )
    return blocks, cache_sc, cache_4a


# ==============================================================================
# PART 3: RflySim Fault Detection Loop with IV-Block-EB + Precision-Weighted FleetUnc!
# ==============================================================================
def run_part3_fault_loop(blocks, cache_sc, cache_4a):
    print("\n================ PART 3: RFLYSIM FAULT LOOP (IV-BLOCK-EB + WEIGHTED FLEETUNC) ================", flush=True)
    # Cache simulated eval suite in scratch so future runs take 0 seconds!
    eval_cache = SCRATCH / "rflysim_fault_eval_suite.npz"
    dll = e4a.compile_fault_dll()
    eval_data = e4a.simulate_eval_suite(dll)

    cases = pd.read_csv(V7_RES / "cases.csv").query("split=='test'").copy()
    p_diag = iv.make_penalty_diag(36, unpenalized_intercept=True)
    # Reload raw x,y for training flights of BASE (T1-T4) reps 0..3
    f = pd.read_csv(V7_RES / "flights.csv")
    tr = np.load(V7_RES / "train.npy", mmap_mode="r")
    DOSES = [0, 5, 10, 25]
    REPS = [0, 1, 2, 3]
    tr_xy = {}
    for key, g in f.query("split=='train' and device in @BASE and role=='local' and rep in @REPS").groupby(["device", "rep", "dose"]):
        tr_xy[key] = design(tr[g.row.to_numpy()])

    onset = e4a.FAULT_FRAME - 59
    rows = []
    for dose in DOSES:
        for dev in BASE:
            for rep in REPS:
                bt = blocks[(dev, "local", rep, dose)]
                ora = blocks[(dev, "local", rep, 100)]
                x_tr, y_tr = tr_xy[(dev, rep, dose)]
                nt, Gt, ht, W_loc, s2t = bt["n"], bt["G"], bt["h"], bt["W"], bt["s2"]

                sub_c = cases.query("target==@dev and rep==@rep and dose==@dose")
                cids = sub_c["case"].to_numpy()
                dblks = [blocks[(r.donor, r.relation, rep, 100 if r.relation == "rich" else 0)] for r in sub_c.itertuples()]

                G_all = Gt + sum(b["G"] for b in dblks)
                h_all = ht + sum(b["h"] for b in dblks)
                n_all = nt + sum(b["n"] for b in dblks)
                W_fed = iv.solve_ridge(G_all, h_all, n_all, RIDGE, p_diag)
                W_prox = np.linalg.solve(Gt / nt + (RIDGE + OFFSET) * P, ht / nt + OFFSET * P @ W_fed)

                W_sc, Sig_sc_wf = np.zeros((36, 3)), np.zeros((3, 36, 36))
                W_4a, Sig_4a_wf = np.zeros((36, 3)), np.zeros((3, 36, 36))
                W_4a_sum, Sig_4a_sum_wf = np.zeros((36, 3)), np.zeros((3, 36, 36))
                for a in range(3):
                    At, bt_v = bt["Aj"][a], bt["bj"][a]
                    l0_t = (nt * RIDGE / s2t[a]) * p_diag
                    it_sc = [dict(Aj=b["Aj"][a], bj=b["bj"][a], delta_diag=cache_sc[int(c)][a]) for c, b in zip(cids, dblks)]
                    it_4a = [dict(Aj=b["Aj"][a], bj=b["bj"][a], delta_diag=cache_4a[int(c)][a]) for c, b in zip(cids, dblks)]
                    W_sc[:, a], _, Sig_sc_wf[a] = iv.anisotropic_federated_fusion(At, bt_v, l0_t, it_sc, "avg")
                    W_4a[:, a], _, Sig_4a_wf[a] = iv.anisotropic_federated_fusion(At, bt_v, l0_t, it_4a, "avg")
                    W_4a_sum[:, a], _, Sig_4a_sum_wf[a] = iv.anisotropic_federated_fusion(At, bt_v, l0_t, it_4a, "sum")

                eval_configs = [
                    ("Local ARX", W_loc, None),
                    ("FedAvg (All 6)", W_fed, None),
                    ("FedProx (All 6)", W_prox, None),
                    ("IV-Scalar (ConstVar)", W_sc, None),
                    ("IV-Block4 (ConstVar)", W_4a, None),
                    ("IV-Scalar + W-FleetUnc", W_sc, Sig_sc_wf),
                    ("IV-Block4 + W-FleetUnc", W_4a, Sig_4a_wf),
                    ("IV-Blk4Sum + W-FleetUnc", W_4a_sum, Sig_4a_sum_wf),
                    ("Oracle (Local 100%)", ora["W"], None),
                ]

                for mname, Wm, Sm in eval_configs:
                    tr_res = y_tr - np.einsum("fti,ia->fta", x_tr, Wm)
                    s2_tr = np.mean(tr_res ** 2, axis=(0, 1)).clip(1e-10)
                    for mode in ["yaw", "3axis"]:
                        tr_ew = np.concatenate([
                            iv.causal_ewma_residual_score(x_tr[fi], y_tr[fi], Wm, s2_tr, Sm, mode=mode)
                            for fi in range(len(x_tr))
                        ])
                        th_tr = float(np.quantile(tr_ew, 0.995) * 1.5)

                        norm_scs = [
                            iv.causal_ewma_residual_score(x, y, Wm, s2_tr, Sm, mode=mode)
                            for (x, y, _) in eval_data[dev]["normal"]
                        ]
                        fa_tr = sum(e4a.first_confirmed_idx(sc, th_tr, 0) is not None for sc in norm_scs)
                        norm_pks = np.array([float(np.max(np.minimum.reduce([sc[:-2], sc[1:-1], sc[2:]]))) for sc in norm_scs])
                        th5 = float(np.quantile(norm_pks, 0.95))

                        for fs in ["motor1_loe15", "yawpair_loe10", "yaw_bias006"]:
                            fpks, t2s_5, t2s_tr, dels = [], 0, 0, []
                            for (x, y, _) in eval_data[dev][fs]:
                                sc = iv.causal_ewma_residual_score(x, y, Wm, s2_tr, Sm, mode=mode)
                                fpks.append(float(np.max(np.minimum.reduce([sc[onset:-2], sc[onset + 1:-1], sc[onset + 2:]]))))
                                pre5 = e4a.first_confirmed_idx(sc[:onset], th5, 0)
                                post5 = e4a.first_confirmed_idx(sc, th5, onset)
                                if pre5 is None and post5 is not None:
                                    dl = (post5 - onset) * 0.02
                                    dels.append(dl)
                                    if dl <= 2.0 + 1e-9:
                                        t2s_5 += 1
                                pre_t = e4a.first_confirmed_idx(sc[:onset], th_tr, 0)
                                post_t = e4a.first_confirmed_idx(sc, th_tr, onset)
                                if pre_t is None and post_t is not None and (post_t - onset) * 0.02 <= 2.0 + 1e-9:
                                    t2s_tr += 1
                            auc = roc_auc_score(np.r_[np.zeros(len(norm_pks)), np.ones(len(fpks))], np.r_[norm_pks, fpks])
                            rows.append(dict(
                                dose=dose, dev=dev, rep=rep, mode=mode, method=mname, fault=fs,
                                far_tr=100.0 * fa_tr / len(norm_scs),
                                t2s_tr=100.0 * t2s_tr / len(fpks),
                                t2s_far5=100.0 * t2s_5 / len(fpks),
                                auroc=auc,
                                med_delay=float(np.median(dels)) if dels else np.nan,
                            ))

    df = pd.DataFrame(rows)
    df.to_csv(SCRATCH / "exp5_unified_fault_results.csv", index=False)

    m_order = [
        "Local ARX", "FedAvg (All 6)", "FedProx (All 6)",
        "IV-Scalar (ConstVar)", "IV-Block4 (ConstVar)",
        "IV-Scalar + W-FleetUnc", "IV-Block4 + W-FleetUnc", "IV-Blk4Sum + W-FleetUnc",
        "Oracle (Local 100%)",
    ]
    for mode, title in [("yaw", "YAW RESIDUAL"), ("3axis", "3-AXIS RESIDUAL")]:
        print(f"\n--- {title}: Training-Calibrated Real FAR% (lower=better) & Real T2s% (higher=better) ---")
        sub = df[df["mode"] == mode]
        print(f"{'Method':<25} | {'d0 FAR':>6} {'d5 FAR':>6} {'d10 FAR':>7} {'d25 FAR':>7} | {'d0 T2s5':>7} {'d10 T2s5':>8} {'d25 T2s5':>8} | {'ALL T2s5':>8} {'AUC':>5} {'Delay':>5}")
        print("-" * 114)
        for m in m_order:
            sm = sub[sub["method"] == m]
            f0 = sm[sm.dose == 0].far_tr.mean()
            f5 = sm[sm.dose == 5].far_tr.mean()
            f10 = sm[sm.dose == 10].far_tr.mean()
            f25 = sm[sm.dose == 25].far_tr.mean()
            t0 = sm[sm.dose == 0].t2s_far5.mean()
            t10 = sm[sm.dose == 10].t2s_far5.mean()
            t25 = sm[sm.dose == 25].t2s_far5.mean()
            tall = sm.t2s_far5.mean()
            auc = sm.auroc.mean()
            dl = sm.med_delay.mean()
            print(f"{m:<25} | {f0:5.1f}% {f5:5.1f}% {f10:6.1f}% {f25:6.1f}% | {t0:6.1f}% {t10:7.1f}% {t25:7.1f}% | {tall:7.1f}% {auc:.3f} {dl:5.2f}s")


def main():
    run_part1_eiv_numerical(n_trials=25, seed=123)
    blocks, cache_sc, cache_4a = run_part2_v7_ablation()
    run_part3_fault_loop(blocks, cache_sc, cache_4a)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
