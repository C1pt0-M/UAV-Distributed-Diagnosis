"""
Experiment 6B: Head-to-Head v0.1 vs v0.2 Retest on the EXACT Same 4 Stress Tests!
=================================================================================
Identical seeds, identical 16-UAV physics, identical Byzantine attacks, identical
colored noise, and identical 6 +/- 3 m/s turbulent wind gusts as exp6_stress_tests.py.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(r"D:\UAV-Distributed-Diagnosis")
V7_DIR = ROOT / "federated_sysid_pilot_v7"
PILOT_DIR = ROOT / "anisotropic_fedsysid_pilot_v1"

sys.path.insert(0, str(V7_DIR))
sys.path.insert(0, str(PILOT_DIR))
from arx import design, P, RIDGE, OFFSET  # noqa: E402
from config import CONFIG, BASE, TASKS  # noqa: E402
import iv_afedsysid as iv  # noqa: E402
import exp4a_rflysim_fault_loop as e4a  # noqa: E402
import exp6_stress_tests as e6  # noqa: E402

UAV_BLOCKS_2GRP = [list(range(1, 16)), list(range(16, 36))]
P_DIAG = iv.make_penalty_diag(36, unpenalized_intercept=True)
FAULT_FRAME = e6.FAULT_FRAME


def build_node_block_v2(raw_flights, need_iv=True):
    """Builds BOTH v0.1 (fixed L=5) and v0.2 (Bartlett-ACF adaptive lag) blocks cleanly."""
    x, y = design(raw_flights)
    xf, yf = x.reshape(-1, 36), y.reshape(-1, 3)
    n = len(xf)
    G = xf.T @ xf
    h = xf.T @ yf
    W_loc = iv.solve_ridge(G, h, n, RIDGE, P_DIAG)
    res_list = [y[i] - x[i] @ W_loc for i in range(len(x))]

    # v0.1 fixed L=5 HAC & stats
    s2_v1 = iv.hac_variance_flights(res_list, L_nw=5)
    Aj_1, bj_1, Sig_1, th_1 = [], [], [], []
    for a in range(3):
        Aj = G / s2_v1[a]; bj = h[:, a] / s2_v1[a]
        l0 = (n * RIDGE / s2_v1[a]) * P_DIAG; l0[0] = 1e-10
        Sj = np.linalg.inv(Aj + np.diag(l0)); Sj = 0.5 * (Sj + Sj.T)
        Aj_1.append(Aj); bj_1.append(bj); Sig_1.append(Sj); th_1.append(Sj @ bj)

    # v0.2 adaptive lag + matched HAC
    x_list = [x[i] for i in range(len(x))]
    y_list = [y[i] for i in range(len(y))]
    lags_v2 = iv.select_adaptive_iv_lag(res_list, min_lag=5, max_lag=11)
    s2_v2 = iv.hac_variance_flights_per_axis(res_list, lags_v2)
    Aj_2, bj_2, Sig_2, th_2 = [], [], [], []
    for a in range(3):
        Aj = G / s2_v2[a]; bj = h[:, a] / s2_v2[a]
        l0 = (n * RIDGE / s2_v2[a]) * P_DIAG; l0[0] = 1e-10
        Sj = np.linalg.inv(Aj + np.diag(l0)); Sj = 0.5 * (Sj + Sj.T)
        Aj_2.append(Aj); bj_2.append(bj); Sig_2.append(Sj); th_2.append(Sj @ bj)

    iv_v1, iv_v2 = None, None
    if need_iv:
        iv_v1 = iv.build_iv_compressed(x_list, y_list, s2_v1, RIDGE, P_DIAG, lag=5)
        At2, bt2, st2, _, _ = iv.build_iv_compressed_adaptive(x_list, y_list, res_list, RIDGE, P_DIAG, min_lag=5, max_lag=11)
        iv_v2 = (At2, bt2, st2)

    return dict(
        n=n, G=G, h=h, x=x, y=y, W=W_loc,
        s2_v1=s2_v1, Aj_1=Aj_1, bj_1=bj_1, Sig_1=Sig_1, th_1=th_1, iv_v1=iv_v1,
        s2_v2=s2_v2, Aj_2=Aj_2, bj_2=bj_2, Sig_2=Sig_2, th_2=th_2, iv_v2=iv_v2, lags_v2=lags_v2,
    )


def fit_v1_vs_v2(bt, donor_blks):
    nt, Gt, ht = bt["n"], bt["G"], bt["h"]
    G_all = Gt + sum(b["G"] for b in donor_blks)
    h_all = ht + sum(b["h"] for b in donor_blks)
    n_all = nt + sum(b["n"] for b in donor_blks)
    W_loc = bt["W"]
    W_fed = iv.solve_ridge(G_all, h_all, n_all, RIDGE, P_DIAG)

    W_v1_avg = np.zeros((36, 3)); Sig_v1_avg = np.zeros((3, 36, 36))
    W_v1_sum = np.zeros((36, 3)); Sig_v1_sum = np.zeros((3, 36, 36))
    W_v2_rob = np.zeros((36, 3)); Sig_v2_rob = np.zeros((3, 36, 36))

    At1_iv, bt1_iv, st1_iv = bt["iv_v1"]
    At2_iv, bt2_iv, st2_iv = bt["iv_v2"]

    for a in range(3):
        # v0.1
        At1, bt1 = bt["Aj_1"][a], bt["bj_1"][a]
        l0_1 = (nt * RIDGE / bt["s2_v1"][a]) * P_DIAG
        it1 = []
        for b in donor_blks:
            d1, _ = iv.fit_iv_eb_blocks(At1_iv[a], bt1_iv[a], st1_iv[a], b["Sig_1"][a], b["th_1"][a], UAV_BLOCKS_2GRP, P_DIAG)
            it1.append(dict(Aj=b["Aj_1"][a], bj=b["bj_1"][a], delta_diag=d1, th=b["th_1"][a]))
        W_v1_avg[:, a], _, Sig_v1_avg[a] = iv.anisotropic_federated_fusion(At1, bt1, l0_1, it1, "avg")
        W_v1_sum[:, a], _, Sig_v1_sum[a] = iv.anisotropic_federated_fusion(At1, bt1, l0_1, it1, "sum")

        # v0.2: Adaptive-Lag IV + Robust Consensus-Gated Precision Sum
        At2, bt2 = bt["Aj_2"][a], bt["bj_2"][a]
        l0_2 = (nt * RIDGE / bt["s2_v2"][a]) * P_DIAG
        it2 = []
        for b in donor_blks:
            d2, _ = iv.fit_iv_eb_blocks(At2_iv[a], bt2_iv[a], st2_iv[a], b["Sig_2"][a], b["th_2"][a], UAV_BLOCKS_2GRP, P_DIAG)
            it2.append(dict(Aj=b["Aj_2"][a], bj=b["bj_2"][a], delta_diag=d2, th=b["th_2"][a]))
        W_v2_rob[:, a], _, Sig_v2_rob[a] = iv.anisotropic_federated_fusion(At2, bt2, l0_2, it2, "robust_sum")

    return {
        "Local": (W_loc, None),
        "FedAvg": (W_fed, None),
        "v0.1 2Grp(Avg)": (W_v1_avg, Sig_v1_avg),
        "v0.1 2GrpSum": (W_v1_sum, Sig_v1_sum),
        "v0.2 AdaptRobSum": (W_v2_rob, Sig_v2_rob),
    }


def eval_fault_v1_or_v2(Wm, Sm, x_tr, y_tr, norm_flights, fault_dict, mode="3axis", use_v2_detector=False):
    tr_res = y_tr - np.einsum("fti,ia->fta", x_tr, Wm)
    s2_tr = np.mean(tr_res ** 2, axis=(0, 1)).clip(1e-10)
    scorer = (
        (lambda x, y: iv.causal_robust_ewma_score(x, y, Wm, s2_tr, Sm, mode=mode, adaptive_env=True))
        if use_v2_detector
        else (lambda x, y: iv.causal_ewma_residual_score(x, y, Wm, s2_tr, Sm, mode=mode))
    )
    tr_ew = np.concatenate([scorer(x_tr[fi], y_tr[fi]) for fi in range(len(x_tr))])
    th_tr = float(np.quantile(tr_ew, 0.995) * 1.5)
    norm_scs = [scorer(x, y) for (x, y) in norm_flights]
    far_tr = np.mean([e4a.first_confirmed_idx(sc, th_tr, 0) is not None for sc in norm_scs]) * 100.0
    norm_pks = np.array([float(np.max(np.minimum.reduce([sc[:-2], sc[1:-1], sc[2:]]))) for sc in norm_scs])
    th5 = float(np.quantile(norm_pks, 0.95))

    onset = FAULT_FRAME - 59
    t2s_all, auc_all, del_all = [], [], []
    for fname, flist in fault_dict.items():
        fpks, t2s_cnt = [], 0
        for (x, y) in flist:
            sc = scorer(x, y)
            fpks.append(float(np.max(np.minimum.reduce([sc[onset:-2], sc[onset + 1:-1], sc[onset + 2:]]))))
            pre5 = e4a.first_confirmed_idx(sc[:onset], th5, 0)
            post5 = e4a.first_confirmed_idx(sc, th5, onset)
            if pre5 is None and post5 is not None:
                dl = (post5 - onset) * 0.02
                del_all.append(dl)
                if dl <= 2.0 + 1e-9:
                    t2s_cnt += 1
        auc_all.append(float(roc_auc_score(
            np.concatenate([np.zeros(len(norm_pks)), np.ones(len(fpks))]),
            np.concatenate([norm_pks, np.array(fpks)]),
        )))
        t2s_all.append(t2s_cnt / len(flist) * 100.0)
    return dict(
        far_tr=far_tr,
        t2s=float(np.mean(t2s_all)),
        auc=float(np.mean(auc_all)),
        delay=float(np.median(del_all)) if del_all else np.nan,
    )


def retest_1(dll):
    t0 = time.time()
    print("\n" + "=" * 96)
    print("RETEST 1 (v0.1 vs v0.2): 16-UAV Full-Parameter Fleet + Dual-Axis Deficit + Fault Detection")
    print("=" * 96, flush=True)
    rng = np.random.default_rng(20261203)
    N_UAV = 16
    cfgs = []
    for i in range(N_UAV):
        fam = i % 3
        mass = [1.22, 1.55, 1.95][fam] * rng.uniform(0.92, 1.08)
        scale_J = mass / 1.515
        cfgs.append(np.array([
            mass,
            0.0211 * scale_J * rng.uniform(0.75, 1.30),
            0.0219 * scale_J * rng.uniform(0.75, 1.30),
            0.0420 * scale_J * rng.uniform(0.70, 1.38),
            rng.uniform(0.018, 0.054),
            1.681e-5 * rng.uniform(0.80, 1.25),
            2.20e-7 * rng.uniform(0.65, 1.45),
            rng.uniform(0.10, 0.20),
            rng.uniform(0.042, 0.068),
            rng.uniform(0.88, 1.18),
        ], dtype=np.float64))
    zst = np.array([0., 0., 0., 0., 1.])

    dr, dn, t1b, t1c, te_xy = [], [], [], [], []
    fd_norm, fd_faults = {}, {}
    for u in range(N_UAV):
        cfg = cfgs[u]
        dr.append(build_node_block_v2(np.stack([e6.sim_flight(dll, cfg, zst, task, 100000 + u*1000 + ti*20 + k) for ti, task in enumerate(TASKS) for k in range(2)]), need_iv=False))
        dn.append(build_node_block_v2(np.stack([e6.sim_flight(dll, cfg, zst, task, 150000 + u*1000 + ti*20 + k) for ti, task in enumerate(["hover", "roll", "pitch", "no_yaw"]) for k in range(3)]), need_iv=False))
        t1b.append(build_node_block_v2(np.stack([e6.sim_flight(dll, cfg, zst, task, 250000 + u*1000 + ti*20 + k) for ti, task in enumerate(["hover", "roll"]) for k in range(6)]), need_iv=True))
        t1c.append(build_node_block_v2(np.stack([e6.sim_flight(dll, cfg, zst, task, 300000 + u*1000 + ti*20 + k, dose_pitch=10, dose_yaw=10) for ti, task in enumerate(TASKS) for k in range(2)]), need_iv=True))
        te_xy.append(design(np.stack([e6.sim_flight(dll, cfg, zst, task, 400000 + u*1000 + ti*20 + k) for ti, task in enumerate(TASKS) for k in range(3)])))
        if u < 8:
            fd_norm[u] = [tuple(z[0] for z in design(e6.sim_flight(dll, cfg, zst, task, 500000 + u*1000 + ti*20 + k)[None])) for ti, task in enumerate(TASKS) for k in range(4)]
            fd_faults[u] = {
                fn: [tuple(z[0] for z in design(e6.sim_flight(dll, cfg, zst, task, 600000 + u*10000 + ft*1000 + ti*20 + k, fault_type=ft, fault_frame=FAULT_FRAME, fault_mag=fm)[None]))
                     for ti, task in enumerate(TASKS) for k in range(3)]
                for fn, ft, fm in [("motor1_loe15", 1, 0.15), ("yawpair_loe10", 2, 0.10), ("pitchpair_loe15", 5, 0.15), ("yaw_bias006", 3, 0.06)]
            }

    for rname, tlist in [("1B: DUAL-AXIS Deficit (0% Pitch & 0% Yaw)", t1b), ("1C: Weak 10% Pitch & Yaw", t1c)]:
        rows = []
        for u in range(N_UAV):
            others = [j for j in range(N_UAV) if j != u]
            dblks = [dr[j] if idx < 10 else dn[j] for idx, j in enumerate(others)]
            models = fit_v1_vs_v2(tlist[u], dblks)
            xt, yt = te_xy[u]
            loc_r = e6.eval_rmse_3axis(models["Local"][0], xt, yt)
            for m, (Wm, _) in models.items():
                rm = e6.eval_rmse_3axis(Wm, xt, yt)
                rows.append(dict(method=m, rp=rm[0], rq=rm[1], rr=rm[2], gm=(np.mean(loc_r) - np.mean(rm))*1000,
                                 neg_p=int(rm[0]>loc_r[0]), neg_q=int(rm[1]>loc_r[1]), neg_r=int(rm[2]>loc_r[2]), neg_m=int(np.mean(rm)>np.mean(loc_r))))
        df = pd.DataFrame(rows)
        print(f"\n--- {rname} ---")
        print(f"{'Method':<18s} | {'p RMSE':>7s} {'q RMSE':>7s} {'r RMSE':>7s} | {'3Ax Gain':>9s} | {'Neg% (p/q/r/3Ax)':>18s}")
        for m in ["Local", "FedAvg", "v0.1 2Grp(Avg)", "v0.1 2GrpSum", "v0.2 AdaptRobSum"]:
            s = df[df["method"] == m]
            print(f"{m:<18s} | {s.rp.mean():7.5f} {s.rq.mean():7.5f} {s.rr.mean():7.5f} | {s.gm.mean():+8.2f}m | "
                  f"{s.neg_p.mean()*100:3.0f}%/{s.neg_q.mean()*100:3.0f}%/{s.neg_r.mean()*100:3.0f}%/{s.neg_m.mean()*100:3.0f}%")

    # 1B Fault Detection: compare v0.1 mean-detector vs v0.2 GLRT-max detector!
    print("\n--- 1B Fault Detection (3-Axis under Dual-Axis 0% Deficit, U00..U07) ---")
    fd_rows = []
    for u in range(8):
        others = [j for j in range(N_UAV) if j != u]
        dblks = [dr[j] if idx < 10 else dn[j] for idx, j in enumerate(others)]
        models = fit_v1_vs_v2(t1b[u], dblks)
        bt = t1b[u]
        for tag, mkey, v2d in [
            ("Local (v0.1 det)", "Local", False),
            ("FedAvg (v0.1 det)", "FedAvg", False),
            ("v0.1 2Grp(Avg)", "v0.1 2Grp(Avg)", False),
            ("v0.1 2GrpSum", "v0.1 2GrpSum", False),
            ("v0.2 + v0.1 det", "v0.2 AdaptRobSum", False),
            ("v0.2 FULL (GLRT)", "v0.2 AdaptRobSum", True),
        ]:
            Wm, Sm = models[mkey]
            r = eval_fault_v1_or_v2(Wm, Sm, bt["x"], bt["y"], fd_norm[u], fd_faults[u], mode="3axis", use_v2_detector=v2d)
            r["method"] = tag
            fd_rows.append(r)
    fdf = pd.DataFrame(fd_rows)
    print(f"{'Method':<18s} | {'FAR_tr':>7s} | {'T2s@5%':>7s} | {'AUROC':>6s} | {'Delay':>6s}")
    for m in ["Local (v0.1 det)", "FedAvg (v0.1 det)", "v0.1 2Grp(Avg)", "v0.1 2GrpSum", "v0.2 + v0.1 det", "v0.2 FULL (GLRT)"]:
        s = fdf[fdf["method"] == m]
        print(f"{m:<18s} | {s.far_tr.mean():6.1f}% | {s.t2s.mean():6.1f}% | {s.auc.mean():6.3f} | {s.delay.median():5.2f}s")
    print(f"[Retest 1 finished in {time.time()-t0:.1f}s]", flush=True)


def retest_2(dll):
    t0 = time.time()
    print("\n" + "=" * 96)
    print("RETEST 2 (v0.1 vs v0.2): Poisoned / Faulty / Byzantine Donor Attacks at dose = 0%, 5%, 10%, 25%")
    print("=" * 96, flush=True)
    zst = np.array([0., 0., 0., 0., 1.])
    DOSES = [0, 5, 10, 25]
    REPS = [0, 1, 2]
    dr, dn, tb, te = {}, {}, {}, {}
    for di, dev in enumerate(BASE):
        c10 = e6.cfg10(CONFIG[dev])
        te[dev] = design(np.stack([e6.sim_flight(dll, c10, zst, t, 700000 + di*1000 + ti*20 + k) for ti, t in enumerate(TASKS) for k in range(3)]))
        for rep in REPS:
            dr[(dev, rep)] = build_node_block_v2(np.stack([e6.sim_flight(dll, c10, zst, t, 710000 + di*10000 + rep*1000 + ti*20 + k) for ti, t in enumerate(TASKS) for k in range(2)]), need_iv=False)
            dn[(dev, rep)] = build_node_block_v2(np.stack([e6.sim_flight(dll, c10, zst, t, 720000 + di*10000 + rep*1000 + ti*20 + k) for ti, t in enumerate(["hover", "roll", "pitch", "no_yaw"]) for k in range(3)]), need_iv=False)
            for dose in DOSES:
                tb[(dev, rep, dose)] = build_node_block_v2(np.stack([e6.sim_flight(dll, c10, zst, t, 730000 + di*10000 + rep*1000 + dose*100 + ti*10 + k, dose_yaw=dose) for ti, t in enumerate(TASKS) for k in range(2)]), need_iv=True)

    def make_poison(dev, rep, kind, inflate=False, seed_off=0):
        c = e6.cfg10(CONFIG[dev]).copy(); st = zst.copy()
        if kind == "yaw_flip": st[4] = -1.0
        elif kind == "cm_3x": c[6] *= 3.0
        elif kind == "degraded_40": st[4] = 0.60
        b = build_node_block_v2(np.stack([e6.sim_flight(dll, c, st, t, 780000 + seed_off + rep*1000 + ti*20 + k) for ti, t in enumerate(TASKS) for k in range(2)]), need_iv=False)
        if inflate:
            b["G"] = b["G"]*3.; b["h"] = b["h"]*3.; b["n"] = b["n"]*3
            for k in ["Aj_1", "bj_1", "Aj_2", "bj_2"]: b[k] = [v*3. for v in b[k]]
            for k in ["Sig_1", "Sig_2"]: b[k] = [v/3. for v in b[k]]
        return b

    attacks = [
        ("Clean (0 poison)", [], False),
        ("2A: +1 Stealthy Yaw-INVERTED (-1x)", ["yaw_flip"], False),
        ("2B: +1 Stealthy 3x-Cm", ["cm_3x"], False),
        ("2D: +2 Byzantine 3x-Cm + 3x-Inflated", ["cm_3x", "cm_3x"], True),
    ]
    for aname, pkinds, infl in attacks:
        rows = []
        for di, dev in enumerate(BASE):
            xt, yt = te[dev]; others = [o for o in BASE if o != dev]
            for rep in REPS:
                base = [dr[(o, rep)] for o in others] + [dn[(o, rep)] for o in others]
                pds = [make_poison(dev, rep, pk, inflate=infl, seed_off=di*10000 + pi*3333) for pi, pk in enumerate(pkinds)]
                dblks = base + pds
                for dose in DOSES:
                    models = fit_v1_vs_v2(tb[(dev, rep, dose)], dblks)
                    loc_r = e6.eval_rmse_3axis(models["Local"][0], xt, yt)[2]
                    for m, (Wm, _) in models.items():
                        yr = e6.eval_rmse_3axis(Wm, xt, yt)[2]
                        rows.append(dict(dose=dose, method=m, rmse=yr, gain=(loc_r - yr)*1000, neg=int(yr > loc_r)))
        df = pd.DataFrame(rows)
        print(f"\n--- {aname} ---")
        print(f"{'Method':<18s} | {'d0 Gain (RMSE)':>18s} | {'d5 Gain':>8s} | {'d10 Gain':>8s} | {'d25 Gain':>8s} | {'ALL Neg%':>8s}")
        for m in ["FedAvg", "v0.1 2Grp(Avg)", "v0.1 2GrpSum", "v0.2 AdaptRobSum"]:
            s = df[df["method"] == m]
            s0, s5, s10, s25 = s[s.dose==0], s[s.dose==5], s[s.dose==10], s[s.dose==25]
            print(f"{m:<18s} | {s0.gain.mean():+6.2f}m ({s0.rmse.mean():.4f}) | {s5.gain.mean():+7.2f}m | {s10.gain.mean():+7.2f}m | {s25.gain.mean():+7.2f}m | {s.neg.mean()*100:7.1f}%")
    print(f"[Retest 2 finished in {time.time()-t0:.1f}s]", flush=True)


def retest_3(dll):
    t0 = time.time()
    print("\n" + "=" * 96)
    print("RETEST 3 (v0.1 vs v0.2): Closed-Loop Colored Noise (rho = 0.0 -> 0.95)")
    print("=" * 96, flush=True)
    CSTD = 0.018
    st_clean = np.array([0., 0., 0., 0., 1.])
    te_clean = {dev: design(np.stack([e6.sim_flight(dll, e6.cfg10(CONFIG[dev]), st_clean, t, 830000 + di*1000 + ti*20 + k)
                                      for ti, t in enumerate(TASKS) for k in range(3)]))
                for di, dev in enumerate(BASE)}

    for rho in [0.0, 0.6, 0.85, 0.95]:
        st_c = np.array([rho, CSTD, 0., 0., 1.])
        dr, dn = {}, {}
        for di, dev in enumerate(BASE):
            c = e6.cfg10(CONFIG[dev])
            dr[dev] = build_node_block_v2(np.stack([e6.sim_flight(dll, c, st_c, t, 840000 + int(rho*100)*500 + di*100 + ti*10 + k) for ti, t in enumerate(TASKS) for k in range(2)]), need_iv=False)
            dn[dev] = build_node_block_v2(np.stack([e6.sim_flight(dll, c, st_c, t, 850000 + int(rho*100)*500 + di*100 + ti*10 + k) for ti, t in enumerate(["hover", "roll", "pitch", "no_yaw"]) for k in range(3)]), need_iv=False)
        rows = []
        yaw_lags = []
        for di, dev in enumerate(BASE):
            c = e6.cfg10(CONFIG[dev]); xt, yt = te_clean[dev]
            others = [o for o in BASE if o != dev]
            dblks = [dr[o] for o in others] + [dn[o] for o in others]
            for dose in [0, 10, 25]:
                bt = build_node_block_v2(np.stack([e6.sim_flight(dll, c, st_c, t, 860000 + int(rho*100)*500 + di*100 + dose*10 + ti*2 + k, dose_yaw=dose) for ti, t in enumerate(TASKS) for k in range(2)]), need_iv=True)
                yaw_lags.append(bt["lags_v2"][2])
                models = fit_v1_vs_v2(bt, dblks)
                loc_r = e6.eval_rmse_3axis(models["Local"][0], xt, yt)[2]
                for m, (Wm, _) in models.items():
                    yr = e6.eval_rmse_3axis(Wm, xt, yt)[2]
                    rows.append(dict(dose=dose, method=m, rmse=yr, gain=(loc_r - yr)*1000, neg=int(yr > loc_r)))
        df = pd.DataFrame(rows)
        print(f"\n[Colored Noise rho = {rho:.2f} | v0.2 auto-selected yaw lag = {sorted(set(yaw_lags))}]")
        print(f"{'Method':<18s} | {'d0 Gain (RMSE)':>18s} | {'d10 Gain':>9s} | {'d25 Gain':>9s} | {'Neg%':>6s}")
        for m in ["FedAvg", "v0.1 2Grp(Avg)", "v0.1 2GrpSum", "v0.2 AdaptRobSum"]:
            s = df[df["method"] == m]
            s0, s10, s25 = s[s.dose==0], s[s.dose==10], s[s.dose==25]
            print(f"{m:<18s} | {s0.gain.mean():+6.2f}m ({s0.rmse.mean():.4f}) | {s10.gain.mean():+8.2f}m | {s25.gain.mean():+8.2f}m | {s.neg.mean()*100:5.1f}%")
    print(f"[Retest 3 finished in {time.time()-t0:.1f}s]", flush=True)


def retest_4(dll):
    t0 = time.time()
    print("\n" + "=" * 96)
    print("RETEST 4 (v0.1 vs v0.2): 2.5x Aggressive Nonlinearity + Turbulent Wind (6 +/- 3 m/s)")
    print("=" * 96, flush=True)
    st_calm = np.array([0., 0., 0., 0., 1.])
    st_wind = np.array([0., 0., 6., 3., 1.])

    dr, dn, bt0, bt25 = {}, {}, {}, {}
    for di, dev in enumerate(BASE):
        c = e6.cfg10(CONFIG[dev])
        dr[dev] = build_node_block_v2(np.stack([e6.sim_flight(dll, c, st_calm, t, 900000 + di*1000 + ti*20 + k) for ti, t in enumerate(TASKS) for k in range(2)]), need_iv=False)
        dn[dev] = build_node_block_v2(np.stack([e6.sim_flight(dll, c, st_calm, t, 905000 + di*1000 + ti*20 + k) for ti, t in enumerate(["hover", "roll", "pitch", "no_yaw"]) for k in range(3)]), need_iv=False)
        bt0[dev] = build_node_block_v2(np.stack([e6.sim_flight(dll, c, st_calm, t, 910000 + di*1000 + ti*20 + k, dose_yaw=0) for ti, t in enumerate(TASKS) for k in range(2)]), need_iv=True)
        bt25[dev] = build_node_block_v2(np.stack([e6.sim_flight(dll, c, st_calm, t, 915000 + di*1000 + ti*20 + k, dose_yaw=25) for ti, t in enumerate(TASKS) for k in range(2)]), need_iv=True)

    envs = [
        ("Env A: Calm 1.0x (Reference)", st_calm, 1.0),
        ("Env B: Turbulent Wind (6 +/- 3 m/s), 1.0x", st_wind, 1.0),
        ("Env C: Aggressive 2.5x Nonlinear + Wind (6 +/- 3 m/s)", st_wind, 2.5),
    ]
    for ename, st_env, amp in envs:
        rows_fd = []
        for di, dev in enumerate(BASE):
            c = e6.cfg10(CONFIG[dev])
            norm_list = [tuple(z[0] for z in design(e6.sim_flight(dll, c, st_env, t, 920000 + di*1000 + ti*20 + k, amp_scale=amp)[None]))
                         for ti, t in enumerate(TASKS) for k in range(5)]
            fdict = {
                fn: [tuple(z[0] for z in design(e6.sim_flight(dll, c, st_env, t, 930000 + di*10000 + ft*1000 + ti*20 + k, amp_scale=amp, fault_type=ft, fault_frame=FAULT_FRAME, fault_mag=fm)[None]))
                     for ti, t in enumerate(TASKS) for k in range(3)]
                for fn, ft, fm in [("motor1_loe15", 1, 0.15), ("yawpair_loe10", 2, 0.10), ("yaw_bias006", 3, 0.06)]
            }
            others = [o for o in BASE if o != dev]
            dblks = [dr[o] for o in others] + [dn[o] for o in others]
            for dtag, bt in [("d0", bt0[dev]), ("d25", bt25[dev])]:
                models = fit_v1_vs_v2(bt, dblks)
                for tag, mkey, v2d in [
                    ("FedAvg (v0.1 det)", "FedAvg", False),
                    ("v0.1 2GrpSum", "v0.1 2GrpSum", False),
                    ("FedAvg + v0.2 GLRT", "FedAvg", True),
                    ("v0.2 FULL (GLRT)", "v0.2 AdaptRobSum", True),
                ]:
                    Wm, Sm = models[mkey]
                    for mode in ["yaw", "3axis"]:
                        r = eval_fault_v1_or_v2(Wm, Sm, bt["x"], bt["y"], norm_list, fdict, mode=mode, use_v2_detector=v2d)
                        r.update(dose=dtag, method=tag, mode=mode)
                        rows_fd.append(r)
        df_f = pd.DataFrame(rows_fd)
        print(f"\n--- {ename} ---")
        print(f"{'Method':<20s} | {'Yaw FAR_tr(d0/d25)':>18s} | {'Yaw T2s/AUC':>13s} | {'3Ax FAR_tr(d0/d25)':>18s} | {'3Ax T2s/AUC':>13s}")
        for m in ["FedAvg (v0.1 det)", "v0.1 2GrpSum", "FedAvg + v0.2 GLRT", "v0.2 FULL (GLRT)"]:
            fy0 = df_f[(df_f["method"]==m) & (df_f["mode"]=="yaw") & (df_f["dose"]=="d0")]
            fy25 = df_f[(df_f["method"]==m) & (df_f["mode"]=="yaw") & (df_f["dose"]=="d25")]
            fya = df_f[(df_f["method"]==m) & (df_f["mode"]=="yaw")]
            f30 = df_f[(df_f["method"]==m) & (df_f["mode"]=="3axis") & (df_f["dose"]=="d0")]
            f325 = df_f[(df_f["method"]==m) & (df_f["mode"]=="3axis") & (df_f["dose"]=="d25")]
            f3a = df_f[(df_f["method"]==m) & (df_f["mode"]=="3axis")]
            print(f"{m:<20s} | {fy0.far_tr.mean():7.1f}% / {fy25.far_tr.mean():6.1f}% | "
                  f"{fya.t2s.mean():5.1f}% / {fya.auc.mean():.3f} | "
                  f"{f30.far_tr.mean():7.1f}% / {f325.far_tr.mean():6.1f}% | "
                  f"{f3a.t2s.mean():5.1f}% / {f3a.auc.mean():.3f}")
    print(f"[Retest 4 finished in {time.time()-t0:.1f}s]", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="all", choices=["1", "2", "3", "4", "all"])
    args = ap.parse_args()
    dll = e6.compile_stress_dll(force=False)
    with threadpool_limits(limits=1):
        if args.test in ("1", "all"): retest_1(dll)
        if args.test in ("2", "all"): retest_2(dll)
        if args.test in ("3", "all"): retest_3(dll)
        if args.test in ("4", "all"): retest_4(dll)


if __name__ == "__main__":
    main()
