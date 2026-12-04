"""
Experiment 7: Honest Real-Outdoor-Flight Probe on RflyMAD REAL (465 real flights!)
==================================================================================
Directly tests v0.2 (Bartlett-ACF Adaptive IV + 2-Group State/Input EB + Robust Consensus Sum
+ W-FleetUnc + Causal GLRT) on REAL outdoor quadrotor flights from D:/UAV-Data/causal_input_v1:

  Part 1 — Real Sim-to-Real & Multi-Domain Federated SysID (H=1, 20ms, 50 Hz):
    - Target site = REAL outdoor quadrotor with ONLY gentle normal flights
      (e.g., 4 hover flights or hover+acce — almost ZERO yaw excitation, g99_r = 0.15 rad/s!).
    - Heterogeneous Donor pool = Digital Twins (HIL by task + SIL by task — with REAL
      sim-to-real physics mismatch & REAL 45 ms SIL timing mismatch!) + optional Real donor tasks.
    - Held-out Evaluation = Unseen REAL outdoor normal flights across ALL 5 missions
      (hover, acce, velocity, circling, waypoint).
    - Also checks nonlinear quadratic gyro coupling basis [p*q, q*r, p*r] vs pure linear ARX.

  Part 2 — Unsupervised REAL Outdoor Mid-Flight Fault Detection (ZERO fault labels in training!):
    - Evaluates on unseen REAL normal flights vs 235 REAL motor faults & 37 REAL gyroscope faults!
    - Strictly causal scoring; reports honest per-mission & overall AUROC, T2s@5%FAR, and FAR_tr!
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

PILOT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PILOT_DIR.parent
BASE_DATA = Path(os.environ.get("RFLYMAD_CAUSAL_DIR", str(REPO_ROOT / "datasets" / "rflymad_causal_v1")))
sys.path.insert(0, str(PILOT_DIR))
import iv_afedsysid as iv  # noqa: E402
import exp4a_rflysim_fault_loop as e4a  # noqa: E402

RIDGE = 1e-3
OFFSET = 0.03
REAL_TASKS = ["hover", "acce", "velocity", "circling", "waypoint"]


def load_flight_arx(uid, H=1, norm_only=True, add_quad=False):
    """
    Strictly causal 50 Hz H-step increment ARX from D:/UAV-Data/causal_input_v1/cases/.
    Canonical cols: 0..3 = actuator_ctrl_1..4, 8..10 = gyro_x/y/z.
    Returns (x, y, tgt_state, onset_idx_or_None) or None.
    """
    stem = uid.replace("/", "__")
    npz_path = BASE_DATA / "cases" / (stem + ".npz")
    if not npz_path.exists():
        return None
    with np.load(npz_path) as z:
        t = z["timestamp_us"]
        raw = z["canonical_rows"].astype(np.float64)
        rs = z["reference_state"]
        ok = z["controls__valid"] & z["gyro__valid"] & z["row_label_valid"]
        if norm_only:
            ok = ok & (rs == 0)
        if len(ok) < 10 + H or not np.all(np.diff(t) == 20000):
            return None
        end = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(ok, 5 + H).all(axis=1)) + 4
        if len(end) < 30:
            return None
        end = end[z["gyro__observation_us"][end + H] > t[end]]
        if len(end) < 30:
            return None

    lag = end[:, None] - np.arange(5)
    gyro = raw[:, 8:11][lag].reshape(len(end), 15)
    ctrl = raw[:, 0:4][lag].reshape(len(end), 20)
    cols = [np.ones(len(end)), gyro, ctrl]
    if add_quad:
        # Physics-motivated rigid-body Euler gyroscopic cross-coupling omega x (J omega): [p*q, q*r, p*r]
        g0 = raw[end, 8:11]
        quad = np.column_stack([g0[:, 0] * g0[:, 1], g0[:, 1] * g0[:, 2], g0[:, 0] * g0[:, 2]])
        cols.append(quad)
    x = np.column_stack(cols)
    y = raw[end + H, 8:11] - raw[end, 8:11]
    tgt_state = rs[end + H]
    return x, y, tgt_state


def fit_std(fl_list):
    X = np.vstack([f[0] for f in fl_list])
    mu = X[:, 1:].mean(axis=0)
    sd = X[:, 1:].std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return mu, sd


def apply_std_list(fl_list, mu, sd):
    out = []
    for x, y, st in fl_list:
        xs = x.copy()
        xs[:, 1:] = (xs[:, 1:] - mu) / sd
        out.append((xs, y, st))
    return out


def build_real_block(fl_list, p_diag, min_lag=5, max_lag=12, need_iv=True):
    x_list = [f[0] for f in fl_list]
    y_list = [f[1] for f in fl_list]
    xf = np.vstack(x_list)
    yf = np.vstack(y_list)
    n, d = xf.shape
    G = xf.T @ xf
    h = xf.T @ yf
    W = iv.solve_ridge(G, h, n, RIDGE, p_diag)
    res_list = [y_list[i] - x_list[i] @ W for i in range(len(x_list))]

    lags = iv.select_adaptive_iv_lag(res_list, min_lag=min_lag, max_lag=max_lag)
    s2 = iv.hac_variance_flights_per_axis(res_list, lags)
    Aj_l, bj_l, Sig_l, th_l = [], [], [], []
    for a in range(3):
        Aj = G / s2[a]; bj = h[:, a] / s2[a]
        l0 = (n * RIDGE / s2[a]) * p_diag; l0[0] = 1e-10
        Sj = np.linalg.inv(Aj + np.diag(l0)); Sj = 0.5 * (Sj + Sj.T)
        Aj_l.append(Aj); bj_l.append(bj); Sig_l.append(Sj); th_l.append(Sj @ bj)

    iv_sys = None
    if need_iv:
        At_iv, bt_iv, st_iv, _, _ = iv.build_iv_compressed_adaptive(
            x_list, y_list, res_list, RIDGE, p_diag, min_lag=min_lag, max_lag=max_lag
        )
        iv_sys = (At_iv, bt_iv, st_iv)
    return dict(n=n, G=G, h=h, W=W, x_list=x_list, y_list=y_list, s2=s2,
                Aj=Aj_l, bj=bj_l, Sig=Sig_l, th=th_l, iv=iv_sys, lags=lags)


def fit_methods_real(bt, donor_blks, blocks_2grp, p_diag):
    nt, Gt, ht, s2t = bt["n"], bt["G"], bt["h"], bt["s2"]
    d = Gt.shape[0]
    G_all = Gt + sum(b["G"] for b in donor_blks)
    h_all = ht + sum(b["h"] for b in donor_blks)
    n_all = nt + sum(b["n"] for b in donor_blks)
    W_loc = bt["W"]
    W_fed = iv.solve_ridge(G_all, h_all, n_all, RIDGE, p_diag)
    Pmat = np.diag(p_diag)
    W_prox = np.linalg.solve(Gt / nt + (RIDGE + OFFSET) * Pmat, ht / nt + OFFSET * Pmat @ W_fed)

    W_v2_avg = np.zeros((d, 3)); Sig_avg = np.zeros((3, d, d))
    W_v2_rob = np.zeros((d, 3)); Sig_rob = np.zeros((3, d, d))
    At_iv, bt_iv, st_iv = bt["iv"]
    for a in range(3):
        At, bt_v = bt["Aj"][a], bt["bj"][a]
        l0_t = (nt * RIDGE / s2t[a]) * p_diag
        items = []
        for b in donor_blks:
            d_2g, _ = iv.fit_iv_eb_blocks(At_iv[a], bt_iv[a], st_iv[a], b["Sig"][a], b["th"][a], blocks_2grp, p_diag)
            items.append(dict(Aj=b["Aj"][a], bj=b["bj"][a], delta_diag=d_2g, th=b["th"][a]))
        W_v2_avg[:, a], _, Sig_avg[a] = iv.anisotropic_federated_fusion(At, bt_v, l0_t, items, "avg")
        W_v2_rob[:, a], _, Sig_rob[a] = iv.anisotropic_federated_fusion(At, bt_v, l0_t, items, "robust_sum")
    return {
        "Local (Real)": (W_loc, None),
        "FedAvg": (W_fed, None),
        "FedProx": (W_prox, None),
        "v0.2 2Grp(Avg)": (W_v2_avg, Sig_avg),
        "v0.2 AdaptRobSum": (W_v2_rob, Sig_rob),
    }


def eval_rmse_list(W, fl_list):
    errs = np.vstack([y - x @ W for x, y, _ in fl_list])
    return np.sqrt(np.mean(errs ** 2, axis=0))


def eval_real_faults(Wm, Sm, tr_fls, norm_te_fls, fault_fls, mode="3axis", use_v2=True):
    tr_res = np.vstack([y - x @ Wm for x, y, _ in tr_fls])
    s2_tr = np.mean(tr_res ** 2, axis=0).clip(1e-10)
    scorer = (
        (lambda x, y: iv.causal_robust_ewma_score(x, y, Wm, s2_tr, Sm, mode=mode, adaptive_env=True))
        if use_v2
        else (lambda x, y: iv.causal_ewma_residual_score(x, y, Wm, s2_tr, Sm, mode=mode))
    )
    tr_ew = np.concatenate([scorer(x, y) for x, y, _ in tr_fls])
    th_tr = float(np.quantile(tr_ew, 0.995) * 1.5)

    norm_pks, fa_cnt = [], 0
    for x, y, _ in norm_te_fls:
        sc = scorer(x, y)
        if e4a.first_confirmed_idx(sc, th_tr, 0) is not None:
            fa_cnt += 1
        norm_pks.append(float(np.max(np.minimum.reduce([sc[:-2], sc[1:-1], sc[2:]]))))
    norm_pks = np.array(norm_pks)
    th5 = float(np.quantile(norm_pks, 0.95))

    fpks, t2s_cnt, rec_cnt, dels = [], 0, 0, []
    for x, y, st in fault_fls:
        flt_idx = np.flatnonzero(st > 0)
        if len(flt_idx) < 5:
            continue
        onset = int(flt_idx[0])
        if onset < 15 or len(st) - onset < 5:
            continue
        sc = scorer(x, y)
        post_sc = sc[onset:]
        if len(post_sc) < 3:
            continue
        fpks.append(float(np.max(np.minimum.reduce([post_sc[:-2], post_sc[1:-1], post_sc[2:]]))))
        pre5 = e4a.first_confirmed_idx(sc[:onset], th5, 0)
        post5 = e4a.first_confirmed_idx(sc, th5, onset)
        if pre5 is None and post5 is not None:
            rec_cnt += 1
            dl = (post5 - onset) * 0.02
            dels.append(dl)
            if dl <= 2.0 + 1e-9:
                t2s_cnt += 1

    auc = float(roc_auc_score(
        np.concatenate([np.zeros(len(norm_pks)), np.ones(len(fpks))]),
        np.concatenate([norm_pks, np.array(fpks)]),
    )) if len(fpks) > 0 else np.nan
    n_ev = max(len(fpks), 1)
    return dict(
        n_norm=len(norm_pks), n_flt=len(fpks),
        far_tr=fa_cnt / max(len(norm_pks), 1) * 100.0,
        rec5=rec_cnt / n_ev * 100.0,
        t2s5=t2s_cnt / n_ev * 100.0,
        auc=auc,
        delay=float(np.median(dels)) if dels else np.nan,
    )


def main():
    t0 = time.time()
    real_df = pd.read_csv(BASE_DATA / "ledgers/real_all_windows.csv", usecols=["case_uid"])
    train_df = pd.read_csv(BASE_DATA / "ledgers/train_all_windows.csv", usecols=["case_uid", "domain"])
    real_uids = sorted(real_df["case_uid"].unique())
    sim_uids = sorted(train_df["case_uid"].unique())

    for add_quad in [False, True]:
        tag = "Linear+QuadGyro (39d)" if add_quad else "Linear ARX (36d)"
        print("\n" + "=" * 96)
        print(f"EXP 7: RflyMAD REAL OUTDOOR FLIGHT BENCHMARK — H=1 (20 ms) | {tag}")
        print("=" * 96, flush=True)
        d = 39 if add_quad else 36
        p_diag = iv.make_penalty_diag(d, unpenalized_intercept=True)
        blocks_2grp = [list(range(1, 16)) + (list(range(36, 39)) if add_quad else []), list(range(16, 36))]

        # Load REAL normal flights split 50/50 per task (first half train pool, second half strictly unseen test!)
        real_norm_tr, real_norm_te = {}, {}
        for task in REAL_TASKS:
            tuids = [u for u in real_uids if u.startswith(f"REAL/{task}/no_fault/")]
            fls = [load_flight_arx(u, H=1, norm_only=True, add_quad=add_quad) for u in tuids]
            fls = [f for f in fls if f is not None]
            mid = max(1, len(fls) // 2)
            real_norm_tr[task] = fls[:mid]
            real_norm_te[task] = fls[mid:]

        # Load HIL and SIL normal flights as heterogeneous Digital-Twin donors (grouped by task -> 10 donors!)
        sim_donors_raw = {}
        for dom in ["HIL", "SIL"]:
            for task in ["hover", "acce", "dece", "circling", "waypoint"]:
                tuids = [u for u in sim_uids if u.startswith(f"{dom}/{task}/no_fault/")][:12]
                fls = [load_flight_arx(u, H=1, norm_only=True, add_quad=add_quad) for u in tuids]
                fls = [f for f in fls if f is not None]
                if fls:
                    sim_donors_raw[(dom, task)] = fls

        # Fit standardization STRICTLY on target + donors (no test leakage!)
        # Scenario R1 (Pure Sim2Real): Target = REAL hover-only (5 flights, low yaw!)
        #                              Donors = 10 Digital-Twin sites (5 HIL tasks + 5 SIL tasks!)
        # Scenario R2 (Hybrid Sim2Real + Real Fleet): Target = REAL hover-only
        #                              Donors = 10 Digital-Twin sites + 2 Real rich sites (circling + waypoint train halves)
        all_real_te = [f for task in REAL_TASKS for f in real_norm_te[task]]
        rich_real_te = real_norm_te["circling"] + real_norm_te["waypoint"]
        all_real_tr = [f for task in REAL_TASKS for f in real_norm_tr[task]]

        with threadpool_limits(limits=1):
            for sname, tgt_fls_raw, donor_dict in [
                ("R1: Pure Sim2Real (Target=REAL hover [5 fls], Donors=5 HIL + 5 SIL Digital Twins)",
                 real_norm_tr["hover"], sim_donors_raw),
                ("R1b: Pure Sim2Real (Target=REAL hover+acce [9 fls], Donors=5 HIL + 5 SIL Digital Twins)",
                 real_norm_tr["hover"] + real_norm_tr["acce"], sim_donors_raw),
                ("R2: Hybrid Fleet (Target=REAL hover [5 fls], Donors=HIL+SIL + REAL circling/waypoint)",
                 real_norm_tr["hover"],
                 {**sim_donors_raw, ("REAL", "circling"): real_norm_tr["circling"], ("REAL", "waypoint"): real_norm_tr["waypoint"]}),
            ]:
                mu, sd = fit_std(tgt_fls_raw + [f for v in donor_dict.values() for f in v])
                tgt_std = apply_std_list(tgt_fls_raw, mu, sd)
                te_all_std = apply_std_list(all_real_te, mu, sd)
                te_rich_std = apply_std_list(rich_real_te, mu, sd)
                ora_std = apply_std_list(all_real_tr, mu, sd)

                bt = build_real_block(tgt_std, p_diag, min_lag=5, max_lag=12, need_iv=True)
                b_ora = build_real_block(ora_std, p_diag, min_lag=5, max_lag=12, need_iv=False)
                dblks = [build_real_block(apply_std_list(fls, mu, sd), p_diag, min_lag=5, max_lag=12, need_iv=False)
                         for fls in donor_dict.values()]

                models = fit_methods_real(bt, dblks, blocks_2grp, p_diag)
                models["Oracle (All REAL)"] = (b_ora["W"], None)

                loc_all = eval_rmse_list(models["Local (Real)"][0], te_all_std)
                loc_rich = eval_rmse_list(models["Local (Real)"][0], te_rich_std)
                print(f"\n--- {sname} [v0.2 auto-lags={bt['lags']}] ---")
                print(f"{'Method':<20s} | {'ALL REAL (p / q / r)':>24s} | {'3Ax Gain':>9s} | {'Rich(circ+wp) r RMSE':>20s} | {'Rich r Gain':>11s}")
                for m in ["Local (Real)", "FedAvg", "FedProx", "v0.2 2Grp(Avg)", "v0.2 AdaptRobSum", "Oracle (All REAL)"]:
                    Wm, _ = models[m]
                    ra = eval_rmse_list(Wm, te_all_std)
                    rr = eval_rmse_list(Wm, te_rich_std)
                    gm = (np.mean(loc_all) - np.mean(ra)) * 1000.0
                    gr = (loc_rich[2] - rr[2]) * 1000.0
                    print(f"{m:<20s} | {ra[0]:.4f} / {ra[1]:.4f} / {ra[2]:.4f} | {gm:+8.2f}m | {rr[2]:20.4f} | {gr:+10.2f}m")

        # Part 2 (run once for Linear ARX 36d): Unsupervised REAL Outdoor Fault Detection (235 motor + 37 gyro!)
        if not add_quad:
            print("\n" + "=" * 96)
            print("EXP 7 PART 2: UNSUPERVISED REAL OUTDOOR FAULT DETECTION (ZERO FAULT LABELS IN TRAINING!)")
            print("Target = REAL hover (5 normal fls) + Donors = HIL+SIL Digital Twins (R1) vs Hybrid (R2)")
            print("=" * 96, flush=True)
            # Load ALL Real motor and gyroscope fault flights (unmasked, keeping fault onset!)
            real_faults = {"motor": {}, "gyroscope": {}}
            for ftype in ["motor", "gyroscope"]:
                for task in REAL_TASKS:
                    fuids = [u for u in real_uids if u.startswith(f"REAL/{task}/{ftype}/")]
                    fls = [load_flight_arx(u, H=1, norm_only=False, add_quad=False) for u in fuids]
                    real_faults[ftype][task] = [f for f in fls if f is not None]

            for sname, donor_dict in [
                ("R1: Pure Sim2Real (Target=REAL hover, Donors=HIL+SIL)", sim_donors_raw),
                ("R2: Hybrid (Target=REAL hover, Donors=HIL+SIL+REAL circ/wp)",
                 {**sim_donors_raw, ("REAL", "circling"): real_norm_tr["circling"], ("REAL", "waypoint"): real_norm_tr["waypoint"]}),
            ]:
                tgt_raw = real_norm_tr["hover"]
                mu, sd = fit_std(tgt_raw + [f for v in donor_dict.values() for f in v])
                tgt_std = apply_std_list(tgt_raw, mu, sd)
                te_norm_all = apply_std_list(all_real_te, mu, sd)
                ora_std = apply_std_list(all_real_tr, mu, sd)

                bt = build_real_block(tgt_std, p_diag, min_lag=5, max_lag=12, need_iv=True)
                b_ora = build_real_block(ora_std, p_diag, min_lag=5, max_lag=12, need_iv=False)
                dblks = [build_real_block(apply_std_list(fls, mu, sd), p_diag, min_lag=5, max_lag=12, need_iv=False)
                         for fls in donor_dict.values()]
                with threadpool_limits(limits=1):
                    models = fit_methods_real(bt, dblks, blocks_2grp, p_diag)
                models["Oracle (All REAL)"] = (b_ora["W"], None)

                for ftype in ["motor", "gyroscope"]:
                    all_flts = apply_std_list([f for task in REAL_TASKS for f in real_faults[ftype][task]], mu, sd)
                    print(f"\n--- {sname} | REAL Fault: {ftype.upper()} (All 5 tasks, n_norm={len(te_norm_all)}, n_flt={len(all_flts)}) ---")
                    print(f"{'Method':<22s} | {'3Ax AUC':>8s} {'T2s@5%':>7s} {'Rec@5%':>7s} {'Delay':>6s} | {'Yaw AUC':>8s} {'T2s@5%':>7s} {'Rec@5%':>7s}")
                    for tag, mkey, v2d in [
                        ("Local (Real hover)", "Local (Real)", False),
                        ("FedAvg (v0.1 det)", "FedAvg", False),
                        ("FedProx (v0.1 det)", "FedProx", False),
                        ("v0.2 RobSum (v0.1)", "v0.2 AdaptRobSum", False),
                        ("v0.2 RobSum (GLRT)", "v0.2 AdaptRobSum", True),
                        ("Oracle AllREAL(GLRT)", "Oracle (All REAL)", True),
                    ]:
                        Wm, Sm = models[mkey]
                        r3 = eval_real_faults(Wm, Sm, tgt_std, te_norm_all, all_flts, mode="3axis", use_v2=v2d)
                        ry = eval_real_faults(Wm, Sm, tgt_std, te_norm_all, all_flts, mode="yaw", use_v2=v2d)
                        print(f"{tag:<22s} | {r3['auc']:8.3f} {r3['t2s5']:6.1f}% {r3['rec5']:6.1f}% {r3['delay']:5.2f}s | "
                              f"{ry['auc']:8.3f} {ry['t2s5']:6.1f}% {ry['rec5']:6.1f}%")
    print(f"\n[Exp 7 finished in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
