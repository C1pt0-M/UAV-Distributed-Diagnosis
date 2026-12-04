"""
Experiment 9: Unmodified v0.2 Out-of-the-Box Generalization on CMU ALFA (IJRR 2021)
==================================================================================
46 labeled REAL outdoor autonomous fixed-wing UAV flights (Carbon-Z T-28 + Pixhawk ArduPlane)
across 5 flight days (2018-07-18, 07-30, 09-11, 10-05, 10-18):
  - 10 pure no_failure flights
  - 36 real physical mid-flight failures with exact ground-truth onset timestamps:
      * 23 Engine failures (complete mid-flight power cutoff)
      *  8 Aileron failures (left / right / both stuck)
      *  3 Rudder failures (stuck left / right, + 1 combined rudder+aileron)
      *  2 Elevator failures (stuck)

ZERO modifications to iv_afedsysid.py (exact same v0.2 code as RflySim & NeuroBEM)!
Exact same 2-Group State A vs Input B physical ARX structure at 20 Hz (strictly causal ZOH alignment):
  - 5 physical states : [roll, pitch, yaw_rate, airspeed, vel_z]
  - 5 physical inputs : [roll_cmd, pitch_cmd, yaw_err, airspeed_cmd, des_z]
  - Horizon H = 2 (100 ms) & H = 4 (200 ms), 5 lags (250 ms) -> d = 1 + 25 + 25 = 51 dims.

Protocol (Leave-One-Flight-Day-Out, ZERO fault training data, ZERO leakage):
  - Target (Day D) : only first 15 s (300 frames) of 1 no_failure flight from Day D
  - Clean Donors   : 6-9 individual no_failure flights from the OTHER 4 flight days
  - Stress Donors  : Clean Donors + 2 unlabeled FAULTY flights (e.g. engine/aileron failure)
                     accidentally mixed into the donor pool (realistic fleet contamination!)
  - Unseen Test    : Held-out pre-fault normal flights (SysID RMSE) + ALL 36 real mid-flight
                     physical failures (strictly causal online detection: AUROC, T2s, T5s, Delay!)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

PILOT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PILOT_DIR.parent
DEFAULT_ALFA_DIR = REPO_ROOT / "datasets" / "alfa" / "processed"
sys.path.insert(0, str(PILOT_DIR))
import iv_afedsysid as iv  # noqa: E402
import exp4a_rflysim_fault_loop as e4a  # noqa: E402

RIDGE = 1e-3
OFFSET = 0.03
DT = 0.05  # 20 Hz


def wrap_angle(rad):
    return (rad + np.pi) % (2.0 * np.pi) - np.pi


def causal_zoh(ts, vals, grid):
    """Strictly causal zero-order hold: grid[k] ONLY reads ts <= grid[k]."""
    idx = np.searchsorted(ts, grid, side="right") - 1
    idx = np.clip(idx, 0, len(ts) - 1)
    return vals[idx]


def load_alfa_flight(fdir: Path):
    """Load one ALFA flight onto a strictly causal 20 Hz grid."""
    name = fdir.name
    if "no_ground_truth" in name:
        return None
    day = name.split("_")[1][:10]

    def rd(suf, cols):
        df = pd.read_csv(fdir / f"{name}-{suf}", usecols=["%time"] + cols)
        t = df["%time"].to_numpy(dtype=np.float64) / 1e9
        v = df[cols].to_numpy(dtype=np.float64)
        return t, v

    tr, vr = rd("mavros-nav_info-roll.csv", ["field.commanded", "field.measured"])
    tp, vp = rd("mavros-nav_info-pitch.csv", ["field.commanded", "field.measured"])
    ty, vy = rd("mavros-nav_info-yaw.csv", ["field.commanded", "field.measured"])
    tv, vv = rd("mavros-nav_info-velocity.csv", ["field.des_x", "field.des_y", "field.des_z", "field.meas_x", "field.meas_y", "field.meas_z"])
    ti, vi = rd("mavros-imu-data_raw.csv", ["field.linear_acceleration.x", "field.angular_velocity.x", "field.angular_velocity.y", "field.angular_velocity.z"])

    t_start = max(tr[0], tp[0], ty[0], tv[0], ti[0])
    t_end = min(tr[-1], tp[-1], ty[-1], tv[-1], ti[-1])
    if t_end - t_start < 15.0:
        return None
    grid = np.arange(t_start, t_end, DT)

    r_cmd, r_meas = causal_zoh(tr, vr[:, 0], grid), causal_zoh(tr, vr[:, 1], grid)
    p_cmd, p_meas = causal_zoh(tp, vp[:, 0], grid), causal_zoh(tp, vp[:, 1], grid)
    y_cmd, y_meas = causal_zoh(ty, vy[:, 0], grid), causal_zoh(ty, vy[:, 1], grid)
    vx_m, vy_m, vz_meas = causal_zoh(tv, vv[:, 3], grid), causal_zoh(tv, vv[:, 4], grid), causal_zoh(tv, vv[:, 5], grid)
    hspd = np.sqrt(vx_m ** 2 + vy_m ** 2)
    imu_ax = causal_zoh(ti, vi[:, 0], grid)
    imu_p = causal_zoh(ti, vi[:, 1], grid)
    imu_q = causal_zoh(ti, vi[:, 2], grid)

    # Convert degrees to radians if needed
    if np.max(np.abs(y_meas)) > 6.5:
        r_cmd, r_meas = np.radians(r_cmd), np.radians(r_meas)
        p_cmd, p_meas = np.radians(p_cmd), np.radians(p_meas)
        y_cmd, y_meas = np.radians(y_cmd), np.radians(y_meas)

    # Causal wrapped yaw rate [rad/s] and wrapped yaw tracking error [rad]
    dy = np.zeros_like(y_meas)
    dy[1:] = wrap_angle(y_meas[1:] - y_meas[:-1]) / DT
    y_err = wrap_angle(y_cmd - y_meas)

    # Pure PRE-INJECTION autopilot navigation commands (NOT post-fault overridden rc_out PWM!)
    # 6 always-live physical states & 3 always-live pre-injection navigation commands
    states = np.column_stack([r_meas, p_meas, dy, hspd, vz_meas, imu_ax])  # (T, 6)
    cmds = np.column_stack([r_cmd, p_cmd, y_err])                           # (T, 3)

    # Fault ground truth
    fs_files = sorted(fdir.glob("*-failure_status-*.csv"))
    onset_time = None
    for ff in fs_files:
        fdf = pd.read_csv(ff)
        hit = fdf[fdf["field.data"] > 0]
        if len(hit) > 0:
            t_hit = float(hit["%time"].iloc[0]) / 1e9
            onset_time = t_hit if onset_time is None else min(onset_time, t_hit)

    onset_idx = None
    if onset_time is not None:
        onset_idx = int(np.searchsorted(grid, onset_time, side="left"))

    # Categorize fault cleanly
    if "no_failure" in name:
        cat = "normal"
    elif "engine" in name:
        cat = "engine"
    elif "elevator" in name:
        cat = "elevator"
    elif "rudder" in name:
        cat = "rudder"
    elif "aileron" in name:
        cat = "aileron"
    else:
        cat = "other"

    return dict(name=name, day=day, cat=cat, grid=grid, states=states, cmds=cmds, onset_idx=onset_idx)


def build_arx(fl, H=2, start_idx=0, end_idx=None):
    """Build 46-dim causal ARX (State A: 30d, Input B: 15d) predicting H-step state increments."""
    st = fl["states"][start_idx:end_idx]
    cm = fl["cmds"][start_idx:end_idx]
    N = len(st)
    if N < 15 + H:
        return None
    end = np.arange(4, N - H)
    lag = end[:, None] - np.arange(5)
    s_lag = st[lag].reshape(len(end), 30)
    c_lag = cm[lag].reshape(len(end), 15)
    x = np.column_stack([np.ones(len(end)), s_lag, c_lag])  # 46 dims
    y = st[end + H] - st[end]                               # 6 dims
    return x, y


def fit_std(xy_list):
    X = np.vstack([x for x, _ in xy_list])
    mu = X[:, 1:].mean(axis=0)
    sd = X[:, 1:].std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Y = np.vstack([y for _, y in xy_list])
    y_sd = Y.std(axis=0)
    y_sd = np.where(y_sd < 1e-6, 1.0, y_sd)
    return mu, sd, y_sd


def apply_std(x, y, mu, sd, y_sd):
    xs = x.copy()
    xs[:, 1:] = (xs[:, 1:] - mu) / sd
    ys = y / y_sd[None, :]
    return xs, ys


def build_block(
    xy_list, p_diag, min_lag=5, max_lag=12, need_iv=True,
    res_source="iv", residual_iv_lag=None, fixed_lag=None,
):
    x_list = [x for x, _ in xy_list]
    y_list = [y for _, y in xy_list]
    xf, yf = np.vstack(x_list), np.vstack(y_list)
    n, d = xf.shape
    n_out = yf.shape[1]
    G, h = xf.T @ xf, xf.T @ yf
    W = iv.solve_ridge(G, h, n, RIDGE, p_diag)
    res_ridge = [y_list[i] - x_list[i] @ W for i in range(len(x_list))]
    res_lag = int(min_lag if residual_iv_lag is None else residual_iv_lag)
    iv_diag = iv.diagnose_iv_identifiability(x_list, lag=res_lag)
    if res_source == "iv":
        res_hac, _ = iv.compute_first_stage_iv_residuals(x_list, y_list, RIDGE, p_diag, lag=res_lag)
    elif res_source == "ridge":
        res_hac = res_ridge
    else:
        raise ValueError(f"Unknown res_source: {res_source}")

    # v0.1 fixed lag
    s2_1 = iv.hac_variance_flights(res_ridge, L_nw=min_lag)
    Aj1, bj1, Sig1, th1 = [], [], [], []
    for a in range(n_out):
        Aj, bj = G / s2_1[a], h[:, a] / s2_1[a]
        l0 = (n * RIDGE / s2_1[a]) * p_diag; l0[0] = 1e-10
        Sj = np.linalg.inv(Aj + np.diag(l0)); Sj = 0.5 * (Sj + Sj.T)
        Aj1.append(Aj); bj1.append(bj); Sig1.append(Sj); th1.append(Sj @ bj)

    # v0.3.4: Optional fixed_lag vs default A1 Bartlett-ACF adaptive lag
    if fixed_lag is not None:
        lags = [int(fixed_lag)] * n_out
    else:
        lags = iv.select_adaptive_iv_lag(res_hac, min_lag=min_lag, max_lag=max_lag)
    s2_2 = iv.hac_variance_flights_per_axis(res_hac, [iv.newey_west_bandwidth(n, min_bw=L) for L in lags])
    Aj2, bj2, Sig2, th2 = [], [], [], []
    for a in range(n_out):
        Aj, bj = G / s2_2[a], h[:, a] / s2_2[a]
        l0 = (n * RIDGE / s2_2[a]) * p_diag; l0[0] = 1e-10
        Sj = np.linalg.inv(Aj + np.diag(l0)); Sj = 0.5 * (Sj + Sj.T)
        Aj2.append(Aj); bj2.append(bj); Sig2.append(Sj); th2.append(Sj @ bj)

    iv1, iv2 = None, None
    if need_iv:
        iv1 = iv.build_iv_compressed(x_list, y_list, s2_1, RIDGE, p_diag, lag=min_lag)
        At2, bt2, st2, _, _ = iv.build_iv_compressed_adaptive(
            x_list, y_list, res_hac, RIDGE, p_diag, min_lag=min_lag, max_lag=max_lag, fixed_lag=fixed_lag
        )
        iv2 = (At2, bt2, st2)
    return dict(n=n, G=G, h=h, W=W, x_list=x_list, y_list=y_list,
                s2_1=s2_1, Aj1=Aj1, bj1=bj1, Sig1=Sig1, th1=th1, iv1=iv1,
                s2_2=s2_2, Aj2=Aj2, bj2=bj2, Sig2=Sig2, th2=th2, iv2=iv2, lags=lags,
                iv_diag=iv_diag, res_lag=res_lag)


def fit_all(bt, dblks, blocks_2grp, p_diag):
    nt, Gt, ht = bt["n"], bt["G"], bt["h"]
    d, n_out = Gt.shape[0], ht.shape[1]
    W_loc = bt["W"]
    G_all = Gt + sum(b["G"] for b in dblks)
    h_all = ht + sum(b["h"] for b in dblks)
    n_all = nt + sum(b["n"] for b in dblks)
    W_fed = iv.solve_ridge(G_all, h_all, n_all, RIDGE, p_diag)
    Pmat = np.diag(p_diag)
    W_prox = np.linalg.solve(Gt / nt + (RIDGE + OFFSET) * Pmat, ht / nt + OFFSET * Pmat @ W_fed)

    W_v1 = np.zeros((d, n_out)); Sig_v1 = np.zeros((n_out, d, d))
    W_v2 = np.zeros((d, n_out)); Sig_v2 = np.zeros((n_out, d, d))
    At1_iv, bt1_iv, st1_iv = bt["iv1"]
    At2_iv, bt2_iv, st2_iv = bt["iv2"]
    for a in range(n_out):
        At1, bt1 = bt["Aj1"][a], bt["bj1"][a]
        l0_1 = (nt * RIDGE / bt["s2_1"][a]) * p_diag
        it1 = []
        for b in dblks:
            d1, _ = iv.fit_iv_eb_blocks(At1_iv[a], bt1_iv[a], st1_iv[a], b["Sig1"][a], b["th1"][a], blocks_2grp, p_diag)
            it1.append(dict(Aj=b["Aj1"][a], bj=b["bj1"][a], delta_diag=d1, th=b["th1"][a]))
        W_v1[:, a], _, Sig_v1[a] = iv.anisotropic_federated_fusion(At1, bt1, l0_1, it1, "avg")

        At2, bt2 = bt["Aj2"][a], bt["bj2"][a]
        l0_2 = (nt * RIDGE / bt["s2_2"][a]) * p_diag
        it2 = []
        for b in dblks:
            d2, _ = iv.fit_iv_eb_blocks(At2_iv[a], bt2_iv[a], st2_iv[a], b["Sig2"][a], b["th2"][a], blocks_2grp, p_diag)
            it2.append(dict(Aj=b["Aj2"][a], bj=b["bj2"][a], delta_diag=d2, th=b["th2"][a]))
        W_v2[:, a], _, Sig_v2[a] = iv.anisotropic_federated_fusion(At2, bt2, l0_2, it2, "robust_sum")

    return {
        "Local (15s)": (W_loc, None),
        "FedAvg": (W_fed, None),
        "FedProx": (W_prox, None),
        "v0.1 2Grp(Avg)": (W_v1, Sig_v1),
        "v0.2 AdaptRobSum": (W_v2, Sig_v2),
    }


def run_alfa_eval(flights, H=2, add_poison=False, res_source="iv", residual_iv_lag=5, fixed_lag=None):
    d = 46
    p_diag = iv.make_penalty_diag(d, unpenalized_intercept=True)
    blocks_2grp = [list(range(1, 31)), list(range(31, 46))]
    days = sorted(set(f["day"] for f in flights))

    sys_rows = []
    t_diags, d_diags = [], []
    # Collect matched pre-fault normal vs post-fault peak scores across ALL 36 real fault flights!
    det_records = {}  # method_tag -> list of dicts(cat, norm_pk, flt_pk, sc, onset_row, th_tr)

    with threadpool_limits(limits=1):
        for day in days:
            day_norms = [f for f in flights if f["day"] == day and f["cat"] == "normal"]
            other_norms = [f for f in flights if f["day"] != day and f["cat"] == "normal"]
            day_faults = [f for f in flights if f["day"] == day and f["cat"] != "normal"]
            if not day_norms or not day_faults:
                continue

            # Target: ONLY first 15 s (300 frames) of first normal flight on Day D (realistic field cold-start!)
            tgt_raw = build_arx(day_norms[0], H=H, start_idx=0, end_idx=min(300, len(day_norms[0]["states"])))
            donor_raws = [build_arx(f, H=H) for f in other_norms]
            donor_raws = [x for x in donor_raws if x is not None]
            n_clean_donors = len(donor_raws)

            # Optional realistic contamination: 2 unlabeled FAULTY flights (post-fault + 3x precision) mixed into donor pool!
            if add_poison:
                other_flts = [f for f in flights if f["day"] != day and f["cat"] in ("engine", "aileron") and f["onset_idx"] is not None]
                for pf in other_flts[:2]:
                    # Take segment spanning failure + invert/inflate to simulate corrupted/faulty donor node!
                    pr = build_arx(pf, H=H, start_idx=max(0, pf["onset_idx"] - 40))
                    if pr is not None:
                        donor_raws.append((pr[0], -2.0 * pr[1]))

            mu, sd, y_sd = fit_std([tgt_raw] + donor_raws)
            tgt_std = [apply_std(tgt_raw[0], tgt_raw[1], mu, sd, y_sd)]
            donor_stds = [[apply_std(x, y, mu, sd, y_sd)] for x, y in donor_raws]

            bt = build_block(tgt_std, p_diag, min_lag=5, max_lag=12, need_iv=True,
                             res_source=res_source, residual_iv_lag=residual_iv_lag, fixed_lag=fixed_lag)
            dblks = [build_block(ds, p_diag, min_lag=5, max_lag=12, need_iv=False,
                                 res_source=res_source, residual_iv_lag=residual_iv_lag, fixed_lag=fixed_lag)
                     for ds in donor_stds]
            t_diags.append(bt["iv_diag"])
            d_diags.extend([b["iv_diag"] for b in dblks[:n_clean_donors]])
            if add_poison:
                # Inflate the last 2 poisoned donors' precision 3x (Byzantine attack on ALFA!)
                for b in dblks[-2:]:
                    b["G"] = b["G"]*3.; b["h"] = b["h"]*3.; b["n"] = b["n"]*3
                    for k in ["Aj1", "bj1", "Aj2", "bj2"]: b[k] = [v*3. for v in b[k]]
                    for k in ["Sig1", "Sig2"]: b[k] = [v/3. for v in b[k]]

            models = fit_all(bt, dblks, blocks_2grp, p_diag)

            # Held-out normal test on Day D = ALL pre-fault normal segments of Day D's fault flights!
            pre_std = []
            for ff in day_faults:
                if ff["onset_idx"] and ff["onset_idx"] > 40:
                    pr = build_arx(ff, H=H, start_idx=0, end_idx=ff["onset_idx"] - H)
                    if pr is not None:
                        pre_std.append(apply_std(pr[0], pr[1], mu, sd, y_sd))

            loc_rmse = float(np.sqrt(np.mean(np.vstack([y - x @ models["Local (15s)"][0] for x, y in pre_std]) ** 2)))
            for m, (Wm, _) in models.items():
                rm = float(np.sqrt(np.mean(np.vstack([y - x @ Wm for x, y in pre_std]) ** 2)))
                sys_rows.append(dict(day=day, method=m, rmse=rm, gain=(loc_rmse - rm) * 1000.0, neg=int(rm > loc_rmse)))

            # Causal online fault detection on ALL real fault flights of Day D
            det_configs = [
                ("Local (15s)", "Local (15s)", False),
                ("FedAvg", "FedAvg", False),
                ("FedProx", "FedProx", False),
                ("v0.1 2Grp(Avg)", "v0.1 2Grp(Avg)", False),
                ("v0.3 RobSum (W-Fleet)", "v0.2 AdaptRobSum", False),
                ("v0.3 AdaptEWMA (A3)", "v0.2 AdaptRobSum", True),
            ]
            for tag, mkey, use_v2 in det_configs:
                Wm, Sm = models[mkey]
                tr_res = tgt_std[0][1] - tgt_std[0][0] @ Wm
                s2_tr = np.mean(tr_res ** 2, axis=0).clip(1e-10)
                scorer = (
                    (lambda x, y: iv.causal_robust_ewma_score(x, y, Wm, s2_tr, Sm, beta=0.20, mode="3axis", adaptive_env=True, win_len=60, guard_len=15))
                    if use_v2
                    else (lambda x, y: iv.causal_ewma_residual_score(x, y, Wm, s2_tr, Sm, beta=0.20, mode="3axis"))
                )
                tr_ew = scorer(tgt_std[0][0], tgt_std[0][1])
                th_tr = float(np.quantile(tr_ew, 0.995) * 1.5)

                for ff in day_faults:
                    full_xy = build_arx(ff, H=H)
                    if full_xy is None or ff["onset_idx"] is None:
                        continue
                    xs, ys = apply_std(full_xy[0], full_xy[1], mu, sd, y_sd)
                    # Row i in xs predicts frame (4 + i + H) -> onset hits at row (onset_idx - 4 - H)
                    on_row = ff["onset_idx"] - 4 - H
                    if on_row < 60 or len(xs) - on_row < 10:
                        continue
                    sc = scorer(xs, ys)
                    # Matched equal-length pre-fault vs post-fault windows (eliminates 120s vs 12s duration bias!)
                    post_s = sc[on_row:]
                    win_match = min(len(post_s), on_row - 10)
                    pre_s = sc[on_row - win_match : on_row]
                    npk = float(np.max(np.minimum.reduce([pre_s[:-2], pre_s[1:-1], pre_s[2:]])))
                    fpk = float(np.max(np.minimum.reduce([post_s[:-2], post_s[1:-1], post_s[2:]])))
                    det_records.setdefault(tag, []).append(dict(
                        day=day, name=ff["name"], cat=ff["cat"],
                        npk=npk, fpk=fpk, sc=sc, on_row=on_row, pre_start=on_row - win_match, th_tr=th_tr,
                    ))

    tag_s = "CONTAMINATED (+2 Byzantine/Faulty Donors)" if add_poison else "CLEAN Cross-Day Real Donors"
    t_full = sum(int(x["is_full_rank"]) for x in t_diags)
    d_full = sum(int(x["is_full_rank"]) for x in d_diags)
    empirical_id_ok = (t_full == len(t_diags)) and (d_full == len(d_diags))
    lag_mode_str = f"fixed_lag={fixed_lag}" if fixed_lag is not None else "A1_adaptive(5..12)"
    branch_lbl = (
        "A1 adaptive empirical branch (weak-excitation finite-sample approx)"
        if fixed_lag is None
        else ("Fixed-lag empirical approx (real-data E[z_t eta_t]=0 unverified)" if empirical_id_ok else "Fixed-lag weak-excitation approx")
    )
    print("\n" + "=" * 98)
    print(f"EXP 9: CMU ALFA REAL OUTDOOR FIXED-WING | H={H} ({H*50} ms) | {tag_s} | res={res_source}(lag={residual_iv_lag}) | iv_lag={lag_mode_str}")
    print(f"[C1/C2 Gamma_ZX Diag] Targets(15s)={t_full}/{len(t_diags)} (med_rank={np.median([x['num_rank'] for x in t_diags]):.0f}/{d}, "
          f"med_cond={np.median([x['cond'] for x in t_diags]):.1e}) | ALL Clean Donors={d_full}/{len(d_diags)}\n"
          f"  -> empirical_id_ok={empirical_id_ok} | instrument_validity=assumed/unverified_on_real_data | branch={branch_lbl}")
    print("=" * 98)
    sdf = pd.DataFrame(sys_rows)
    print("\n--- Part A: Held-Out Cross-Day Real 6-Channel Dynamics Prediction (Normalized RMSE) ---")
    print(f"{'Method':<20s} | {'Mean RMSE':>10s} | {'Gain vs Local':>14s} | {'NegTrans Days':>14s}")
    for m in ["Local (15s)", "FedAvg", "FedProx", "v0.1 2Grp(Avg)", "v0.2 AdaptRobSum"]:
        s = sdf[sdf["method"] == m]
        print(f"{m:<20s} | {s.rmse.mean():10.4f} | {s.gain.mean():+13.1f}m | {int(s.neg.sum())}/{len(s)} ({s.neg.mean()*100:4.0f}%)")

    print("\n--- Part B: Unsupervised Online Causal Fault Detection on ALL 36 Real Mid-Flight Failures ---")
    print("  (AUROC is threshold-free; Rec@5%/T2s@5%/T5s@5%/Delay are evaluated at the matched 5% empirical pre-fault FPR ROC operating point.)")
    print(f"{'Method':<22s} | {'AUROC (95% CI)':>19s} | {'Rec@5%':>7s} | {'T2s@5%':>7s} | {'T5s@5%':>7s} | {'Delay':>6s} | {'Per-Fault AUROC (Eng/Ail/Rud/Elv)':>34s}")
    rng_boot = np.random.default_rng(2026)
    deploy_rows = []
    for tag in ["Local (15s)", "FedAvg", "FedProx", "v0.1 2Grp(Avg)", "v0.3 RobSum (W-Fleet)", "v0.3 AdaptEWMA (A3)"]:
        recs = det_records[tag]
        npks = np.array([r["npk"] for r in recs])
        fpks = np.array([r["fpk"] for r in recs])
        auc = float(roc_auc_score(np.r_[np.zeros(len(npks)), np.ones(len(fpks))], np.r_[npks, fpks]))
        # Flight-level paired bootstrap 95% CI (resampling flights as independent clusters, NOT frames)
        n_tot = len(recs)
        boot_aucs = []
        for _ in range(1000):
            idx = rng_boot.integers(0, n_tot, size=n_tot)
            boot_aucs.append(float(roc_auc_score(np.r_[np.zeros(n_tot), np.ones(n_tot)], np.r_[npks[idx], fpks[idx]])))
        ci_lo, ci_hi = float(np.quantile(boot_aucs, 0.025)), float(np.quantile(boot_aucs, 0.975))

        th5 = float(np.quantile(npks, 0.95))
        rec_c, t2_c, t5_c, dels = 0, 0, 0, []
        # Strictly zero-leakage deployable threshold (th_tr calibrated ONLY on the 15s training normal segment!)
        fa_tr_c, rec_tr_c, t2_tr_c, dels_tr = 0, 0, 0, []
        for r in recs:
            pre5 = e4a.first_confirmed_idx(r["sc"][r["pre_start"]:r["on_row"]], th5, 0)
            post5 = e4a.first_confirmed_idx(r["sc"], th5, r["on_row"])
            if pre5 is None and post5 is not None:
                rec_c += 1
                dl = (post5 - r["on_row"]) * DT
                dels.append(dl)
                if dl <= 2.0 + 1e-9: t2_c += 1
                if dl <= 5.0 + 1e-9: t5_c += 1

            th_tr = r["th_tr"]
            pre_tr = e4a.first_confirmed_idx(r["sc"][r["pre_start"]:r["on_row"]], th_tr, 0)
            post_tr = e4a.first_confirmed_idx(r["sc"], th_tr, r["on_row"])
            if pre_tr is not None:
                fa_tr_c += 1
            elif post_tr is not None:
                rec_tr_c += 1
                dl_tr = (post_tr - r["on_row"]) * DT
                dels_tr.append(dl_tr)
                if dl_tr <= 2.0 + 1e-9: t2_tr_c += 1

        deploy_rows.append((tag, fa_tr_c / n_tot * 100, rec_tr_c / n_tot * 100, t2_tr_c / n_tot * 100,
                            float(np.median(dels_tr)) if dels_tr else np.nan))
        cat_aucs = []
        for c in ["engine", "aileron", "rudder", "elevator"]:
            cf = [r["fpk"] for r in recs if r["cat"] == c]
            if cf:
                ca = float(roc_auc_score(np.r_[np.zeros(len(npks)), np.ones(len(cf))], np.r_[npks, cf]))
                cat_aucs.append(f"{ca:.2f}")
            else:
                cat_aucs.append(" -- ")
        print(f"{tag:<22s} | {auc:5.3f} [{ci_lo:.3f},{ci_hi:.3f}] | {rec_c/n_tot*100:6.1f}% | {t2_c/n_tot*100:6.1f}% | {t5_c/n_tot*100:6.1f}% | "
              f"{np.median(dels) if dels else np.nan:5.2f}s | {' / '.join(cat_aucs):>34s}")

    print("\n--- Part B2: Strictly Causal Zero-Leakage Deployable Threshold (th_tr calibrated ONLY on 15s training normal) ---")
    print(f"{'Method':<22s} | {'Pre-Fault FAR':>14s} | {'Clean Rec_tr':>13s} | {'T2s_tr':>8s} | {'Med Delay_tr':>12s}")
    for tag, far_p, rec_p, t2_p, dl_p in deploy_rows:
        print(f"{tag:<22s} | {far_p:13.1f}% | {rec_p:12.1f}% | {t2_p:7.1f}% | {dl_p:11.2f}s")


def main():
    ap = argparse.ArgumentParser(description="Exp 9: CMU ALFA Real Outdoor Fixed-Wing Benchmark")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_ALFA_DIR, help="Path to ALFA processed/ directory")
    ap.add_argument("--res-source", choices=["iv", "ridge", "both"], default="iv",
                    help="Residual source for GMM-HAC: 'iv' (1st-stage 2SLS), 'ridge' (approx), or 'both'")
    ap.add_argument("--res-iv-lag", type=int, default=5,
                    help="Independent lag for 1st-stage IV residual estimator (must satisfy lag >= L_x + m_e for T3-A)")
    ap.add_argument("--fixed-lag", type=int, default=None,
                    help="Optional fixed IV compression lag (omitted -> A1 adaptive lag empirical branch)")
    args = ap.parse_args()

    t0 = time.time()
    fdirs = sorted([x for x in args.data_dir.iterdir() if x.is_dir()])
    flights = [load_alfa_flight(d) for d in fdirs]
    flights = [f for f in flights if f is not None]
    print(f"Loaded {len(flights)} labeled ALFA real outdoor flights across {len(set(f['day'] for f in flights))} flight days in {time.time()-t0:.1f}s.", flush=True)
    sources = ["iv", "ridge"] if args.res_source == "both" else [args.res_source]
    for src in sources:
        run_alfa_eval(flights, H=4, add_poison=False, res_source=src,
                      residual_iv_lag=args.res_iv_lag, fixed_lag=args.fixed_lag)
        run_alfa_eval(flights, H=4, add_poison=True, res_source=src,
                      residual_iv_lag=args.res_iv_lag, fixed_lag=args.fixed_lag)
        run_alfa_eval(flights, H=10, add_poison=False, res_source=src,
                      residual_iv_lag=args.res_iv_lag, fixed_lag=args.fixed_lag)
    print(f"\n[Exp 9 finished in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
