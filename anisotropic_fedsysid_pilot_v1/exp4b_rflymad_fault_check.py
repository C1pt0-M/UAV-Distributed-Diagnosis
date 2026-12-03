"""
Experiment 4B: Real PX4-Closed-Loop RflyMAD Causal 26-Channel Log Validation!
Tests purely unsupervised residual-based fault detection (ZERO fault training data!)
in a real cross-domain (SIL -> HIL) & mission-deficit scenario using the user's cleaned
D:/UAV-Data/causal_input_v1/ dataset!

Scenario:
  - Target site (HIL): Only has normal training flights from limited tasks (hover + acce).
  - Heterogeneous Donor site (SIL): Has normal flights from rich maneuvering tasks
    (circling + waypoint + dece + vel_ctrl), with REAL SIL-vs-HIL timing/firmware mismatch!
  - Evaluation set: Held-out HIL flights from source-val (async_donor_pilot_v1/split.csv),
    including normal flights + all 6 fault categories (motor, gyro, accel, baro, mag, gps).
  - Models: Local HIL (limited), FedAvg (HIL+SIL), FedProx, IV-A-FedSysID, Oracle HIL (all tasks).
  - Tests 3-axis Gyro ARX residual AND 6-axis (Gyro + Accel) ARX residual!
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import os
import tempfile
BASE_DATA = Path(os.environ.get("RFLYMAD_DATA_DIR", "D:/UAV-Data/causal_input_v1"))
PILOT_DIR = Path(__file__).resolve().parent
ROOT = PILOT_DIR.parent
AUDIT = ROOT / "rflymad_dynamics_audit_v1"
VAL_SPLIT = ROOT / "async_donor_pilot_v1" / "split.csv"
SCRATCH = Path(tempfile.gettempdir()) / "iv_afedsysid_scratch"
SCRATCH.mkdir(parents=True, exist_ok=True)

RIDGE = 1e-3
OFFSET = 0.03
EWMA_BETA = 0.15
CONFIRM_CONSEC = 3


def load_rflymad_flight(uid, mode="gyro", normal_only=True):
    """
    Strictly causal 50 Hz 100 ms ARX extraction from D:/UAV-Data/causal_input_v1/cases/.
    Canonical 26 cols:
      0..3: actuator_ctrl_1..4
      8..10: gyro_x/y/z
      11..13: accel_x/y/z
    """
    stem = uid.replace("/", "__")
    rec_path = BASE_DATA / "case_records" / (stem + ".json")
    if json.loads(rec_path.read_text(encoding="utf8")).get("clock_review", False):
        return None
    with np.load(BASE_DATA / "cases" / (stem + ".npz")) as z:
        t = z["timestamp_us"]
        raw = z["canonical_rows"].astype(np.float64)
        ref_state = z["reference_state"]
        ok = z["controls__valid"] & z["gyro__valid"] & z["row_label_valid"]
        if mode == "gyro_accel":
            ok = ok & z["accel__valid"]
        if normal_only:
            ok = ok & (ref_state == 0)
        if not (np.all(np.diff(t) == 20000) and z["row_input_valid"].any()):
            return None
        if len(ok) < 15:
            return None
        end = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(ok, 10).all(axis=1)) + 4
        if len(end) == 0:
            return None
        end = end[z["gyro__observation_us"][end + 5] > t[end]]
        if len(end) < 20:
            return None

    lag = end[:, None] - np.arange(5)  # (N, 5)
    gyro = raw[:, 8:11][lag].reshape(len(end), 15)
    ctrl = raw[:, 0:4][lag].reshape(len(end), 20)
    if mode == "gyro":
        x = np.column_stack([np.ones(len(end)), gyro, ctrl])  # 36 dims
        y = raw[end + 5, 8:11] - raw[end, 8:11]  # 3 dims
    else:
        accel = raw[:, 11:14][lag].reshape(len(end), 15) / 10.0  # rough gravity-scale normalization
        x = np.column_stack([np.ones(len(end)), gyro, accel, ctrl])  # 51 dims
        y = np.column_stack([
            raw[end + 5, 8:11] - raw[end, 8:11],
            (raw[end + 5, 11:14] - raw[end, 11:14]) / 10.0,
        ])  # 6 dims
    # Target observation states & timestamps (target arrives at end + 5)
    tgt_state = ref_state[end + 5]
    tgt_time = t[end + 5]
    return x, y, tgt_state, tgt_time


def standardize_fit(flights_xy):
    X = np.vstack([a[0] for a in flights_xy])
    mu = X[:, 1:].mean(axis=0)
    sd = X[:, 1:].std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return mu, sd


def apply_std(x, mu, sd):
    out = x.copy()
    out[:, 1:] = (out[:, 1:] - mu) / sd
    return out


def hac_var_list(flights_xy, W, L_nw=5):
    """Newey-West variance across a list of variable-length flights."""
    n_out = W.shape[1]
    g0_num = np.zeros(n_out)
    n_tot = 0
    lag_num = [np.zeros(n_out) for _ in range(L_nw)]
    lag_cnt = [0 for _ in range(L_nw)]
    for x, y in flights_xy:
        res = y - x @ W
        g0_num += np.sum(res ** 2, axis=0)
        n_tot += len(res)
        for lag in range(1, L_nw + 1):
            if len(res) > lag:
                lag_num[lag - 1] += np.sum(res[:-lag] * res[lag:], axis=0)
                lag_cnt[lag - 1] += len(res) - lag
    g0 = g0_num / max(n_tot, 1)
    s = g0.copy()
    for lag in range(1, L_nw + 1):
        if lag_cnt[lag - 1] > 0:
            w = 1.0 - lag / (L_nw + 1.0)
            s += 2.0 * w * (lag_num[lag - 1] / lag_cnt[lag - 1])
    return np.maximum(s, g0).clip(1e-10)


def build_iv_system(flights_xy, s2_hac, P, lag=5):
    d = flights_xy[0][0].shape[1]
    n_out = flights_xy[0][1].shape[1]
    Zs, Xs, Ys = [], [], []
    for x, y in flights_xy:
        if len(x) > lag:
            Zs.append(x[:-lag])
            Xs.append(x[lag:])
            Ys.append(y[lag:])
    Z = np.vstack(Zs)
    X = np.vstack(Xs)
    Y = np.vstack(Ys)
    n_iv = len(Z)
    ZtZ = Z.T @ Z + (n_iv * RIDGE) * P
    ZtZ = 0.5 * (ZtZ + ZtZ.T)
    vals, vecs = np.linalg.eigh(ZtZ)
    vals = np.maximum(vals, 1e-12)
    Wz = (vecs / np.sqrt(vals)) @ vecs.T
    Xt_iv = Wz @ (Z.T @ X)
    Yt_iv = Wz @ (Z.T @ Y)
    Gt_iv = 0.5 * (Xt_iv.T @ Xt_iv + (Xt_iv.T @ Xt_iv).T)
    ht_iv = Xt_iv.T @ Yt_iv
    yy_iv = np.sum(Yt_iv ** 2, axis=0)
    return (
        [Gt_iv / s2_hac[a] for a in range(n_out)],
        [ht_iv[:, a] / s2_hac[a] for a in range(n_out)],
        [float(yy_iv[a] / s2_hac[a]) for a in range(n_out)],
    )


def fit_tau2_iv(At_iv, bt_iv, st_iv, Sig_j, th_j, P):
    d = At_iv.shape[0]
    Id = np.eye(d)
    p_diag = np.diag(P).copy()
    p_diag[0] = 1e-10
    rj = bt_iv - At_iv @ th_j
    Qj = max(0.0, float(st_iv - 2.0 * bt_iv @ th_j + th_j @ (At_iv @ th_j)))

    def obj(lv):
        tau2 = 0.0 if lv < -20.0 else float(np.exp(lv))
        Cj = Sig_j.copy()
        Cj[np.diag_indices(d)] += tau2 * p_diag
        try:
            cf = cho_factor(Cj, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            Cj[np.diag_indices(d)] += 1e-7
            cf = cho_factor(Cj, lower=True, check_finite=False)
        ldC = 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
        Om = cho_solve(cf, Id, check_finite=False)
        Mj = Om + At_iv
        try:
            mf = cho_factor(Mj, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            Mj[np.diag_indices(d)] += 1e-7
            mf = cho_factor(Mj, lower=True, check_finite=False)
        ldM = 2.0 * float(np.sum(np.log(np.diag(mf[0]))))
        quad = max(0.0, float(Qj - rj @ cho_solve(mf, rj, check_finite=False)))
        return float((ldM + ldC) + quad)

    grid = np.array([-25.0, -14.0, -10.0, -7.0, -5.0, -3.0, -1.0, 1.0, 3.0])
    vals = [obj(g) for g in grid]
    idx = int(np.argmin(vals))
    lo, hi = grid[max(0, idx - 1)], grid[min(len(grid) - 1, idx + 1)]
    res = minimize_scalar(obj, bounds=(lo, hi), method="bounded", options={"xatol": 2e-2, "maxiter": 18})
    best_lv = res.x if res.fun <= vals[idx] else grid[idx]
    return 0.0 if best_lv < -19.0 else float(np.exp(best_lv))


def ewma_score(x, y, W, sigma_tr):
    res = y - x @ W
    inst = np.mean((res / sigma_tr[None, :]) ** 2, axis=1)
    out = np.empty_like(inst)
    val = inst[0]
    for i in range(len(inst)):
        val = EWMA_BETA * inst[i] + (1.0 - EWMA_BETA) * val
        out[i] = val
    return out


def first_confirmed(scores, th, start=0):
    above = scores[start:] > th
    if len(above) < CONFIRM_CONSEC:
        return None
    cs = np.cumsum(np.insert(above.astype(int), 0, 0))
    hits = np.flatnonzero((cs[CONFIRM_CONSEC:] - cs[:-CONFIRM_CONSEC]) == CONFIRM_CONSEC)
    return None if len(hits) == 0 else int(start + hits[0] + CONFIRM_CONSEC - 1)


def run_mode(mode="gyro"):
    print(f"\n==================== RflyMAD REAL LOG VALIDATION (mode={mode}) ====================", flush=True)
    meta_tr = pd.read_csv(AUDIT / "model_split.csv")
    meta_val = pd.read_csv(VAL_SPLIT)

    # Target HIL limited normal training: only hover + acce (from fit+tune normal pool)
    hil_lim_uids = meta_tr[(meta_tr.domain == "HIL") & (meta_tr.task.isin(["hover", "acce"]))].case_uid.tolist()
    # Oracle HIL full normal training: all 6 tasks
    hil_all_uids = meta_tr[meta_tr.domain == "HIL"].case_uid.tolist()
    # Donor SIL rich maneuvering tasks: circling, waypoint, dece, vel_ctrl (REAL SIL-vs-HIL domain shift!)
    sil_rich_uids = meta_tr[(meta_tr.domain == "SIL") & (~meta_tr.task.isin(["hover", "acce"]))].case_uid.tolist()

    def load_pool(uids):
        out = []
        for u in uids:
            r = load_rflymad_flight(u, mode=mode, normal_only=True)
            if r is not None:
                out.append((r[0], r[1]))
        return out

    tgt_raw = load_pool(hil_lim_uids)
    sil_raw = load_pool(sil_rich_uids)
    ora_raw = load_pool(hil_all_uids)

    # Standardize using target's own stats (wait: for FedAvg/IV, use shared feature scale from target+donor)
    mu, sd = standardize_fit(tgt_raw + sil_raw)
    tgt_xy = [(apply_std(x, mu, sd), y) for x, y in tgt_raw]
    sil_xy = [(apply_std(x, mu, sd), y) for x, y in sil_raw]
    ora_xy = [(apply_std(x, mu, sd), y) for x, y in ora_raw]

    d = tgt_xy[0][0].shape[1]
    n_out = tgt_xy[0][1].shape[1]
    P = np.diag([0.0] + [1.0] * (d - 1))

    def pack(xy_list):
        X = np.vstack([a[0] for a in xy_list])
        Y = np.vstack([a[1] for a in xy_list])
        n = len(X)
        G = X.T @ X
        h = X.T @ Y
        W = np.linalg.solve(G / n + RIDGE * P, h / n)
        s2 = hac_var_list(xy_list, W, L_nw=5)
        return n, G, h, W, s2

    nt, Gt, ht, W_loc, s2t = pack(tgt_xy)
    nd, Gd, hd, W_don, s2d = pack(sil_xy)
    no, Go, ho, W_ora, s2o = pack(ora_xy)

    W_fed = np.linalg.solve((Gt + Gd) / (nt + nd) + RIDGE * P, (ht + hd) / (nt + nd))
    W_prox = np.linalg.solve(Gt / nt + (RIDGE + OFFSET) * P, ht / nt + OFFSET * P @ W_fed)

    # IV-A-FedSysID (0-label!)
    At_iv, bt_iv, st_iv = build_iv_system(tgt_xy, s2t, P, lag=5)
    W_iv = np.zeros((d, n_out))
    taus = []
    for a in range(n_out):
        At, bt_vec = Gt / s2t[a], ht[:, a] / s2t[a]
        Ad, bd_vec = Gd / s2d[a], hd[:, a] / s2d[a]
        lam0_t = (nt * RIDGE / s2t[a]) * np.diag(P)
        lam0_d = (nd * RIDGE / s2d[a]) * np.diag(P)
        lam0_d[0] = 1e-10
        Sig_d = np.linalg.inv(Ad + np.diag(lam0_d))
        Sig_d = 0.5 * (Sig_d + Sig_d.T)
        th_d = Sig_d @ bd_vec
        tau2 = fit_tau2_iv(At_iv[a], bt_iv[a], st_iv[a], Sig_d, th_d, P)
        taus.append(tau2)
        M = np.eye(d) + Ad * (np.diag(P) * tau2)[None, :]
        Om = np.linalg.solve(M, Ad)
        Om = 0.5 * (Om + Om.T)
        rhs = np.linalg.solve(M, bd_vec)
        W_iv[:, a] = np.linalg.solve(At + np.diag(lam0_t) + Om, bt_vec + rhs)

    print(f"Loaded flights: HIL_lim={len(tgt_xy)} ({nt} pts), SIL_rich={len(sil_xy)} ({nd} pts), HIL_oracle={len(ora_xy)}")
    print(f"Estimated IV-EB tau2 per output axis: {[round(x, 6) for x in taus]}")

    # Load ALL held-out HIL validation flights (normal + 6 fault classes!)
    val_hil = meta_val[meta_val.domain == "HIL"]
    val_normal = []
    val_faults = {}  # cls -> list of (x, y, onset_idx, uid, flight_task)
    for row in val_hil.itertuples():
        r = load_rflymad_flight(row.case_uid, mode=mode, normal_only=False)
        if r is None:
            continue
        x, y, st, tm = r
        x = apply_std(x, mu, sd)
        if row.cls == "no_fault":
            val_normal.append((x, y, row.case_uid, row.flight))
        else:
            f_idx = np.flatnonzero(st > 0)
            if len(f_idx) >= 5 and f_idx[0] >= 10:
                val_faults.setdefault(row.cls, []).append((x, y, int(f_idx[0]), row.case_uid, row.flight))

    print(f"Held-out HIL val: {len(val_normal)} normal flights; faults: " +
          ", ".join(f"{k}={len(v)}" for k, v in sorted(val_faults.items())))

    models = {
        "Local HIL (hover+acce)": W_loc,
        "FedAvg (HIL+SIL)": W_fed,
        "FedProx (HIL+SIL)": W_prox,
        "IV-A-FedSysID (HIL+SIL)": W_iv,
        "Oracle HIL (all 6 tasks)": W_ora,
    }

    print(f"\n{'Method':<26} | {'Norm RMSE':>9} | {'UnseenManv':>10} | {'FAR_tr%':>7} | {'AllFlt AUC':>10} | {'Motor AUC/T2s':>13} | {'Gyro AUC/T2s':>12} | {'Accel AUC/T2s':>13}")
    print("-" * 116)
    for mname, Wm in models.items():
        # Training-only residual std & threshold
        tr_res = np.vstack([y - x @ Wm for x, y in tgt_xy])
        sigma_tr = np.sqrt(np.mean(tr_res ** 2, axis=0)).clip(1e-5)
        tr_ewmas = np.concatenate([ewma_score(x, y, Wm, sigma_tr) for x, y in tgt_xy])
        th_train = float(np.quantile(tr_ewmas, 0.995) * 1.5)

        norm_rmses = []
        unseen_rmses = []
        norm_peaks = []
        fa_tr = 0
        for x, y, uid, flt in val_normal:
            rm = float(np.sqrt(np.mean((y - x @ Wm) ** 2)))
            norm_rmses.append(rm)
            if flt not in ("hover", "acce"):
                unseen_rmses.append(rm)
            sc = ewma_score(x, y, Wm, sigma_tr)
            if len(sc) >= 3:
                norm_peaks.append(float(np.max(np.minimum.reduce([sc[:-2], sc[1:-1], sc[2:]]))))
            if first_confirmed(sc, th_train, 0) is not None:
                fa_tr += 1

        norm_peaks = np.array(norm_peaks)
        th_far10 = float(np.quantile(norm_peaks, 0.90))  # ~3/36 normal flights matched budget

        # Per fault class AUROC + 2s timely detection at matched 10% normal-flight FAR
        cls_stats = {}
        all_f_peaks = []
        for cls_name, flist in val_faults.items():
            f_pks = []
            t2s = 0
            for x, y, onset, uid, flt in flist:
                sc = ewma_score(x, y, Wm, sigma_tr)
                post = sc[onset:]
                if len(post) >= 3:
                    pk = float(np.max(np.minimum.reduce([post[:-2], post[1:-1], post[2:]])))
                else:
                    pk = float(np.max(post))
                f_pks.append(pk)
                all_f_peaks.append(pk)
                pre_hit = first_confirmed(sc[:onset], th_far10, 0)
                post_hit = first_confirmed(sc, th_far10, onset)
                if pre_hit is None and post_hit is not None and (post_hit - onset) * 0.02 <= 2.0 + 1e-9:
                    t2s += 1
            auc = roc_auc_score(np.r_[np.zeros(len(norm_peaks)), np.ones(len(f_pks))], np.r_[norm_peaks, f_pks])
            cls_stats[cls_name] = (auc, 100.0 * t2s / len(flist))

        all_auc = roc_auc_score(
            np.r_[np.zeros(len(norm_peaks)), np.ones(len(all_f_peaks))],
            np.r_[norm_peaks, all_f_peaks],
        )
        m_a, m_t = cls_stats.get("motor", (np.nan, np.nan))
        g_a, g_t = cls_stats.get("gyroscope", (np.nan, np.nan))
        a_a, a_t = cls_stats.get("accelerometer", (np.nan, np.nan))
        print(
            f"{mname:<26} | {np.mean(norm_rmses):9.5f} | {np.mean(unseen_rmses):10.5f} | "
            f"{100.0*fa_tr/len(val_normal):6.1f}% | {all_auc:10.3f} | "
            f"{m_a:.3f} / {m_t:4.1f}% | {g_a:.3f} / {g_t:4.1f}% | {a_a:.3f} / {a_t:4.1f}%"
        )


def main():
    run_mode("gyro")
    run_mode("gyro_accel")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
