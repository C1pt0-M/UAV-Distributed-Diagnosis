"""
Experiment 4A: Closing the Loop — Multi-UAV Physical Fault Injection & Online Causal
Residual Fault Detection in RflySim.

Validates Proposition 4 directly on held-out heterogeneous UAVs (T1-T4):
  - All models trained STRICTLY on normal flights (ZERO fault samples in training!).
  - Evaluates across target yaw excitation doses: 0%, 5%, 10%, 25%.
  - Injects 3 subtle physical mid-flight faults at t = 4.0s (frame 200) across all 6 maneuvers:
      1. Motor 1 partial LoE (15% efficiency drop)
      2. Yaw CW motor-pair LoE (10% efficiency drop — subtle yaw torque fault)
      3. Yaw gyro bias step (+0.06 rad/s — subtle sensor fault)
  - Strict causal 100 ms residual + causal EWMA detector:
      * Metric A (Zero-test-leakage training-calibrated threshold): measures REAL False Alarm Rate
        (false-alarming normal flights % & events/hour) on unseen maneuvers!
      * Metric B (Matched 5% normal-flight FAR): measures clean post-onset Fault Recall,
        2-second Timely Detection Rate, and Median Detection Delay!
      * Metric C (Threshold-free): Flight-level AUROC!
"""
import ctypes
import subprocess
import sys
import tempfile
import zipfile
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
from config import CONFIG, BASE, TASKS  # noqa: E402
from native import ARCHIVE, trajectory  # noqa: E402
import exp3_iv_afedsysid_v7 as e3  # noqa: E402

FRAMES = 500        # 10.0 s at 50 Hz
FAULT_FRAME = 200   # 4.0 s fault onset
EWMA_BETA = 0.15    # causal EWMA smoothing (~0.13s time constant)
CONFIRM_CONSEC = 3  # 3 consecutive frames above threshold (matches user's innovation project!)


def compile_fault_dll():
    dll_path = SCRATCH / "plant_fault.dll"
    if not dll_path.exists():
        print("Compiling plant_fault.dll from RflySim Exp1_MinModelTemp...", flush=True)
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            with zipfile.ZipFile(ARCHIVE) as z:
                z.extractall(directory)
            src = directory / "Python/Exp1_MinModelTemp_ert_rtw"
            subprocess.run(
                [
                    "g++", "-O2", "-std=c++17", "-shared", "-static",
                    "-I" + str(src),
                    "-I" + str(directory / "R2017b/simulink/include"),
                    str(src / "Exp1_MinModelTemp.cpp"),
                    str(PILOT_DIR / "plant_fault.cpp"),
                    "-o", str(dll_path),
                ],
                check=True,
            )
    dll = ctypes.CDLL(str(dll_path))
    arr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    dll.flight_fault.argtypes = [
        arr, arr, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_double, arr,
    ]
    dll.flight_fault.restype = None
    return dll


def simulate_eval_suite(dll):
    """
    Generate unseen 10s normal + fault evaluation flights for T1-T4 across all 6 tasks.
    Returns dict: eval_data[device][suite_name] -> list of (X, Y, task)
    where X has shape (T_valid, 36), Y has shape (T_valid, 3), and frame index of row i is 54 + i,
    so prediction target timestamp is frame (54 + i + 5) = (59 + i).
    Thus fault onset at FAULT_FRAME=200 first hits row index (200 - 59) = 141!
    """
    suites = [
        ("normal", 0, 0.0, 10),         # 60 normal flights per drone (240 total)
        ("motor1_loe15", 1, 0.15, 5),   # 30 flights per drone (120 total)
        ("yawpair_loe10", 2, 0.10, 5),  # 30 flights per drone (120 total)
        ("yaw_bias006", 3, 0.06, 5),    # 30 flights per drone (120 total)
    ]
    eval_data = {d: {s[0]: [] for s in suites} for d in BASE}
    print("Simulating unseen 10s normal + physical fault flights for T1-T4...", flush=True)
    for d_idx, dev in enumerate(BASE):
        cfg = np.ascontiguousarray(CONFIG[dev], dtype=np.float64)
        for s_idx, (sname, ftype, fmag, n_per_task) in enumerate(suites):
            for t_idx, task in enumerate(TASKS):
                for k in range(n_per_task):
                    seed = 9500000 + d_idx * 100000 + s_idx * 10000 + t_idx * 100 + k
                    ref = trajectory(task, seed, FRAMES)
                    raw = np.empty((FRAMES, 15), dtype=np.float64)
                    dll.flight_fault(cfg, ref, FRAMES, seed + 500000, ftype, FAULT_FRAME, fmag, raw)
                    assert np.isfinite(raw).all(), f"Non-finite sim: {dev} {sname} {task}"
                    x, y = design(raw[None, :, :])
                    eval_data[dev][sname].append((x[0], y[0], task))
    return eval_data


def causal_ewma_scores(x, y, W, sigma_scale, mode="3axis"):
    """
    Strictly causal 100 ms prediction residual -> normalized -> causal EWMA.
    Row i corresponds to target observation arriving at frame (59 + i).
    """
    res = y - x @ W  # (T, 3)
    z2 = (res / sigma_scale[None, :]) ** 2  # normalized squared residual per axis
    if mode == "3axis":
        inst = np.mean(z2, axis=1)
    elif mode == "yaw":
        inst = z2[:, 2]
    else:
        raise ValueError(mode)
    ewma = np.empty_like(inst)
    val = inst[0]
    for i in range(len(inst)):
        val = EWMA_BETA * inst[i] + (1.0 - EWMA_BETA) * val
        ewma[i] = val
    return ewma


def first_confirmed_idx(scores, threshold, start_idx=0):
    """Return first index >= start_idx where score > threshold for CONFIRM_CONSEC consecutive frames."""
    above = scores[start_idx:] > threshold
    if len(above) < CONFIRM_CONSEC:
        return None
    # Rolling sum of CONFIRM_CONSEC
    cs = np.cumsum(np.insert(above.astype(int), 0, 0))
    runs = cs[CONFIRM_CONSEC:] - cs[:-CONFIRM_CONSEC]
    hits = np.flatnonzero(runs == CONFIRM_CONSEC)
    if len(hits) == 0:
        return None
    # Confirmation occurs at the 3rd consecutive frame
    return int(start_idx + hits[0] + CONFIRM_CONSEC - 1)


def count_alarm_events(scores, threshold):
    """Count distinct alarm episodes (3-frame onset, 3-frame clear below 0.5*threshold)."""
    state = False
    on_cnt = 0
    off_cnt = 0
    events = 0
    clear_th = 0.5 * threshold
    for s in scores:
        if not state:
            if s > threshold:
                on_cnt += 1
                if on_cnt >= CONFIRM_CONSEC:
                    state = True
                    events += 1
                    off_cnt = 0
            else:
                on_cnt = 0
        else:
            if s < clear_th:
                off_cnt += 1
                if off_cnt >= CONFIRM_CONSEC:
                    state = False
                    on_cnt = 0
            else:
                off_cnt = 0
    return events


def main():
    dll = compile_fault_dll()
    eval_data = simulate_eval_suite(dll)

    # Load v7 normal training flights for T1-T4 (rep 0..3, doses 0, 5, 10, 25)
    f = pd.read_csv(V7_RES / "flights.csv")
    tr = np.load(V7_RES / "train.npy", mmap_mode="r")
    cases = pd.read_csv(V7_RES / "cases.csv").query("split=='test'").copy()

    DOSES_EVAL = [0, 5, 10, 25]
    REPS_EVAL = [0, 1, 2, 3]  # 4 reps x 4 devices = 16 independent training runs per dose

    print("Precomputing training blocks for T1-T4 (doses 0, 5, 10, 25; reps 0..3)...", flush=True)
    blocks = {}
    for key, g in f.query("split=='train' and device in @BASE and rep in @REPS_EVAL").groupby(
        ["device", "role", "rep", "dose"]
    ):
        x, y = design(tr[g.row.to_numpy()])
        xf, yf = x.reshape(-1, 36), y.reshape(-1, 3)
        n = len(xf)
        G = xf.T @ xf
        h = xf.T @ yf
        W_loc = e3.solve_local_ridge(G, h, n)
        res = y - np.einsum("fti,ia->fta", x, W_loc)
        s2_hac = e3.hac_variance(res, L_nw=5)
        s2_raw = np.mean(res ** 2, axis=(0, 1))

        Aj_list, bj_list, Sig_list, th_list = [], [], [], []
        for a in range(3):
            Aj = G / s2_hac[a]
            bj = h[:, a] / s2_hac[a]
            lam0_j = (n * RIDGE / s2_hac[a]) * np.diag(P)
            lam0_j[0] = 1e-10
            Sig_j = np.linalg.inv(Aj + np.diag(lam0_j))
            Sig_j = 0.5 * (Sig_j + Sig_j.T)
            Aj_list.append(Aj)
            bj_list.append(bj)
            Sig_list.append(Sig_j)
            th_list.append(Sig_j @ bj)
        iv_data = e3.build_iv_compressed(x, y, s2_hac, lag=5) if key[1] == "local" else None
        blocks[key] = dict(
            n=n, G=G, h=h, x=x, y=y, W=W_loc, s2_hac=s2_hac, s2_raw=s2_raw,
            Aj=Aj_list, bj=bj_list, Sig=Sig_list, th=th_list, iv=iv_data,
        )

    onset_row = FAULT_FRAME - 59  # = 141 (first causal prediction whose target frame >= FAULT_FRAME)
    # Normal evaluation exposure per flight: len(x)=441 frames = 8.82 s; 60 flights = 529.2 s = 0.147 h per drone
    flight_hours = (FRAMES - 59) * 0.02 / 3600.0

    rows = []
    print("Running online causal residual fault detection across all doses & models...", flush=True)
    for dose in DOSES_EVAL:
        for dev in BASE:
            for rep in REPS_EVAL:
                bt = blocks[(dev, "local", rep, dose)]
                oracle_bt = blocks[(dev, "local", rep, 100)]
                nt, Gt, ht, W_loc = bt["n"], bt["G"], bt["h"], bt["W"]
                s2t = bt["s2_hac"]

                # All 6 donors in pool (other 3 devices x {rich, no_yaw})
                sub_c = cases.query("target==@dev and rep==@rep and dose==@dose")
                donor_blks = [
                    blocks[(r.donor, r.relation, rep, 100 if r.relation == "rich" else 0)]
                    for r in sub_c.itertuples()
                ]

                G_all = Gt + sum(b["G"] for b in donor_blks)
                h_all = ht + sum(b["h"] for b in donor_blks)
                n_all = nt + sum(b["n"] for b in donor_blks)
                W_fed = e3.solve_local_ridge(G_all, h_all, n_all)
                W_prox = np.linalg.solve(Gt / nt + (RIDGE + OFFSET) * P, ht / nt + OFFSET * P @ W_fed)

                # Our IV-A-FedSysID (Multi-Avg & Multi-Sum) — 100% unsupervised!
                W_iv_avg = np.zeros((36, 3))
                W_iv_sum = np.zeros((36, 3))
                M_cnt = len(donor_blks)
                At_iv, bt_iv, st_iv = bt["iv"]
                for a in range(3):
                    At = bt["Aj"][a]
                    bt_vec = bt["bj"][a]
                    lam0_t = (nt * RIDGE / s2t[a]) * np.diag(P)
                    P_sum = At + np.diag(lam0_t)
                    r_sum = bt_vec.copy()
                    P_avg = At + np.diag(lam0_t)
                    r_avg = bt_vec.copy()
                    for b in donor_blks:
                        tau2 = e3.fit_tau2_iv_eb(At_iv[a], bt_iv[a], st_iv[a], b["Sig"][a], b["th"][a])
                        Om, rhs = e3.donor_omega_rhs(b["Aj"][a], b["bj"][a], tau2)
                        P_sum += Om
                        r_sum += rhs
                        P_avg += Om / M_cnt
                        r_avg += rhs / M_cnt
                    W_iv_sum[:, a] = np.linalg.solve(P_sum, r_sum)
                    W_iv_avg[:, a] = np.linalg.solve(P_avg, r_avg)

                models = {
                    "Local ARX": W_loc,
                    "FedAvg (All 6)": W_fed,
                    "FedProx (All 6)": W_prox,
                    "IV-A-Fed (Multi-Avg)": W_iv_avg,
                    "IV-A-Fed (Multi-Sum)": W_iv_sum,
                    "Oracle (Local 100%)": oracle_bt["W"],
                }

                # Evaluate residual detection on normal + 3 fault suites
                for mname, Wm in models.items():
                    # Strict training-only normalization scale (residual std on target's own 4 normal training flights)
                    tr_res = bt["y"] - np.einsum("fti,ia->fta", bt["x"], Wm)
                    sigma_tr = np.sqrt(np.mean(tr_res ** 2, axis=(0, 1))).clip(1e-5)

                    # Also compute training-only threshold (99.5% quantile of training EWMA scores * 1.5 safety margin)
                    for mode in ["3axis", "yaw"]:
                        tr_ewmas = np.concatenate([
                            causal_ewma_scores(bt["x"][fi], bt["y"][fi], Wm, sigma_tr, mode=mode)
                            for fi in range(len(bt["x"]))
                        ])
                        th_train = float(np.quantile(tr_ewmas, 0.995) * 1.5)

                        # Normal test flights
                        norm_scores_list = []
                        norm_peaks = []
                        norm_yaw_peaks = []
                        fa_train_flights = 0
                        fa_train_events = 0
                        fa_train_yaw_flights = 0
                        n_yaw_norm = 0
                        for (x_ev, y_ev, task) in eval_data[dev]["normal"]:
                            sc = causal_ewma_scores(x_ev, y_ev, Wm, sigma_tr, mode=mode)
                            norm_scores_list.append(sc)
                            pk = float(np.max(sc))
                            norm_peaks.append(pk)
                            if first_confirmed_idx(sc, th_train, 0) is not None:
                                fa_train_flights += 1
                            fa_train_events += count_alarm_events(sc, th_train)
                            if task in ("yaw", "mixed"):
                                n_yaw_norm += 1
                                norm_yaw_peaks.append(pk)
                                if first_confirmed_idx(sc, th_train, 0) is not None:
                                    fa_train_yaw_flights += 1

                        norm_peaks = np.array(norm_peaks)
                        # Matched 5% flight-level FAR threshold (strictly on normal flights)
                        # Wait: to match 3-frame confirmation, compute flight-level max of 3-frame rolling min!
                        norm_conf_peaks = np.array([
                            float(np.max(np.minimum.reduce([sc[:-2], sc[1:-1], sc[2:]])))
                            for sc in norm_scores_list
                        ])
                        th_far5 = float(np.quantile(norm_conf_peaks, 0.95))

                        far_train_pct = 100.0 * fa_train_flights / len(norm_peaks)
                        far_train_yaw_pct = 100.0 * fa_train_yaw_flights / max(n_yaw_norm, 1)
                        far_train_per_h = fa_train_events / (len(norm_peaks) * flight_hours)

                        # Evaluate each fault suite
                        for fsuite in ["motor1_loe15", "yawpair_loe10", "yaw_bias006"]:
                            f_post_peaks = []
                            det_far5 = 0
                            timely2s_far5 = 0
                            delays_far5 = []
                            det_train = 0
                            timely2s_train = 0
                            for (x_ev, y_ev, task) in eval_data[dev][fsuite]:
                                sc = causal_ewma_scores(x_ev, y_ev, Wm, sigma_tr, mode=mode)
                                conf_post = np.minimum.reduce([sc[onset_row:-2], sc[onset_row + 1:-1], sc[onset_row + 2:]])
                                f_post_peaks.append(float(np.max(conf_post)))

                                # Strict NEW post-onset confirmation (no pre-fault false alarm!)
                                pre_hit5 = first_confirmed_idx(sc[:onset_row], th_far5, 0)
                                post_hit5 = first_confirmed_idx(sc, th_far5, onset_row)
                                if pre_hit5 is None and post_hit5 is not None:
                                    det_far5 += 1
                                    delay_s = (post_hit5 - onset_row) * 0.02
                                    delays_far5.append(delay_s)
                                    if delay_s <= 2.0 + 1e-9:
                                        timely2s_far5 += 1

                                pre_hit_tr = first_confirmed_idx(sc[:onset_row], th_train, 0)
                                post_hit_tr = first_confirmed_idx(sc, th_train, onset_row)
                                if pre_hit_tr is None and post_hit_tr is not None:
                                    det_train += 1
                                    if (post_hit_tr - onset_row) * 0.02 <= 2.0 + 1e-9:
                                        timely2s_train += 1

                            n_f = len(f_post_peaks)
                            auroc = roc_auc_score(
                                np.r_[np.zeros(len(norm_conf_peaks)), np.ones(n_f)],
                                np.r_[norm_conf_peaks, f_post_peaks],
                            )
                            rows.append(dict(
                                dose=dose, device=dev, rep=rep, mode=mode, method=mname, fault=fsuite,
                                auroc=auroc,
                                recall_far5=100.0 * det_far5 / n_f,
                                timely2s_far5=100.0 * timely2s_far5 / n_f,
                                med_delay_far5=float(np.median(delays_far5)) if delays_far5 else np.nan,
                                far_train_pct=far_train_pct,
                                far_train_yaw_pct=far_train_yaw_pct,
                                far_train_per_h=far_train_per_h,
                                timely2s_train=100.0 * timely2s_train / n_f,
                            ))

    df = pd.DataFrame(rows)
    df.to_csv(SCRATCH / "exp4a_rflysim_fault_results.csv", index=False)

    # Print crystal-clear summary tables!
    m_order = [
        "Local ARX", "FedAvg (All 6)", "FedProx (All 6)",
        "IV-A-Fed (Multi-Avg)", "IV-A-Fed (Multi-Sum)", "Oracle (Local 100%)",
    ]

    for mode, label in [("3axis", "3-AXIS COMBINED RESIDUAL"), ("yaw", "YAW-AXIS RESIDUAL")]:
        print(f"\n==================== {label} ====================")
        sub_m = df[df["mode"] == mode]

        print("\n[A] Training-Calibrated Fixed Threshold -> Unseen Normal False Alarm Rate (by Target Dose)")
        print(f"{'Method':<22} | {'d0 FAR%':>7} {'d0 /h':>7} | {'d5 FAR%':>7} {'d5 /h':>7} | {'d10 FAR%':>8} {'d10 /h':>7} | {'d25 FAR%':>8} {'d25 /h':>7}")
        print("-" * 96)
        # Normal FAR is identical across fault suites, take fault=='motor1_loe15'
        sn = sub_m[sub_m.fault == "motor1_loe15"]
        for m in m_order:
            parts = []
            for d in DOSES_EVAL:
                g = sn[(sn.method == m) & (sn.dose == d)]
                parts.append(f"{g.far_train_pct.mean():6.1f}% {g.far_train_per_h.mean():6.1f}")
            print(f"{m:<22} | " + " | ".join(parts))

        print("\n[B] Matched 5% Normal-Flight FAR -> 2-Second Timely Fault Detection % & AUROC (Averaged over 3 Faults)")
        print(f"{'Method':<22} | {'d0 T2s%':>7} {'AUC':>5} | {'d5 T2s%':>7} {'AUC':>5} | {'d10 T2s%':>8} {'AUC':>5} | {'d25 T2s%':>8} {'AUC':>5} | {'ALL T2s%':>8} {'AUC':>5}")
        print("-" * 104)
        for m in m_order:
            parts = []
            for d in DOSES_EVAL:
                g = sub_m[(sub_m.method == m) & (sub_m.dose == d)]
                parts.append(f"{g.timely2s_far5.mean():6.1f}% {g.auroc.mean():.3f}")
            gall = sub_m[sub_m.method == m]
            parts.append(f"{gall.timely2s_far5.mean():7.1f}% {gall.auroc.mean():.3f}")
            print(f"{m:<22} | " + " | ".join(parts))

        print("\n[C] Per-Fault Breakdown at Matched 5% FAR (2s Timely Detection % / AUROC, averaged over all 4 doses)")
        print(f"{'Method':<22} | {'Motor1 LoE 15%':>18} | {'YawPair LoE 10%':>18} | {'YawGyro Bias 0.06':>18}")
        print("-" * 86)
        for m in m_order:
            parts = []
            for fs in ["motor1_loe15", "yawpair_loe10", "yaw_bias006"]:
                g = sub_m[(sub_m.method == m) & (sub_m.fault == fs)]
                parts.append(f"{g.timely2s_far5.mean():6.1f}% / {g.auroc.mean():.3f}   ")
            print(f"{m:<22} | " + " | ".join(parts))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
