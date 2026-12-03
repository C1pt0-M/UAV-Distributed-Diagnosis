"""
Experiment 6: Brutal 4-Part Stress-Test Battery to Deliberately Try to BREAK v0.1
===============================================================================
  --test 1 : 16-UAV Full-Parameter Heterogeneous Fleet (all 10 physical/ctrl params vary)
             + Dual-Axis Excitation Deficit (missing pitch & yaw) + Online Fault Detection
  --test 2 : Poisoned / Faulty / Byzantine Donor Attacks at dose = 0%, 5%, 10%, 25%
             (directly attacking Theorem 3's 0%-excitation blind spot!)
  --test 3 : Closed-Loop AR(1) Colored Sensor Noise (rho = 0.0 -> 0.95)
             & Lag-H Weak-Instrument Tradeoff (lag = 1, 3, 5, 8, 12)
  --test 4 : High-Maneuver Nonlinearity (2.5x aggressive flights) + Turbulent Wind Gusts
             (SysID degradation & Online Fault-Detection FAR explosion check)
"""
import argparse
import ctypes
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(r"D:\UAV-Distributed-Diagnosis")
V7_DIR = ROOT / "federated_sysid_pilot_v7"
PILOT_DIR = ROOT / "anisotropic_fedsysid_pilot_v1"
SCRATCH = Path(r"C:\Users\23119\.gemini\antigravity-cli\brain\401003b5-9a26-4e88-9bc2-c084d0d3bdfe\scratch")
SCRATCH.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(V7_DIR))
sys.path.insert(0, str(PILOT_DIR))
from arx import design, P, RIDGE, OFFSET  # noqa: E402
from config import CONFIG, BASE, TASKS  # noqa: E402
from native import ARCHIVE, trajectory  # noqa: E402
import iv_afedsysid as iv  # noqa: E402
import exp4a_rflysim_fault_loop as e4a  # noqa: E402

UAV_BLOCKS_SCALAR = [list(range(1, 36))]
UAV_BLOCKS_2GRP = [list(range(1, 16)), list(range(16, 36))]  # State A vs Input B
P_DIAG = iv.make_penalty_diag(36, unpenalized_intercept=True)
FRAMES = 500
FAULT_FRAME = 200


def compile_stress_dll(force=False):
    dll_path = SCRATCH / "plant_stress.dll"
    if force or not dll_path.exists():
        print("Compiling plant_stress.dll ...", flush=True)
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
                    str(PILOT_DIR / "plant_stress.cpp"),
                    "-o", str(dll_path),
                ],
                check=True,
            )
    dll = ctypes.CDLL(str(dll_path))
    arr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    dll.flight_stress.argtypes = [
        arr, arr, arr, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_double, arr,
    ]
    dll.flight_stress.restype = None
    return dll


def cfg10(cfg8, rp_gain=0.055, arm_scale=1.0):
    out = np.zeros(10, dtype=np.float64)
    out[:8] = cfg8
    out[8] = rp_gain
    out[9] = arm_scale
    return np.ascontiguousarray(out)


def sim_flight(dll, cfg, stress, task, seed, frames=FRAMES, amp_scale=1.0,
               dose_yaw=100, dose_pitch=100, dose_roll=100,
               fault_type=0, fault_frame=FAULT_FRAME, fault_mag=0.0):
    ref = trajectory(task, seed, frames).copy()
    ref[:, 0] *= amp_scale * (dose_roll / 100.0)
    ref[:, 1] *= amp_scale * (dose_pitch / 100.0)
    ref[:, 2] *= amp_scale * (dose_yaw / 100.0)
    ref[:, 3] *= amp_scale
    ref = np.ascontiguousarray(ref, dtype=np.float64)
    raw = np.empty((frames, 15), dtype=np.float64)
    dll.flight_stress(
        np.ascontiguousarray(cfg, dtype=np.float64),
        np.ascontiguousarray(stress, dtype=np.float64),
        ref, frames, int(seed) + 500000,
        int(fault_type), int(fault_frame), float(fault_mag), raw,
    )
    return raw


def build_node_block(raw_flights, lag_iv=5, need_iv=True):
    """Build exact sufficient statistics + HAC + (optional) Lag-H IV system from raw flights."""
    x, y = design(raw_flights)  # (F, T, 36), (F, T, 3)
    xf, yf = x.reshape(-1, 36), y.reshape(-1, 3)
    n = len(xf)
    G = xf.T @ xf
    h = xf.T @ yf
    W_loc = iv.solve_ridge(G, h, n, RIDGE, P_DIAG)
    res_list = [y[i] - x[i] @ W_loc for i in range(len(x))]
    s2_hac = iv.hac_variance_flights(res_list, L_nw=max(5, lag_iv))
    Aj_l, bj_l, Sig_l, th_l = [], [], [], []
    for a in range(3):
        Aj = G / s2_hac[a]
        bj = h[:, a] / s2_hac[a]
        l0 = (n * RIDGE / s2_hac[a]) * P_DIAG
        l0[0] = 1e-10
        Sj = np.linalg.inv(Aj + np.diag(l0))
        Sj = 0.5 * (Sj + Sj.T)
        Aj_l.append(Aj); bj_l.append(bj); Sig_l.append(Sj); th_l.append(Sj @ bj)
    iv_sys = None
    if need_iv:
        iv_sys = iv.build_iv_compressed(
            [x[i] for i in range(len(x))], [y[i] for i in range(len(y))],
            s2_hac, RIDGE, P_DIAG, lag=lag_iv,
        )
    # Naive (non-IV) target stats for comparison
    yy_raw = np.sum(yf ** 2, axis=0)
    st_raw = [float(yy_raw[a] / s2_hac[a]) for a in range(3)]
    return dict(
        n=n, G=G, h=h, x=x, y=y, W=W_loc, s2=s2_hac,
        Aj=Aj_l, bj=bj_l, Sig=Sig_l, th=th_l, iv=iv_sys, st_raw=st_raw,
    )


def fit_all_methods(bt, donor_blks, include_naive=False):
    """Fit Local, FedAvg, FedProx, IV-Scalar(Avg), IV-2Group(Avg), IV-2GrpSum (+ optional Naive-2Group)."""
    nt, Gt, ht, s2t = bt["n"], bt["G"], bt["h"], bt["s2"]
    At_iv, bt_iv, st_iv = bt["iv"]

    G_all = Gt + sum(b["G"] for b in donor_blks)
    h_all = ht + sum(b["h"] for b in donor_blks)
    n_all = nt + sum(b["n"] for b in donor_blks)
    W_loc = bt["W"]
    W_fed = iv.solve_ridge(G_all, h_all, n_all, RIDGE, P_DIAG)
    W_prox = np.linalg.solve(Gt / nt + (RIDGE + OFFSET) * P, ht / nt + OFFSET * P @ W_fed)

    W_sc = np.zeros((36, 3)); Sig_sc = np.zeros((3, 36, 36))
    W_2g = np.zeros((36, 3)); Sig_2g = np.zeros((3, 36, 36))
    W_2s = np.zeros((36, 3)); Sig_2s = np.zeros((3, 36, 36))
    W_nv = np.zeros((36, 3)) if include_naive else None

    for a in range(3):
        At, bt_v = bt["Aj"][a], bt["bj"][a]
        l0_t = (nt * RIDGE / s2t[a]) * P_DIAG
        it_sc, it_2g, it_nv = [], [], []
        for b in donor_blks:
            d_sc, _ = iv.fit_iv_eb_blocks(At_iv[a], bt_iv[a], st_iv[a], b["Sig"][a], b["th"][a], UAV_BLOCKS_SCALAR, P_DIAG)
            d_2g, _ = iv.fit_iv_eb_blocks(At_iv[a], bt_iv[a], st_iv[a], b["Sig"][a], b["th"][a], UAV_BLOCKS_2GRP, P_DIAG)
            it_sc.append(dict(Aj=b["Aj"][a], bj=b["bj"][a], delta_diag=d_sc))
            it_2g.append(dict(Aj=b["Aj"][a], bj=b["bj"][a], delta_diag=d_2g))
            if include_naive:
                d_nv, _ = iv.fit_iv_eb_blocks(At, bt_v, bt["st_raw"][a], b["Sig"][a], b["th"][a], UAV_BLOCKS_2GRP, P_DIAG)
                it_nv.append(dict(Aj=b["Aj"][a], bj=b["bj"][a], delta_diag=d_nv))
        W_sc[:, a], _, Sig_sc[a] = iv.anisotropic_federated_fusion(At, bt_v, l0_t, it_sc, "avg")
        W_2g[:, a], _, Sig_2g[a] = iv.anisotropic_federated_fusion(At, bt_v, l0_t, it_2g, "avg")
        W_2s[:, a], _, Sig_2s[a] = iv.anisotropic_federated_fusion(At, bt_v, l0_t, it_2g, "sum")
        if include_naive:
            W_nv[:, a], _, _ = iv.anisotropic_federated_fusion(At, bt_v, l0_t, it_nv, "avg")

    out = {
        "Local": (W_loc, None),
        "FedAvg": (W_fed, None),
        "FedProx": (W_prox, None),
        "IV-Scalar(Avg)": (W_sc, Sig_sc),
        "IV-2Group(Avg)": (W_2g, Sig_2g),
        "IV-2GrpSum": (W_2s, Sig_2s),
    }
    if include_naive:
        out["Naive-2Grp(NoIV)"] = (W_nv, None)
    return out


def eval_rmse_3axis(W, x_te, y_te):
    err = y_te - np.einsum("fti,ia->fta", x_te, W)
    return np.sqrt(np.mean(err ** 2, axis=(0, 1)))  # (3,)


def eval_fault_suite(Wm, Sm, x_tr, y_tr, norm_flights, fault_dict, mode="yaw"):
    tr_res = y_tr - np.einsum("fti,ia->fta", x_tr, Wm)
    s2_tr = np.mean(tr_res ** 2, axis=(0, 1)).clip(1e-10)
    tr_ew = np.concatenate([
        iv.causal_ewma_residual_score(x_tr[fi], y_tr[fi], Wm, s2_tr, Sm, mode=mode)
        for fi in range(len(x_tr))
    ])
    th_tr = float(np.quantile(tr_ew, 0.995) * 1.5)
    norm_scs = [iv.causal_ewma_residual_score(x, y, Wm, s2_tr, Sm, mode=mode) for (x, y) in norm_flights]
    far_tr = np.mean([e4a.first_confirmed_idx(sc, th_tr, 0) is not None for sc in norm_scs]) * 100.0
    norm_pks = np.array([float(np.max(np.minimum.reduce([sc[:-2], sc[1:-1], sc[2:]]))) for sc in norm_scs])
    th5 = float(np.quantile(norm_pks, 0.95))

    onset = FAULT_FRAME - 59
    t2s_all, auc_all, del_all = [], [], []
    for fname, flist in fault_dict.items():
        fpks, t2s_cnt = [], 0
        for (x, y) in flist:
            sc = iv.causal_ewma_residual_score(x, y, Wm, s2_tr, Sm, mode=mode)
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


# =============================================================================
# STRESS TEST 1: 16-UAV Full-Parameter Heterogeneous Fleet + Dual-Axis Deficit
# =============================================================================
def run_stress_test_1(dll):
    t0 = time.time()
    print("\n" + "=" * 96)
    print("STRESS TEST 1: 16-UAV Full-Parameter Heterogeneous Fleet + Multi-Axis Excitation Deficits")
    print("=" * 96, flush=True)
    rng = np.random.default_rng(20261203)
    N_UAV = 16
    # Generate 16 genuinely diverse UAVs (varying ALL 10 physical/controller parameters!)
    # 3 broad physical families (light/medium/heavy) + independent per-axis inertia & actuator jitter
    cfgs = []
    for i in range(N_UAV):
        fam = i % 3  # 0=light, 1=medium, 2=heavy
        mass_base = [1.22, 1.55, 1.95][fam]
        mass = mass_base * rng.uniform(0.92, 1.08)
        scale_J = mass / 1.515
        Jxx = 0.0211 * scale_J * rng.uniform(0.75, 1.30)
        Jyy = 0.0219 * scale_J * rng.uniform(0.75, 1.30)  # independent from Jxx!
        Izz = 0.0420 * scale_J * rng.uniform(0.70, 1.38)
        motorT = rng.uniform(0.018, 0.054)
        Ct = 1.681e-5 * rng.uniform(0.80, 1.25)
        Cm = 2.20e-7 * rng.uniform(0.65, 1.45)
        yaw_g = rng.uniform(0.10, 0.20)
        rp_g = rng.uniform(0.042, 0.068)
        arm_s = rng.uniform(0.88, 1.18)
        cfgs.append(np.array([mass, Jxx, Jyy, Izz, motorT, Ct, Cm, yaw_g, rp_g, arm_s], dtype=np.float64))

    zero_stress = np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    print(f"Simulating {N_UAV} full-parameter heterogeneous UAVs (rich donors, 3 target deficit regimes, test + faults)...", flush=True)

    # Pre-simulate per-UAV:
    # - rich donor pool (12 flights: 2 per task across all 6 tasks)
    # - partial donor pool (12 flights: no_yaw)
    # - target Regime 1A: no_yaw (12 flights: 3 each of hover, roll, pitch, no_yaw)
    # - target Regime 1B: DUAL-AXIS DEFICIT (12 flights: 6 hover + 6 roll — MISSING BOTH pitch & yaw!)
    # - target Regime 1C: weak 10% pitch & yaw (12 flights: 2 per task with dose_pitch=10, dose_yaw=10)
    # - unseen test flights: 18 flights (3 per task across all 6 tasks)
    donor_rich, donor_noyaw = [], []
    tgt_1a, tgt_1b, tgt_1c = [], [], []
    test_xy = []
    # For fault detection on first 8 UAVs under Regime 1B (dual-axis deficit!)
    fd_norm, fd_faults = {}, {}

    for u in range(N_UAV):
        cfg = cfgs[u]
        # Rich donor (12 flights)
        raws = [sim_flight(dll, cfg, zero_stress, task, 100000 + u * 1000 + ti * 20 + k)
                for ti, task in enumerate(TASKS) for k in range(2)]
        raws = np.stack(raws)
        assert np.isfinite(raws).all() and np.max(np.abs(raws[:, :, :3])) < 15.0, f"Unstable UAV {u}"
        donor_rich.append(build_node_block(raws, lag_iv=5, need_iv=False))

        # Partial no_yaw donor (12 flights)
        raws = [sim_flight(dll, cfg, zero_stress, task, 150000 + u * 1000 + ti * 20 + k)
                for ti, task in enumerate(["hover", "roll", "pitch", "no_yaw"]) for k in range(3)]
        donor_noyaw.append(build_node_block(np.stack(raws), lag_iv=5, need_iv=False))

        # Target 1A: no_yaw (0% yaw)
        raws = [sim_flight(dll, cfg, zero_stress, task, 200000 + u * 1000 + ti * 20 + k)
                for ti, task in enumerate(["hover", "roll", "pitch", "no_yaw"]) for k in range(3)]
        tgt_1a.append(build_node_block(np.stack(raws), lag_iv=5, need_iv=True))

        # Target 1B: DUAL-AXIS DEFICIT (roll + hover ONLY -> 0% pitch AND 0% yaw!)
        raws = [sim_flight(dll, cfg, zero_stress, task, 250000 + u * 1000 + ti * 20 + k)
                for ti, task in enumerate(["hover", "roll"]) for k in range(6)]
        tgt_1b.append(build_node_block(np.stack(raws), lag_iv=5, need_iv=True))

        # Target 1C: weak 10% pitch & yaw
        raws = [sim_flight(dll, cfg, zero_stress, task, 300000 + u * 1000 + ti * 20 + k,
                           dose_pitch=10, dose_yaw=10)
                for ti, task in enumerate(TASKS) for k in range(2)]
        tgt_1c.append(build_node_block(np.stack(raws), lag_iv=5, need_iv=True))

        # Unseen test suite (18 flights = 3 per task across all 6 tasks)
        raws = [sim_flight(dll, cfg, zero_stress, task, 400000 + u * 1000 + ti * 20 + k)
                for ti, task in enumerate(TASKS) for k in range(3)]
        xt, yt = design(np.stack(raws))
        test_xy.append((xt, yt))

        if u < 8:
            # 24 normal unseen flights + 18 each of 4 multi-axis faults
            nlist = []
            for ti, task in enumerate(TASKS):
                for k in range(4):
                    r = sim_flight(dll, cfg, zero_stress, task, 500000 + u * 1000 + ti * 20 + k)
                    x1, y1 = design(r[None])
                    nlist.append((x1[0], y1[0]))
            fd_norm[u] = nlist
            fd_faults[u] = {}
            for fname, ftype, fmag in [
                ("motor1_loe15", 1, 0.15),
                ("yawpair_loe10", 2, 0.10),
                ("pitchpair_loe15", 5, 0.15),
                ("yaw_bias006", 3, 0.06),
            ]:
                flist = []
                for ti, task in enumerate(TASKS):
                    for k in range(3):
                        r = sim_flight(dll, cfg, zero_stress, task, 600000 + u * 10000 + ftype * 1000 + ti * 20 + k,
                                       fault_type=ftype, fault_frame=FAULT_FRAME, fault_mag=fmag)
                        x1, y1 = design(r[None])
                        flist.append((x1[0], y1[0]))
                fd_faults[u][fname] = flist

    # Evaluate across all 16 target UAVs for each regime (each target sees 15 other donors: 10 rich + 5 no_yaw)
    for rname, tgt_list in [
        ("1A: 0% Yaw Deficit (15 donors: 10 rich + 5 no_yaw)", tgt_1a),
        ("1B: DUAL-AXIS Deficit (0% Pitch & 0% Yaw! 15 donors)", tgt_1b),
        ("1C: Weak 10% Pitch & Yaw (15 donors)", tgt_1c),
    ]:
        rows = []
        for u in range(N_UAV):
            others = [j for j in range(N_UAV) if j != u]
            dblks = [donor_rich[j] if idx < 10 else donor_noyaw[j] for idx, j in enumerate(others)]
            models = fit_all_methods(tgt_list[u], dblks, include_naive=True)
            xt, yt = test_xy[u]
            loc_r = eval_rmse_3axis(models["Local"][0], xt, yt)
            for mname, (Wm, Sm) in models.items():
                rm = eval_rmse_3axis(Wm, xt, yt)
                rows.append(dict(
                    uav=u, method=mname,
                    rp=rm[0], rq=rm[1], rr=rm[2], rmean=float(np.mean(rm)),
                    gain_p=(loc_r[0] - rm[0]) * 1000, gain_q=(loc_r[1] - rm[1]) * 1000,
                    gain_r=(loc_r[2] - rm[2]) * 1000, gain_m=(np.mean(loc_r) - np.mean(rm)) * 1000,
                    neg_p=int(rm[0] > loc_r[0]), neg_q=int(rm[1] > loc_r[1]),
                    neg_r=int(rm[2] > loc_r[2]), neg_m=int(np.mean(rm) > np.mean(loc_r)),
                ))
        df = pd.DataFrame(rows)
        print(f"\n--- {rname} ---")
        print(f"{'Method':<18s} | {'p RMSE':>7s} {'q RMSE':>7s} {'r RMSE':>7s} | {'3Ax Gain':>9s} | {'Neg% (p / q / r / 3Ax)':>22s}")
        for m in ["Local", "FedAvg", "FedProx", "Naive-2Grp(NoIV)", "IV-Scalar(Avg)", "IV-2Group(Avg)", "IV-2GrpSum"]:
            s = df[df.method == m]
            print(f"{m:<18s} | {s.rp.mean():7.5f} {s.rq.mean():7.5f} {s.rr.mean():7.5f} | "
                  f"{s.gain_m.mean():+8.2f}m | {s.neg_p.mean()*100:4.0f}% / {s.neg_q.mean()*100:4.0f}% / {s.neg_r.mean()*100:4.0f}% / {s.neg_m.mean()*100:4.0f}%")

    # Fault detection under the harshest Regime 1B (Dual-Axis 0% Pitch & 0% Yaw Deficit!) on U00..U07
    print("\n--- 1B Fault Detection (3-Axis Residual under DUAL-AXIS 0% Pitch & 0% Yaw Deficit, U00..U07) ---")
    fd_rows = []
    for u in range(8):
        others = [j for j in range(N_UAV) if j != u]
        dblks = [donor_rich[j] if idx < 10 else donor_noyaw[j] for idx, j in enumerate(others)]
        models = fit_all_methods(tgt_1b[u], dblks, include_naive=False)
        bt = tgt_1b[u]
        for mname, (Wm, Sm) in models.items():
            # Also check IV-2Group without uncertainty
            res = eval_fault_suite(Wm, Sm, bt["x"], bt["y"], fd_norm[u], fd_faults[u], mode="3axis")
            res["method"] = mname
            fd_rows.append(res)
            if mname == "IV-2Group(Avg)":
                res0 = eval_fault_suite(Wm, None, bt["x"], bt["y"], fd_norm[u], fd_faults[u], mode="3axis")
                res0["method"] = "IV-2Group(ConstV)"
                fd_rows.append(res0)
    fdf = pd.DataFrame(fd_rows)
    print(f"{'Method':<18s} | {'FAR_tr':>7s} | {'T2s@5%':>7s} | {'AUROC':>6s} | {'Delay':>6s}")
    for m in ["Local", "FedAvg", "FedProx", "IV-2Group(ConstV)", "IV-Scalar(Avg)", "IV-2Group(Avg)", "IV-2GrpSum"]:
        s = fdf[fdf.method == m]
        print(f"{m:<18s} | {s.far_tr.mean():6.1f}% | {s.t2s.mean():6.1f}% | {s.auc.mean():6.3f} | {s.delay.median():5.2f}s")
    print(f"[Stress Test 1 finished in {time.time()-t0:.1f}s]", flush=True)


# =============================================================================
# STRESS TEST 2: Poisoned / Faulty / Byzantine Donor Attacks (Theorem 3 Blind Spot!)
# =============================================================================
def run_stress_test_2(dll):
    t0 = time.time()
    print("\n" + "=" * 96)
    print("STRESS TEST 2: Poisoned / Faulty / Byzantine Donor Attacks at dose = 0%, 5%, 10%, 25%")
    print("=" * 96, flush=True)
    zero_stress = np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    DOSES = [0, 5, 10, 25]
    REPS = [0, 1, 2]  # 3 reps x 4 devices = 12 trials per (attack, dose)

    # Pre-simulate T1-T4 clean rich donors, no_yaw donors, targets across doses, unseen test flights
    d_rich, d_noyaw, t_blks, te_xy = {}, {}, {}, {}
    for di, dev in enumerate(BASE):
        c10 = cfg10(CONFIG[dev])
        raws_te = [sim_flight(dll, c10, zero_stress, task, 700000 + di * 1000 + ti * 20 + k)
                   for ti, task in enumerate(TASKS) for k in range(3)]
        te_xy[dev] = design(np.stack(raws_te))
        for rep in REPS:
            raws_r = [sim_flight(dll, c10, zero_stress, task, 710000 + di * 10000 + rep * 1000 + ti * 20 + k)
                      for ti, task in enumerate(TASKS) for k in range(2)]
            d_rich[(dev, rep)] = build_node_block(np.stack(raws_r), need_iv=False)
            raws_n = [sim_flight(dll, c10, zero_stress, task, 720000 + di * 10000 + rep * 1000 + ti * 20 + k)
                      for ti, task in enumerate(["hover", "roll", "pitch", "no_yaw"]) for k in range(3)]
            d_noyaw[(dev, rep)] = build_node_block(np.stack(raws_n), need_iv=False)
            for dose in DOSES:
                raws_t = [sim_flight(dll, c10, zero_stress, task, 730000 + di * 10000 + rep * 1000 + dose * 100 + ti * 10 + k,
                                     dose_yaw=dose)
                          for ti, task in enumerate(TASKS) for k in range(2)]
                t_blks[(dev, rep, dose)] = build_node_block(np.stack(raws_t), need_iv=True)

    # Construct poisoned donors for each (target dev, rep):
    # Attack 2A: Stealthy Yaw-Inverted Donor (IDENTICAL roll/pitch to target, yaw torque = -1.0x inverted!)
    # Attack 2B: Stealthy 3x-Cm Donor (IDENTICAL roll/pitch to target, Cm = 3.0x!)
    # Attack 2C: Faulty Donor in Training (40% yaw-pair degradation during training, yaw_mix_scale = 0.60)
    # Attack 2D: Byzantine 2-Poisoned Fleet (2 of 6 rich donors have 3x Cm + 3x inflated sample count!)
    def make_poison_block(dev, rep, kind, seed_off=0):
        c = cfg10(CONFIG[dev]).copy()
        st = zero_stress.copy()
        if kind == "yaw_flip":
            st[4] = -1.0
        elif kind == "cm_3x":
            c[6] *= 3.0
        elif kind == "degraded_40":
            st[4] = 0.60
        raws = [sim_flight(dll, c, st, task, 780000 + seed_off + rep * 1000 + ti * 20 + k)
                for ti, task in enumerate(TASKS) for k in range(2)]
        blk = build_node_block(np.stack(raws), need_iv=False)
        if kind == "byz_inflated":
            # Inflate precision 3x (rogue node lying about sample count!)
            blk["G"] = blk["G"] * 3.0
            blk["h"] = blk["h"] * 3.0
            blk["n"] = blk["n"] * 3
            blk["Aj"] = [a * 3.0 for a in blk["Aj"]]
            blk["bj"] = [b * 3.0 for b in blk["bj"]]
            blk["Sig"] = [s / 3.0 for s in blk["Sig"]]
        return blk

    attacks = [
        ("Clean (0 poison, 6 normal donors)", []),
        ("2A: +1 Stealthy Yaw-INVERTED Donor (identical p/q, -1x yaw!)", ["yaw_flip"]),
        ("2B: +1 Stealthy 3x-Cm Donor (identical p/q, 3x yaw torque)", ["cm_3x"]),
        ("2C: +2 Faulty Donors (40% yaw-pair LoE during training)", ["degraded_40", "degraded_40"]),
        ("2D: +2 Byzantine 3x-Cm + 3x-Precision-Inflated Donors", ["cm_3x", "cm_3x"]),
    ]

    for aname, pkinds in attacks:
        rows = []
        for di, dev in enumerate(BASE):
            xt, yt = te_xy[dev]
            others = [o for o in BASE if o != dev]
            for rep in REPS:
                base_donors = [d_rich[(o, rep)] for o in others] + [d_noyaw[(o, rep)] for o in others]
                p_donors = []
                for pi, pk in enumerate(pkinds):
                    blk = make_poison_block(dev, rep, pk, seed_off=di * 10000 + pi * 3333)
                    if aname.startswith("2D"):
                        blk["G"] = blk["G"] * 3.0; blk["h"] = blk["h"] * 3.0; blk["n"] = blk["n"] * 3
                        blk["Aj"] = [a * 3.0 for a in blk["Aj"]]
                        blk["bj"] = [b * 3.0 for b in blk["bj"]]
                        blk["Sig"] = [s / 3.0 for s in blk["Sig"]]
                    p_donors.append(blk)
                dblks = base_donors + p_donors
                for dose in DOSES:
                    models = fit_all_methods(t_blks[(dev, rep, dose)], dblks, include_naive=False)
                    loc_r = eval_rmse_3axis(models["Local"][0], xt, yt)[2]
                    for mname, (Wm, _) in models.items():
                        yr = eval_rmse_3axis(Wm, xt, yt)[2]
                        rows.append(dict(
                            dose=dose, method=mname, yaw_rmse=yr,
                            gain=(loc_r - yr) * 1000.0, neg=int(yr > loc_r),
                        ))
        df = pd.DataFrame(rows)
        print(f"\n--- {aname} ---")
        print(f"{'Method':<16s} | {'d0 Gain (RMSE)':>18s} | {'d5 Gain':>8s} | {'d10 Gain':>8s} | {'d25 Gain':>8s} | {'d0 Neg%':>7s} | {'ALL Neg%':>8s}")
        for m in ["Local", "FedAvg", "FedProx", "IV-Scalar(Avg)", "IV-2Group(Avg)", "IV-2GrpSum"]:
            s = df[df.method == m]
            s0 = s[s.dose == 0]; s5 = s[s.dose == 5]; s10 = s[s.dose == 10]; s25 = s[s.dose == 25]
            print(f"{m:<16s} | {s0.gain.mean():+6.2f}m ({s0.yaw_rmse.mean():.4f}) | "
                  f"{s5.gain.mean():+7.2f}m | {s10.gain.mean():+7.2f}m | {s25.gain.mean():+7.2f}m | "
                  f"{s0.neg.mean()*100:6.1f}% | {s.neg.mean()*100:7.1f}%")
    print(f"[Stress Test 2 finished in {time.time()-t0:.1f}s]", flush=True)


# =============================================================================
# STRESS TEST 3: Closed-Loop Colored Sensor Noise (rho = 0.0 -> 0.95) & Lag-H Tradeoff
# =============================================================================
def run_stress_test_3(dll):
    t0 = time.time()
    print("\n" + "=" * 96)
    print("STRESS TEST 3: Closed-Loop AR(1) Colored Sensor Noise (rho = 0.0 -> 0.95) & Lag-H Tradeoff")
    print("=" * 96, flush=True)
    RHOS = [0.0, 0.3, 0.6, 0.85, 0.95]
    LAGS = [1, 3, 5, 8, 12]
    CSTD = 0.018  # realistic MEMS correlated gyro noise std [rad/s]

    # Part 3A: Direct IV chi2 diagnostic: T1->T1 (matched, dose=0%) vs T2->T1 (mismatched, dose=15%)
    print("\n--- Part 3A: IV Chi-Sq Diagnostic (d=36) on T1->T1 [dose=0% Matched] vs T2->T1 [dose=15% Mismatched] ---")
    print("Ideal: Matched T1->T1 stays near noise floor (~15-40); Mismatched T2->T1 stays huge (>100)!")
    c_t1 = cfg10(CONFIG["T1"])
    c_t2 = cfg10(CONFIG["T2"])
    # Clean physical donor parameters from low-noise rich flights
    st_clean = np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    r_d1 = np.stack([sim_flight(dll, c_t1, st_clean, task, 800000 + ti * 20 + k)
                     for ti, task in enumerate(TASKS) for k in range(3)])
    r_d2 = np.stack([sim_flight(dll, c_t2, st_clean, task, 805000 + ti * 20 + k)
                     for ti, task in enumerate(TASKS) for k in range(3)])
    b_d1 = build_node_block(r_d1, need_iv=False)
    b_d2 = build_node_block(r_d2, need_iv=False)

    print(f"{'rho':>5s} | " + " | ".join(f"L={L:2d} (Mat / Mis)" for L in LAGS))
    for rho in RHOS:
        st_c = np.array([rho, CSTD, 0.0, 0.0, 1.0], dtype=np.float64)
        r_t0 = np.stack([sim_flight(dll, c_t1, st_c, task, 810000 + int(rho * 100) * 100 + ti * 20 + k, dose_yaw=0)
                         for ti, task in enumerate(TASKS) for k in range(2)])
        r_t15 = np.stack([sim_flight(dll, c_t1, st_c, task, 820000 + int(rho * 100) * 100 + ti * 20 + k, dose_yaw=15)
                          for ti, task in enumerate(TASKS) for k in range(2)])
        x0, y0 = design(r_t0); x15, y15 = design(r_t15)
        cells = []
        for L in LAGS:
            bt0 = build_node_block(r_t0, lag_iv=L, need_iv=True)
            bt15 = build_node_block(r_t15, lag_iv=L, need_iv=True)
            # Compute IV residual chi2 = ||Y_tilde - X_tilde theta_j||^2 / s2_hac for yaw (a=2)
            A0, b0, s0 = bt0["iv"][0][2], bt0["iv"][1][2], bt0["iv"][2][2]
            th1 = b_d1["th"][2]
            chi_mat = max(0.0, float(s0 - 2.0 * (b0 @ th1) + th1 @ (A0 @ th1)))
            A15, b15, s15 = bt15["iv"][0][2], bt15["iv"][1][2], bt15["iv"][2][2]
            th2 = b_d2["th"][2]
            chi_mis = max(0.0, float(s15 - 2.0 * (b15 @ th2) + th2 @ (A15 @ th2)))
            cells.append(f"{chi_mat:6.1f}/{chi_mis:6.1f}")
        print(f"{rho:5.2f} | " + " | ".join(cells))

    # Part 3B: Full T1-T4 SysID under colored noise (rho = 0.0, 0.6, 0.85, 0.95) at dose = 0%, 10%, 25%
    print("\n--- Part 3B: Full T1-T4 Yaw RMSE & Gain under Closed-Loop Colored Noise (cstd=0.018 rad/s) ---")
    # Clean noise-free test ground truth
    te_clean = {}
    for di, dev in enumerate(BASE):
        c = cfg10(CONFIG[dev])
        raws = [sim_flight(dll, c, st_clean, task, 830000 + di * 1000 + ti * 20 + k)
                for ti, task in enumerate(TASKS) for k in range(3)]
        te_clean[dev] = design(np.stack(raws))

    for rho in [0.0, 0.6, 0.85, 0.95]:
        st_c = np.array([rho, CSTD, 0.0, 0.0, 1.0], dtype=np.float64)
        # Donors also suffer the same colored sensor noise!
        dr, dn = {}, {}
        for di, dev in enumerate(BASE):
            c = cfg10(CONFIG[dev])
            raws_r = [sim_flight(dll, c, st_c, task, 840000 + int(rho * 100) * 500 + di * 100 + ti * 10 + k)
                      for ti, task in enumerate(TASKS) for k in range(2)]
            dr[dev] = build_node_block(np.stack(raws_r), lag_iv=5, need_iv=False)
            raws_n = [sim_flight(dll, c, st_c, task, 850000 + int(rho * 100) * 500 + di * 100 + ti * 10 + k)
                      for ti, task in enumerate(["hover", "roll", "pitch", "no_yaw"]) for k in range(3)]
            dn[dev] = build_node_block(np.stack(raws_n), lag_iv=5, need_iv=False)

        rows = []
        for di, dev in enumerate(BASE):
            c = cfg10(CONFIG[dev])
            xt, yt = te_clean[dev]
            others = [o for o in BASE if o != dev]
            dblks = [dr[o] for o in others] + [dn[o] for o in others]
            for dose in [0, 10, 25]:
                raws_t = np.stack([
                    sim_flight(dll, c, st_c, task, 860000 + int(rho * 100) * 500 + di * 100 + dose * 10 + ti * 2 + k,
                               dose_yaw=dose)
                    for ti, task in enumerate(TASKS) for k in range(2)
                ])
                bt5 = build_node_block(raws_t, lag_iv=5, need_iv=True)
                bt10 = build_node_block(raws_t, lag_iv=10, need_iv=True)
                m5 = fit_all_methods(bt5, dblks, include_naive=True)
                m10 = fit_all_methods(bt10, dblks, include_naive=False)
                loc_r = eval_rmse_3axis(m5["Local"][0], xt, yt)[2]
                for tag, Wm in [
                    ("Local", m5["Local"][0]),
                    ("FedAvg", m5["FedAvg"][0]),
                    ("Naive-2Grp(NoIV)", m5["Naive-2Grp(NoIV)"][0]),
                    ("IV-2Grp(L=5)", m5["IV-2Group(Avg)"][0]),
                    ("IV-2Grp(L=10)", m10["IV-2Group(Avg)"][0]),
                    ("IV-2GrpSum(L=5)", m5["IV-2GrpSum"][0]),
                ]:
                    yr = eval_rmse_3axis(Wm, xt, yt)[2]
                    rows.append(dict(dose=dose, method=tag, rmse=yr, gain=(loc_r - yr) * 1000.0, neg=int(yr > loc_r)))
        df = pd.DataFrame(rows)
        print(f"\n[Colored Noise rho = {rho:.2f}]")
        print(f"{'Method':<18s} | {'d0 Gain (RMSE)':>18s} | {'d10 Gain':>9s} | {'d25 Gain':>9s} | {'Neg%':>6s}")
        for m in ["Local", "FedAvg", "Naive-2Grp(NoIV)", "IV-2Grp(L=5)", "IV-2Grp(L=10)", "IV-2GrpSum(L=5)"]:
            s = df[df.method == m]
            s0 = s[s.dose == 0]; s10 = s[s.dose == 10]; s25 = s[s.dose == 25]
            print(f"{m:<18s} | {s0.gain.mean():+6.2f}m ({s0.rmse.mean():.4f}) | "
                  f"{s10.gain.mean():+8.2f}m | {s25.gain.mean():+8.2f}m | {s.neg.mean()*100:5.1f}%")
    print(f"[Stress Test 3 finished in {time.time()-t0:.1f}s]", flush=True)


# =============================================================================
# STRESS TEST 4: High-Maneuver Nonlinearity (2.5x Aggressive) + Turbulent Wind Gusts
# =============================================================================
def run_stress_test_4(dll):
    t0 = time.time()
    print("\n" + "=" * 96)
    print("STRESS TEST 4: 2.5x Aggressive Nonlinear Maneuvers + Turbulent Wind Gusts (6 +/- 3 m/s)")
    print("=" * 96, flush=True)
    st_calm = np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    st_wind = np.array([0.0, 0.0, 6.0, 3.0, 1.0], dtype=np.float64)

    # Train in calm normal maneuvers (1x), test in:
    #  (A) Calm 1.0x (baseline reference)
    #  (B) Windy 1.0x (6 m/s mean + 3 m/s OU gusts)
    #  (C) Aggressive 2.5x + Wind (strong nonlinear cross-coupling + actuator near-saturation + wind!)
    dr, dn, bt_d0, bt_d25 = {}, {}, {}, {}
    for di, dev in enumerate(BASE):
        c = cfg10(CONFIG[dev])
        dr[dev] = build_node_block(np.stack([
            sim_flight(dll, c, st_calm, task, 900000 + di * 1000 + ti * 20 + k)
            for ti, task in enumerate(TASKS) for k in range(2)
        ]), need_iv=False)
        dn[dev] = build_node_block(np.stack([
            sim_flight(dll, c, st_calm, task, 905000 + di * 1000 + ti * 20 + k)
            for ti, task in enumerate(["hover", "roll", "pitch", "no_yaw"]) for k in range(3)
        ]), need_iv=False)
        bt_d0[dev] = build_node_block(np.stack([
            sim_flight(dll, c, st_calm, task, 910000 + di * 1000 + ti * 20 + k, dose_yaw=0)
            for ti, task in enumerate(TASKS) for k in range(2)
        ]), need_iv=True)
        bt_d25[dev] = build_node_block(np.stack([
            sim_flight(dll, c, st_calm, task, 915000 + di * 1000 + ti * 20 + k, dose_yaw=25)
            for ti, task in enumerate(TASKS) for k in range(2)
        ]), need_iv=True)

    envs = [
        ("Env A: Calm 1.0x (Reference)", st_calm, 1.0),
        ("Env B: Turbulent Wind (6 +/- 3 m/s), 1.0x", st_wind, 1.0),
        ("Env C: Aggressive 2.5x Nonlinear + Wind (6 +/- 3 m/s)", st_wind, 2.5),
    ]

    for ename, st_env, amp in envs:
        # Simulate unseen test normal + fault flights in this environment
        rows_sys, rows_fd = [], []
        max_rate_seen = 0.0
        for di, dev in enumerate(BASE):
            c = cfg10(CONFIG[dev])
            norm_list, raw_norm = [], []
            for ti, task in enumerate(TASKS):
                for k in range(5):
                    r = sim_flight(dll, c, st_env, task, 920000 + di * 1000 + ti * 20 + k, amp_scale=amp)
                    max_rate_seen = max(max_rate_seen, float(np.max(np.abs(r[:, :3]))))
                    raw_norm.append(r)
                    x1, y1 = design(r[None])
                    norm_list.append((x1[0], y1[0]))
            xt, yt = design(np.stack(raw_norm))

            fdict = {}
            for fname, ftype, fmag in [("motor1_loe15", 1, 0.15), ("yawpair_loe10", 2, 0.10), ("yaw_bias006", 3, 0.06)]:
                flist = []
                for ti, task in enumerate(TASKS):
                    for k in range(3):
                        r = sim_flight(dll, c, st_env, task, 930000 + di * 10000 + ftype * 1000 + ti * 20 + k,
                                       amp_scale=amp, fault_type=ftype, fault_frame=FAULT_FRAME, fault_mag=fmag)
                        x1, y1 = design(r[None])
                        flist.append((x1[0], y1[0]))
                fdict[fname] = flist

            others = [o for o in BASE if o != dev]
            dblks = [dr[o] for o in others] + [dn[o] for o in others]
            for dtag, bt in [("d0", bt_d0[dev]), ("d25", bt_d25[dev])]:
                models = fit_all_methods(bt, dblks, include_naive=False)
                loc_r = eval_rmse_3axis(models["Local"][0], xt, yt)
                for mname, (Wm, Sm) in models.items():
                    rm = eval_rmse_3axis(Wm, xt, yt)
                    rows_sys.append(dict(dose=dtag, method=mname, r3=float(np.mean(rm)), ry=rm[2],
                                         gy=(loc_r[2] - rm[2]) * 1000.0))
                    fd_y = eval_fault_suite(Wm, Sm, bt["x"], bt["y"], norm_list, fdict, mode="yaw")
                    fd_y.update(dose=dtag, method=mname, mode="yaw")
                    rows_fd.append(fd_y)
                    fd_3 = eval_fault_suite(Wm, Sm, bt["x"], bt["y"], norm_list, fdict, mode="3axis")
                    fd_3.update(dose=dtag, method=mname, mode="3axis")
                    rows_fd.append(fd_3)

        df_s = pd.DataFrame(rows_sys)
        df_f = pd.DataFrame(rows_fd)
        print(f"\n--- {ename} (peak |gyro| = {max_rate_seen:.2f} rad/s = {np.degrees(max_rate_seen):.0f} deg/s) ---")
        print(f"{'Method':<16s} | {'d0 YawRMSE':>10s} {'3AxRMSE':>8s} | {'Yaw FAR_tr(d0/d25)':>18s} | {'Yaw T2s/AUC':>13s} | {'3Ax FAR_tr(d0)':>14s} | {'3Ax T2s/AUC':>13s}")
        for m in ["Local", "FedAvg", "IV-Scalar(Avg)", "IV-2Group(Avg)", "IV-2GrpSum"]:
            s0 = df_s[(df_s.method == m) & (df_s.dose == "d0")]
            fy0 = df_f[(df_f["method"] == m) & (df_f["mode"] == "yaw") & (df_f["dose"] == "d0")]
            fy25 = df_f[(df_f["method"] == m) & (df_f["mode"] == "yaw") & (df_f["dose"] == "d25")]
            fya = df_f[(df_f["method"] == m) & (df_f["mode"] == "yaw")]
            f30 = df_f[(df_f["method"] == m) & (df_f["mode"] == "3axis") & (df_f["dose"] == "d0")]
            f3a = df_f[(df_f["method"] == m) & (df_f["mode"] == "3axis")]
            print(f"{m:<16s} | {s0.ry.mean():10.5f} {s0.r3.mean():8.5f} | "
                  f"{fy0.far_tr.mean():7.1f}% / {fy25.far_tr.mean():6.1f}% | "
                  f"{fya.t2s.mean():5.1f}% / {fya.auc.mean():.3f} | "
                  f"{f30.far_tr.mean():13.1f}% | "
                  f"{f3a.t2s.mean():5.1f}% / {f3a.auc.mean():.3f}")
    print(f"[Stress Test 4 finished in {time.time()-t0:.1f}s]", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="all", choices=["1", "2", "3", "4", "all"])
    ap.add_argument("--recompile", action="store_true")
    args = ap.parse_args()

    dll = compile_stress_dll(force=args.recompile)
    with threadpool_limits(limits=1):
        if args.test in ("1", "all"):
            run_stress_test_1(dll)
        if args.test in ("2", "all"):
            run_stress_test_2(dll)
        if args.test in ("3", "all"):
            run_stress_test_3(dll)
        if args.test in ("4", "all"):
            run_stress_test_4(dll)


if __name__ == "__main__":
    main()
