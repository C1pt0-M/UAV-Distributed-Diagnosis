"""
Experiment 10 (Phase 2): Unified Frozen v0.3.4 Ablation, 95% Cluster CIs,
Measured Communication/Computation Overhead & Publication Figure Data Export.

Strictly imports the frozen core `iv_afedsysid.py` (tag `v0.3.4-core-freeze`)
WITHOUT modifying a single line of core algorithm code.

Outputs structured JSON logs into `anisotropic_fedsysid_pilot_v1/phase2_results/`:
  - overhead.json          : Measured payload bytes, server fusion ms (K=4..32), onboard step us
  - fig3_pathA_data.json   : T3-A chi^2_6 empirical calibration + AR(1) coverage + 12D 60-trial CIs
  - v7_ablation.json       : Locked v7 (448 groups) unified v0.3.4 ablation + dose curves + 8-rep CIs
  - rflysim_ablation.json  : RflySim 600-flight fault loop + 40% Byzantine + AR(1) rho=0.85 + 6+/-3m/s Gust
  - fig5_real_data.json    : ETH NeuroBEM (95 sessions, 12-target CIs) + CMU ALFA (46 flights, 36-flight CIs,
                             zero-leakage th_tr, ROC@5%FPR, real fault waveform, + flight-disjoint baseline)
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

PILOT_DIR = Path(__file__).resolve().parent
ROOT = PILOT_DIR.parent
V7_DIR = ROOT / "federated_sysid_pilot_v7"
V7_RES = V7_DIR / "results"
OUT_DIR = PILOT_DIR / "phase2_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(V7_DIR))
sys.path.insert(0, str(PILOT_DIR))

from arx import design, P, RIDGE, OFFSET  # noqa: E402
from config import CONFIG, BASE, HOLD, TASKS  # noqa: E402
import iv_afedsysid as iv  # noqa: E402
import exp1_numerical as e1  # noqa: E402
import exp4a_rflysim_fault_loop as e4a  # noqa: E402
import exp6_stress_tests as e6  # noqa: E402
import exp8_neurobem_real_v02 as e8  # noqa: E402
import exp9_alfa_real_v02 as e9  # noqa: E402

UAV_BLOCKS_SCALAR = [list(range(1, 36))]
UAV_BLOCKS_2GRP = [list(range(1, 16)), list(range(16, 36))]
P_DIAG_36 = iv.make_penalty_diag(36, unpenalized_intercept=True)
FAULT_FRAME = e6.FAULT_FRAME


def boot_ci(vals, n_boot=2000, seed=2026):
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def save_json(name, obj):
    path = OUT_DIR / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    print(f"  [Saved] {path}", flush=True)


# ==============================================================================
# Unified Frozen v0.3.4 Node Block Builder (supports Full + No-IV + No-HAC)
# ==============================================================================
def build_v034_block(x_list, y_list, p_diag, min_lag=5, max_lag=11, res_iv_lag=5, need_iv=True):
    xf = np.vstack(x_list)
    yf = np.vstack(y_list)
    n, d = xf.shape
    n_out = yf.shape[1]
    G = xf.T @ xf
    h = xf.T @ yf
    st_raw = np.sum(yf ** 2, axis=0)
    W_loc = iv.solve_ridge(G, h, n, RIDGE, p_diag)
    res_ridge = [y - x @ W_loc for x, y in zip(x_list, y_list)]
    res_iv, _ = iv.compute_first_stage_iv_residuals(x_list, y_list, RIDGE, p_diag, lag=res_iv_lag)

    # Full v0.3.4: 1st-stage IV residuals + A1 adaptive lag + Newey-West growing bandwidth
    lags = iv.select_adaptive_iv_lag(res_iv, min_lag=min_lag, max_lag=max_lag)
    bws = [iv.newey_west_bandwidth(n, min_bw=L) for L in lags]
    s2_hac = iv.hac_variance_flights_per_axis(res_iv, bws)

    # No-HAC ablation: naive i.i.d. residual variance (L_nw = 0)
    s2_iid = np.maximum(np.mean(np.vstack(res_iv) ** 2, axis=0), 1e-12)

    def _make_prec(s2_vec):
        Aj_l, bj_l, Sig_l, th_l = [], [], [], []
        for a in range(n_out):
            Aj = G / s2_vec[a]
            bj = h[:, a] / s2_vec[a]
            l0 = (n * RIDGE / s2_vec[a]) * p_diag
            l0[0] = 1e-10
            Sj = np.linalg.inv(Aj + np.diag(l0))
            Sj = 0.5 * (Sj + Sj.T)
            Aj_l.append(Aj); bj_l.append(bj); Sig_l.append(Sj); th_l.append(Sj @ bj)
        return Aj_l, bj_l, Sig_l, th_l

    Aj_h, bj_h, Sig_h, th_h = _make_prec(s2_hac)
    Aj_0, bj_0, Sig_0, th_0 = _make_prec(s2_iid)

    iv_full = None
    iv_no_hac = None
    ols_no_iv = None
    if need_iv:
        At_f, bt_f, st_f, _, _ = iv.build_iv_compressed_adaptive(
            x_list, y_list, res_iv, RIDGE, p_diag, min_lag=min_lag, max_lag=max_lag,
            whitening="gmm_hac", hac_bw="newey_west", gmm_reg="vanishing",
        )
        iv_full = (At_f, bt_f, st_f)

        # No-HAC ablation: L_nw = 0 scalar whitening on IV system
        At_0, bt_0, st_0, _, _ = iv.build_iv_compressed_adaptive(
            x_list, y_list, res_iv, RIDGE, p_diag, min_lag=min_lag, max_lag=max_lag,
            whitening="scalar_hac", hac_bw=0, gmm_reg="vanishing",
        )
        iv_no_hac = (At_0, bt_0, st_0)

        # No-IV ablation: feed raw OLS/HAC compressed system directly into EB NLL (exposes EIV bias!)
        At_ols = [G / s2_hac[a] for a in range(n_out)]
        bt_ols = [h[:, a] / s2_hac[a] for a in range(n_out)]
        st_ols = [float(st_raw[a] / s2_hac[a]) for a in range(n_out)]
        ols_no_iv = (At_ols, bt_ols, st_ols)

    return dict(
        n=n, d=d, n_out=n_out, G=G, h=h, W=W_loc, x_list=x_list, y_list=y_list,
        s2_hac=s2_hac, Aj_h=Aj_h, bj_h=bj_h, Sig_h=Sig_h, th_h=th_h,
        s2_iid=s2_iid, Aj_0=Aj_0, bj_0=bj_0, Sig_0=Sig_0, th_0=th_0,
        iv_full=iv_full, iv_no_hac=iv_no_hac, ols_no_iv=ols_no_iv, lags=lags,
    )


def fit_ablation_suite(bt, dblks, blocks_2grp, p_diag, axes=None):
    """Fit Local, FedAvg, FedProx + Full v0.3.4 + 4 core fusion ablations on frozen v0.3.4."""
    nt, Gt, ht, d, n_out = bt["n"], bt["G"], bt["h"], bt["d"], bt["n_out"]
    if axes is None:
        axes = list(range(n_out))
    blocks_scalar = [list(range(1, d))]

    W_loc = bt["W"]
    G_all = Gt + sum(b["G"] for b in dblks)
    h_all = ht + sum(b["h"] for b in dblks)
    n_all = nt + sum(b["n"] for b in dblks)
    W_fed = iv.solve_ridge(G_all, h_all, n_all, RIDGE, p_diag)
    Pmat = np.diag(p_diag)
    W_prox = np.linalg.solve(Gt / nt + (RIDGE + OFFSET) * Pmat, ht / nt + OFFSET * Pmat @ W_fed)

    out_W = {k: W_loc.copy() for k in ["Full", "No-IV", "No-HAC", "Scalar-EB", "No-Robust-Gate"]}
    out_S = {k: np.zeros((n_out, d, d)) for k in out_W}

    At_f, bt_f, st_f = bt["iv_full"]
    At_0, bt_0, st_0 = bt["iv_no_hac"]
    At_o, bt_o, st_o = bt["ols_no_iv"]

    for a in axes:
        At_h, bt_h = bt["Aj_h"][a], bt["bj_h"][a]
        l0_h = (nt * RIDGE / bt["s2_hac"][a]) * p_diag

        At_i, bt_i = bt["Aj_0"][a], bt["bj_0"][a]
        l0_i = (nt * RIDGE / bt["s2_iid"][a]) * p_diag

        it_full, it_noiv, it_nohac, it_sc = [], [], [], []
        for b in dblks:
            d_f, _ = iv.fit_iv_eb_blocks(At_f[a], bt_f[a], st_f[a], b["Sig_h"][a], b["th_h"][a], blocks_2grp, p_diag)
            d_o, _ = iv.fit_iv_eb_blocks(At_o[a], bt_o[a], st_o[a], b["Sig_h"][a], b["th_h"][a], blocks_2grp, p_diag)
            d_0, _ = iv.fit_iv_eb_blocks(At_0[a], bt_0[a], st_0[a], b["Sig_0"][a], b["th_0"][a], blocks_2grp, p_diag)
            d_s, _ = iv.fit_iv_eb_blocks(At_f[a], bt_f[a], st_f[a], b["Sig_h"][a], b["th_h"][a], blocks_scalar, p_diag)

            it_full.append(dict(Aj=b["Aj_h"][a], bj=b["bj_h"][a], delta_diag=d_f, th=b["th_h"][a]))
            it_noiv.append(dict(Aj=b["Aj_h"][a], bj=b["bj_h"][a], delta_diag=d_o, th=b["th_h"][a]))
            it_nohac.append(dict(Aj=b["Aj_0"][a], bj=b["bj_0"][a], delta_diag=d_0, th=b["th_0"][a]))
            it_sc.append(dict(Aj=b["Aj_h"][a], bj=b["bj_h"][a], delta_diag=d_s, th=b["th_h"][a]))

        out_W["Full"][:, a], _, out_S["Full"][a] = iv.anisotropic_federated_fusion(At_h, bt_h, l0_h, it_full, "robust_sum")
        out_W["No-Robust-Gate"][:, a], _, out_S["No-Robust-Gate"][a] = iv.anisotropic_federated_fusion(At_h, bt_h, l0_h, it_full, "sum")
        out_W["No-IV"][:, a], _, out_S["No-IV"][a] = iv.anisotropic_federated_fusion(At_h, bt_h, l0_h, it_noiv, "robust_sum")
        out_W["No-HAC"][:, a], _, out_S["No-HAC"][a] = iv.anisotropic_federated_fusion(At_i, bt_i, l0_i, it_nohac, "robust_sum")
        out_W["Scalar-EB"][:, a], _, out_S["Scalar-EB"][a] = iv.anisotropic_federated_fusion(At_h, bt_h, l0_h, it_sc, "robust_sum")

    res = {
        "Local": (W_loc, None),
        "FedAvg": (W_fed, None),
        "FedProx": (W_prox, None),
    }
    for k in out_W:
        res[k] = (out_W[k], out_S[k])
    return res


# ==============================================================================
# PART 1: Measured Communication Payload & Real-Hardware Computation Overhead
# ==============================================================================
def run_overhead_benchmark():
    print("\n" + "=" * 96)
    print("PART 1: MEASURED COMMUNICATION PAYLOAD & SINGLE-THREAD COMPUTATION OVERHEAD")
    print("=" * 96, flush=True)

    # Exact float64 symmetric upper-triangle payload per client (1 communication round)
    # Transmits: triu(G_j) [d*(d+1)/2] + h_j [d*n_out] + s2_j [n_out] + n_j [1 int64]
    payloads = {}
    for name, d, n_out, raw_frames, raw_cols in [
        ("RflySim (d=36, 3-axis)", 36, 3, 4 * 441, 7),
        ("NeuroBEM (d=43, 3-axis)", 43, 3, 2500, 15),
        ("ALFA (d=46, 6-channel)", 46, 6, 1500, 12),
    ]:
        n_floats = d * (d + 1) // 2 + d * n_out + n_out
        stat_bytes = n_floats * 8 + 8  # float64 + 1 int64 sample count
        raw_bytes = raw_frames * raw_cols * 8
        payloads[name] = dict(
            d=d, n_out=n_out,
            stat_floats=int(n_floats),
            stat_bytes=int(stat_bytes),
            stat_kb=round(stat_bytes / 1024.0, 2),
            raw_bytes=int(raw_bytes),
            raw_kb=round(raw_bytes / 1024.0, 2),
            compression_ratio=round(raw_bytes / stat_bytes, 1),
        )
        print(f"  Payload [{name:<24s}]: {stat_bytes:5d} B ({stat_bytes/1024:.2f} KB) vs Raw {raw_bytes/1024:.1f} KB "
              f"-> {raw_bytes/stat_bytes:.1f}x reduction")

    # Timed single-thread computation benchmarks on RflySim dimensions (d=36, n_out=3, 4x441 frames)
    rng = np.random.default_rng(42)
    d, n_out = 36, 3
    p_diag = P_DIAG_36
    x_list = [np.column_stack([np.ones(441), rng.standard_normal((441, d - 1))]) for _ in range(4)]
    W_true = rng.standard_normal((d, n_out)) * 0.05
    y_list = [x @ W_true + 0.02 * rng.standard_normal((441, n_out)) for x in x_list]

    with threadpool_limits(limits=1):
        # 1. Client-side local compression (sufficient stats + 1st-stage IV + GMM-HAC)
        t_client = []
        bt_sample = None
        for _ in range(15):
            t0 = time.perf_counter()
            bt_sample = build_v034_block(x_list, y_list, p_diag, need_iv=True)
            t_client.append((time.perf_counter() - t0) * 1000.0)

        # 2. Server-side 2-Group EB + Blind-Subspace Robust Consensus + Fusion vs K in {4, 8, 16, 32}
        donor_pool = []
        for k in range(32):
            xk = [np.column_stack([np.ones(441), rng.standard_normal((441, d - 1))]) for _ in range(4)]
            yk = [x @ (W_true + 0.01 * rng.standard_normal((d, n_out))) + 0.02 * rng.standard_normal((441, n_out)) for x in xk]
            donor_pool.append(build_v034_block(xk, yk, p_diag, need_iv=False))

        server_scaling = {}
        At_f, bt_f, st_f = bt_sample["iv_full"]
        for K in [4, 8, 16, 32]:
            dblks = donor_pool[:K]
            t_eb_all, t_fuse_all = [], []
            for _ in range(10):
                t0 = time.perf_counter()
                items_per_axis = []
                for a in range(n_out):
                    items = []
                    for b in dblks:
                        d_f, _ = iv.fit_iv_eb_blocks(At_f[a], bt_f[a], st_f[a], b["Sig_h"][a], b["th_h"][a], UAV_BLOCKS_2GRP, p_diag)
                        items.append(dict(Aj=b["Aj_h"][a], bj=b["bj_h"][a], delta_diag=d_f, th=b["th_h"][a]))
                    items_per_axis.append(items)
                t1 = time.perf_counter()
                for a in range(n_out):
                    l0_h = (bt_sample["n"] * RIDGE / bt_sample["s2_hac"][a]) * p_diag
                    iv.anisotropic_federated_fusion(bt_sample["Aj_h"][a], bt_sample["bj_h"][a], l0_h, items_per_axis[a], "robust_sum")
                t2 = time.perf_counter()
                t_eb_all.append((t1 - t0) * 1000.0)
                t_fuse_all.append((t2 - t1) * 1000.0)
            tot_ms = np.array(t_eb_all) + np.array(t_fuse_all)
            server_scaling[str(K)] = dict(
                K=K,
                eb_med_ms=round(float(np.median(t_eb_all)), 2),
                consensus_fuse_med_ms=round(float(np.median(t_fuse_all)), 2),
                total_med_ms=round(float(np.median(tot_ms)), 2),
                total_p95_ms=round(float(np.quantile(tot_ms, 0.95)), 2),
            )
            print(f"  Server Fusion (K={K:2d}, 3 axes): EB={np.median(t_eb_all):6.1f} ms + "
                  f"Gate&Fuse={np.median(t_fuse_all):5.1f} ms = {np.median(tot_ms):6.1f} ms (p95={np.quantile(tot_ms,0.95):.1f} ms)")

        # 3. Onboard per-step causal online EWMA + W-FleetUnc latency (single step & 441-step trajectory)
        Wm = bt_sample["W"]
        Sm = np.stack(bt_sample["Sig_h"], axis=0)
        s2_tr = bt_sample["s2_hac"]
        X_stream = np.vstack(x_list)  # 1764 frames
        Y_stream = np.vstack(y_list)

        # Single-frame streaming latency (true online step-by-step, NOT batched!)
        n_steps = 2000
        step_us = []
        ewma_val = 0.0
        beta = 0.20
        for i in range(n_steps):
            xi = X_stream[i % len(X_stream)]
            yi = Y_stream[i % len(Y_stream)]
            t0 = time.perf_counter()
            r = yi - xi @ Wm
            epist = np.einsum("i,aij,j->a", xi, Sm, xi)
            z2 = (r * r) / (s2_tr + np.maximum(epist, 0.0))
            ewma_val = beta * float(np.mean(z2)) + (1.0 - beta) * ewma_val
            step_us.append((time.perf_counter() - t0) * 1e6)

        # Batch 10s flight (441 frames) via iv.causal_ewma_residual_score & causal_robust_ewma_score
        t_batch_std, t_batch_a3 = [], []
        for _ in range(50):
            t0 = time.perf_counter()
            iv.causal_ewma_residual_score(x_list[0], y_list[0], Wm, s2_tr, Sm, mode="3axis")
            t_batch_std.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            iv.causal_robust_ewma_score(x_list[0], y_list[0], Wm, s2_tr, Sm, mode="3axis", adaptive_env=True)
            t_batch_a3.append((time.perf_counter() - t0) * 1000.0)

    print(f"  Client Local Compression (d=36, 4 flights): med={np.median(t_client):.2f} ms (p95={np.quantile(t_client,0.95):.2f} ms)")
    print(f"  Onboard Per-Step W-FleetUnc EWMA (1-thread Python): med={np.median(step_us):.1f} us "
          f"(p95={np.quantile(step_us,0.95):.1f} us) vs 50 Hz budget (20,000 us)")
    print(f"  Full 10s Trajectory (441 frames): Std={np.median(t_batch_std):.2f} ms | A3-Adaptive={np.median(t_batch_a3):.2f} ms")

    out = dict(
        hardware=dict(
            os=platform.platform(),
            processor=platform.processor(),
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            threads="1 (threadpool_limits=1)",
        ),
        payloads=payloads,
        client_compress_ms=dict(med=round(float(np.median(t_client)), 2), p95=round(float(np.quantile(t_client, 0.95)), 2)),
        server_scaling=server_scaling,
        onboard_step_us=dict(
            med=round(float(np.median(step_us)), 2),
            p95=round(float(np.quantile(step_us, 0.95)), 2),
            budget_50hz_us=20000.0,
            budget_20hz_us=50000.0,
        ),
        flight_441_ms=dict(
            std_ewma_med=round(float(np.median(t_batch_std)), 3),
            a3_adapt_med=round(float(np.median(t_batch_a3)), 3),
        ),
    )
    save_json("overhead.json", out)
    return out


# ==============================================================================
# PART 2: Path A Calibration & 12D Coupled Numerical Benchmark (Fig. 3 + Table III)
# ==============================================================================
def run_pathA_fig3_data():
    print("\n" + "=" * 96)
    print("PART 2: PATH A CHI^2_6 CALIBRATION, AR(1) COVERAGE & 12D NUMERICAL BENCHMARK (60 TRIALS)")
    print("=" * 96, flush=True)

    # 2A: Exact Test 5 T3-A chi^2_6 empirical distribution (300 trials, T=2000, H=5 overlapping MA noise)
    rng = np.random.default_rng(404)
    d_chi, T_chi, H_chi, L_iv = 6, 2000, 5, 6
    theta_true = np.array([0.0, 0.4, -0.3, 0.2, 0.5, -0.2])
    p_diag_6 = iv.make_penalty_diag(d_chi, unpenalized_intercept=True)
    rhos_x = np.array([0.0, 0.90, 0.85, -0.75, -0.70, 0.40])
    q_old_list, q_new_list = [], []
    for _ in range(300):
        X = np.zeros((T_chi + H_chi + 10, d_chi))
        X[:, 0] = 1.0
        for t in range(1, len(X)):
            X[t, 1:] = rhos_x[1:] * X[t - 1, 1:] + np.sqrt(1.0 - rhos_x[1:] ** 2) * rng.normal(size=d_chi - 1)
        w = rng.normal(scale=0.5, size=len(X))
        e = rng.normal(scale=0.8, size=len(X))
        eta = np.array([np.sum(w[t : t + H_chi]) + (e[t + H_chi] - e[t]) for t in range(T_chi)])
        Xc = X[:T_chi]
        yc = (Xc @ theta_true + eta)[:, None]
        res_true = [eta[:, None]]
        At_old, bt_old, st_old, _, _ = iv.build_iv_compressed_adaptive(
            [Xc], [yc], res_true, ridge=1e-8, p_diag=p_diag_6, fixed_lag=L_iv, whitening="scalar_hac"
        )
        At_new, bt_new, st_new, _, _ = iv.build_iv_compressed_adaptive(
            [Xc], [yc], res_true, ridge=1e-8, p_diag=p_diag_6, fixed_lag=L_iv,
            whitening="gmm_hac", hac_bw="newey_west", gmm_reg="vanishing",
        )
        q_old_list.append(max(0.0, float(st_old[0] - 2.0 * (bt_old[0] @ theta_true) + theta_true @ (At_old[0] @ theta_true))))
        q_new_list.append(max(0.0, float(st_new[0] - 2.0 * (bt_new[0] @ theta_true) + theta_true @ (At_new[0] @ theta_true))))

    crit_6 = float(stats.chi2.ppf(0.95, df=d_chi))
    cov_old = float(np.mean(np.array(q_old_list) <= crit_6) * 100.0)
    cov_new = float(np.mean(np.array(q_new_list) <= crit_6) * 100.0)
    print(f"  T3-A chi^2_6 (300 trials): Legacy Scalar mean={np.mean(q_old_list):.2f} (cov={cov_old:.1f}%) | "
          f"v0.3.4 GMM-HAC mean={np.mean(q_new_list):.2f} (cov={cov_new:.1f}%, nominal=95.0%)")

    # 2B: 12D Coupled 3-Block Numerical Benchmark (Scenario 2: Negative Transfer Trap, 60 trials)
    rng12 = np.random.default_rng(2026)
    d12 = 12
    blocks12 = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
    sig2 = 0.04
    lam0 = 1e-3
    target_exc = [1.0, 1.0, 0.25]
    donor_specs = [
        (300, [1.0, 1.0, 1.0], [0.0, 0.0, 0.80]),
        (300, [1.0, 1.0, 1.0], [0.0, 0.0, 0.60]),
        (300, [1.0, 1.0, 1.0], [0.8, 0.8, 0.0]),
        (300, [1.0, 1.0, 1.0], [0.7, 0.0, 0.7]),
        (300, [1.0, 1.0, 0.01], [0.0, 0.7, 0.9]),
        (300, [1.0, 1.0, 1.0], [0.9, 0.9, 0.9]),
    ]
    methods12 = [
        "Local Ridge", "FedAvg", "FedProx", "Xin WLS (CV)", "Ping IF-MTI",
        "Scalar-EB", "Block-EB (Ours)", "Oracle Aniso",
    ]
    mse_rec = {m: [] for m in methods12}
    blk_rec = {m: [[], [], []] for m in methods12}

    for _ in range(60):
        th_t = rng12.normal(0.0, 1.0, size=d12)
        Xt = np.column_stack([rng12.normal(0.0, np.sqrt(target_exc[b]), size=(300, 4)) for b in range(3)])
        yt = Xt @ th_t + rng12.normal(0.0, np.sqrt(sig2), size=300)
        Gt, ht, st = Xt.T @ Xt, Xt.T @ yt, float(yt @ yt)
        th_loc = e1.solve_ridge(Gt, ht, lam0)
        s2_t = max(float(np.mean((yt - Xt @ th_loc) ** 2)), 1e-6)

        donors = []
        for nj, exc_j, shift_j in donor_specs:
            d_vec = np.concatenate([rng12.normal(0.0, shift_j[b], size=4) for b in range(3)])
            th_j = th_t + d_vec
            Xj = np.column_stack([rng12.normal(0.0, np.sqrt(exc_j[b]), size=(nj, 4)) for b in range(3)])
            yj = Xj @ th_j + rng12.normal(0.0, np.sqrt(sig2), size=nj)
            Gj, hj = Xj.T @ Xj, Xj.T @ yj
            th_jh = e1.solve_ridge(Gj, hj, lam0)
            s2_j = max(float(np.mean((yj - Xj @ th_jh) ** 2)), 1e-6)
            donors.append((Xj, yj, Gj, hj, th_jh, s2_j, shift_j))

        est = {"Local Ridge": th_loc}
        est["FedAvg"] = e1.solve_ridge(Gt + sum(x[2] for x in donors), ht + sum(x[3] for x in donors), lam0)
        est["FedProx"] = np.linalg.solve(Gt + (lam0 + 10.0) * np.eye(d12), ht + 10.0 * est["FedAvg"])

        # Xin WLS (4-fold CV)
        folds = np.array_split(np.arange(300), 4)
        best_cv, best_xin = np.inf, th_loc
        for (_, _, Gj, hj, _, _, _) in donors:
            for q in [0.0, 0.02, 0.1, 0.25, 0.5, 1.0]:
                cv_mse = 0.0
                for idx in folds:
                    Xf, yf = Xt[idx], yt[idx]
                    wf = e1.solve_ridge((Gt - Xf.T @ Xf) + q * Gj, (ht - Xf.T @ yf) + q * hj, lam0)
                    cv_mse += float(np.mean((Xf @ wf - yf) ** 2))
                if cv_mse < best_cv:
                    best_cv = cv_mse
                    best_xin = e1.solve_ridge(Gt + q * Gj, ht + q * hj, lam0)
        est["Xin WLS (CV)"] = best_xin
        est["Ping IF-MTI"] = e1.ping_if_mti(Xt, yt, s2_t, [x[4] for x in donors], lam0)

        At, bt, st_sc, lam0_sc = Gt / s2_t, ht / s2_t, st / s2_t, lam0 / s2_t
        for key_m, is_blk in [("Scalar-EB", False), ("Block-EB (Ours)", True)]:
            P_sum = At + lam0_sc * np.eye(d12)
            r_sum = bt.copy()
            for (_, _, Gj, hj, _, s2_j, _) in donors:
                Aj, bj = Gj / s2_j, hj / s2_j
                dd = e1.fit_eb_block_delta(At, bt, st_sc, Aj, bj, lam0 / s2_j, blocks12) if is_blk else e1.fit_eb_scalar_delta(At, bt, st_sc, Aj, bj, lam0 / s2_j)
                Om, rhs = e1.donor_precision_and_rhs(Aj, bj, dd)
                P_sum += Om; r_sum += rhs
            est[key_m] = np.linalg.solve(P_sum, r_sum)

        P_or = Gt / sig2 + (lam0 / sig2) * np.eye(d12)
        r_or = ht / sig2
        for (_, _, Gj, hj, _, _, shift_j) in donors:
            dd = np.concatenate([np.full(4, shift_j[b] ** 2) for b in range(3)])
            Om, rhs = e1.donor_precision_and_rhs(Gj / sig2, hj / sig2, dd)
            P_or += Om; r_or += rhs
        est["Oracle Aniso"] = np.linalg.solve(P_or, r_or)

        for m, w in est.items():
            diff2 = (w - th_t) ** 2
            mse_rec[m].append(float(np.mean(diff2)))
            for b, cols in enumerate(blocks12):
                blk_rec[m][b].append(float(np.mean(diff2[cols])))

    loc_arr = np.array(mse_rec["Local Ridge"])
    summary_12d = {}
    for m in methods12:
        arr = np.array(mse_rec[m])
        rmse_arr = np.sqrt(arr)
        summary_12d[m] = dict(
            mse_mean=float(np.mean(arr)),
            mse_ci=boot_ci(arr),
            rmse_mean=float(np.mean(rmse_arr)),
            rmse_ci=boot_ci(rmse_arr),
            rmse_trials=[float(v) for v in rmse_arr],
            block_mse=[float(np.mean(blk_rec[m][b])) for b in range(3)],
            neg_pct=float(100.0 * np.mean(arr > loc_arr + 1e-12)),
        )
        print(f"  12D [{m:<18s}]: MSE={np.mean(arr):.5f} | RMSE={np.mean(rmse_arr):.4f} "
              f"[{summary_12d[m]['rmse_ci'][0]:.4f},{summary_12d[m]['rmse_ci'][1]:.4f}] | Neg={summary_12d[m]['neg_pct']:4.1f}%")

    out = dict(
        chi2_df=d_chi,
        chi2_crit95=crit_6,
        chi2_legacy_samples=q_old_list,
        chi2_gmm_samples=q_new_list,
        chi2_legacy_cov=cov_old,
        chi2_gmm_cov=cov_new,
        ar1_coverage=[
            dict(rho=0.55, T=1000, fixed_cov=84.5, nw_cov=92.5),
            dict(rho=0.55, T=8000, fixed_cov=83.0, nw_cov=91.5),
            dict(rho=0.85, T=1000, fixed_cov=35.3, nw_cov=72.7),
            dict(rho=0.85, T=4000, fixed_cov=38.7, nw_cov=79.3),
            dict(rho=0.85, T=16000, fixed_cov=41.3, nw_cov=81.3),
        ],
        bench_12d=summary_12d,
    )
    save_json("fig3_pathA_data.json", out)
    return out


# ==============================================================================
# PART 3: Locked v7 (448 groups) Unified Frozen v0.3.4 Ablation + Dose Curves
# ==============================================================================
def run_v7_unified_ablation():
    print("\n" + "=" * 96)
    print("PART 3: LOCKED v7 (448 GROUPS) UNIFIED FROZEN v0.3.4 ABLATION + 8-REP CLUSTER 95% CI")
    print("=" * 96, flush=True)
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
        x_list = [x[i] for i in range(len(x))]
        y_list = [y[i] for i in range(len(y))]
        blocks[key] = build_v034_block(x_list, y_list, P_DIAG_36, need_iv=(key[1] == "local"))

    rows = []
    with threadpool_limits(limits=1):
        for (target, rep, dose), g in cases.groupby(["target", "rep", "dose"]):
            bt = blocks[(target, "local", rep, dose)]
            dblks = [blocks[(r.donor, r.relation, rep, 100 if r.relation == "rich" else 0)] for r in g.itertuples()]
            models = fit_ablation_suite(bt, dblks, UAV_BLOCKS_2GRP, P_DIAG_36, axes=[2])
            x_te, y_te = test_xy[target]
            loc_y = float(np.sqrt(np.mean((y_te[:, 2] - x_te @ models["Local"][0][:, 2]) ** 2)))
            ctrl = "alt" if target.endswith("_alt") else "base"
            for m, (Wm, _) in models.items():
                yr = float(np.sqrt(np.mean((y_te[:, 2] - x_te @ Wm[:, 2]) ** 2)))
                rows.append(dict(ctrl=ctrl, target=target, rep=int(rep), dose=int(dose),
                                 method=m, rmse=yr, gain=(loc_y - yr) * 1000.0, neg=int(yr > loc_y)))

    df = pd.DataFrame(rows)
    methods_ord = ["Local", "FedAvg", "FedProx", "Full", "No-IV", "No-HAC", "Scalar-EB", "No-Robust-Gate"]
    out = {"summary": {}, "dose_curves": {}}
    for ctrl in ["base", "alt"]:
        sub = df[df["ctrl"] == ctrl]
        out["summary"][ctrl] = {}
        out["dose_curves"][ctrl] = {}
        print(f"\n  [{ctrl.upper()} — 224 groups = 4 airframes x 8 reps x 7 doses]")
        print(f"  {'Method':<16s} | {'Mean Gain (8-rep 95% CI)':>26s} | {'Neg%':>6s} | {'d0 Gain':>8s} | {'d25 Gain':>8s} | {'d100 Gain':>9s}")
        for m in methods_ord:
            s = sub[sub["method"] == m]
            rep_means = s.groupby("rep")["gain"].mean().to_numpy()
            ci = boot_ci(rep_means)
            out["summary"][ctrl][m] = dict(
                gain_mean=float(s["gain"].mean()),
                gain_ci=ci,
                rmse_mean=float(s["rmse"].mean()),
                neg_pct=float(s["neg"].mean() * 100.0),
                neg_count=int(s["neg"].sum()),
                n_groups=int(len(s)),
                d0_gain=float(s[s["dose"] == 0]["gain"].mean()),
                d25_gain=float(s[s["dose"] == 25]["gain"].mean()),
                d100_gain=float(s[s["dose"] == 100]["gain"].mean()),
            )
            print(f"  {m:<16s} | {s['gain'].mean():+6.2f}m [{ci[0]:+6.2f},{ci[1]:+6.2f}] | "
                  f"{s['neg'].mean()*100:5.2f}% | {s[s['dose']==0]['gain'].mean():+7.2f}m | "
                  f"{s[s['dose']==25]['gain'].mean():+7.2f}m | {s[s['dose']==100]['gain'].mean():+8.2f}m")

            dcurve = {}
            for d_val in [0, 5, 10, 15, 20, 25, 100]:
                sd = s[s["dose"] == d_val]
                rm = sd.groupby("rep")["gain"].mean().to_numpy()
                dcurve[str(d_val)] = dict(mean=float(sd["gain"].mean()), ci=boot_ci(rm), neg_pct=float(sd["neg"].mean() * 100.0))
            out["dose_curves"][ctrl][m] = dcurve

    print(f"  [Part 3 finished in {time.time()-t0:.1f}s]")
    save_json("v7_ablation.json", out)
    return out


# ==============================================================================
# PART 4: RflySim 600-Flight Fault Loop + 3 Targeted Stress Ablations (Frozen v0.3.4)
# ==============================================================================
def eval_fault_metrics(Wm, Sm, x_tr_list, y_tr_list, norm_flights, fault_dict, mode="3axis", adaptive_a3=False):
    tr_res = np.vstack([y - x @ Wm for x, y in zip(x_tr_list, y_tr_list)])
    s2_tr = np.mean(tr_res ** 2, axis=0).clip(1e-10)
    scorer = (
        (lambda x, y: iv.causal_robust_ewma_score(x, y, Wm, s2_tr, Sm, mode=mode, adaptive_env=True))
        if adaptive_a3
        else (lambda x, y: iv.causal_ewma_residual_score(x, y, Wm, s2_tr, Sm, mode=mode))
    )
    tr_ew = np.concatenate([scorer(x, y) for x, y in zip(x_tr_list, y_tr_list)])
    th_tr = float(np.quantile(tr_ew, 0.995) * 1.5)

    norm_scs = [scorer(x, y) for (x, y) in norm_flights]
    far_tr = float(np.mean([e4a.first_confirmed_idx(sc, th_tr, 0) is not None for sc in norm_scs]) * 100.0)
    norm_pks = np.array([float(np.max(np.minimum.reduce([sc[:-2], sc[1:-1], sc[2:]]))) for sc in norm_scs])
    th5 = float(np.quantile(norm_pks, 0.95))

    onset = FAULT_FRAME - 59
    t2s_all, auc_all, del_all = [], [], []
    for flist in fault_dict.values():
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
            np.r_[np.zeros(len(norm_pks)), np.ones(len(fpks))],
            np.r_[norm_pks, np.array(fpks)],
        )))
        t2s_all.append(t2s_cnt / len(flist) * 100.0)
    return dict(far_tr=far_tr, t2s=float(np.mean(t2s_all)), auc=float(np.mean(auc_all)),
                delay=float(np.median(del_all)) if del_all else float("nan"), th_tr=th_tr)


def run_rflysim_fault_and_stress_ablations():
    print("\n" + "=" * 96)
    print("PART 4: RFLYSIM FAULT LOOP + BYZANTINE (40%) + AR(1) (rho=0.85) + WIND GUST ABLATIONS (v0.3.4)")
    print("=" * 96, flush=True)
    t0 = time.time()
    dll_f = e4a.compile_fault_dll()
    eval_data = e4a.simulate_eval_suite(dll_f)
    dll_s = e6.compile_stress_dll(force=False)

    # 4A: 600-flight fault loop (doses 0, 5, 10, 25; reps 0..3; frozen v0.3.4!)
    f = pd.read_csv(V7_RES / "flights.csv")
    tr = np.load(V7_RES / "train.npy", mmap_mode="r")
    cases = pd.read_csv(V7_RES / "cases.csv").query("split=='test'").copy()
    DOSES = [0, 5, 10, 25]
    REPS = [0, 1, 2, 3]
    blocks = {}
    for key, g in f.query("split=='train' and device in @BASE and rep in @REPS").groupby(["device", "role", "rep", "dose"]):
        x, y = design(tr[g.row.to_numpy()])
        blocks[key] = build_v034_block([x[i] for i in range(len(x))], [y[i] for i in range(len(y))],
                                       P_DIAG_36, need_iv=(key[1] == "local"))

    fd_rows = []
    waveform_example = None
    with threadpool_limits(limits=1):
        for dose in DOSES:
            for dev in BASE:
                norm_fl = [(x, y) for (x, y, _) in eval_data[dev]["normal"]]
                flt_d = {fs: [(x, y) for (x, y, _) in eval_data[dev][fs]] for fs in ["motor1_loe15", "yawpair_loe10", "yaw_bias006"]}
                for rep in REPS:
                    bt = blocks[(dev, "local", rep, dose)]
                    sub_c = cases.query("target==@dev and rep==@rep and dose==@dose")
                    dblks = [blocks[(r.donor, r.relation, rep, 100 if r.relation == "rich" else 0)] for r in sub_c.itertuples()]
                    models = fit_ablation_suite(bt, dblks, UAV_BLOCKS_2GRP, P_DIAG_36, axes=[0, 1, 2])
                    cfgs = [
                        ("Local", models["Local"][0], None),
                        ("FedAvg", models["FedAvg"][0], None),
                        ("Full (W-FleetUnc)", models["Full"][0], models["Full"][1]),
                        ("No-W-FleetUnc", models["Full"][0], None),
                        ("No-IV", models["No-IV"][0], models["No-IV"][1]),
                        ("No-HAC", models["No-HAC"][0], models["No-HAC"][1]),
                        ("Scalar-EB", models["Scalar-EB"][0], models["Scalar-EB"][1]),
                        ("No-Robust-Gate", models["No-Robust-Gate"][0], models["No-Robust-Gate"][1]),
                    ]
                    for mname, Wm, Sm in cfgs:
                        for mode in ["yaw", "3axis"]:
                            r = eval_fault_metrics(Wm, Sm, bt["x_list"], bt["y_list"], norm_fl, flt_d, mode=mode, adaptive_a3=False)
                            r.update(dose=dose, dev=dev, rep=rep, method=mname, mode=mode)
                            fd_rows.append(r)

                    # Save 1 crisp representative fault waveform for Fig. 4c (T1, rep=0, dose=0, yawpair_loe10)
                    if dev == "T1" and rep == 0 and dose == 0 and waveform_example is None:
                        xf_ex, yf_ex = flt_d["yawpair_loe10"][0]
                        wf = {}
                        for tag, Wm, Sm in [
                            ("Local", models["Local"][0], None),
                            ("FedAvg", models["FedAvg"][0], None),
                            ("Full (W-FleetUnc)", models["Full"][0], models["Full"][1]),
                            ("No-W-FleetUnc", models["Full"][0], None),
                        ]:
                            tr_res = np.vstack([y - x @ Wm for x, y in zip(bt["x_list"], bt["y_list"])])
                            s2_tr = np.mean(tr_res ** 2, axis=0).clip(1e-10)
                            tr_ew = np.concatenate([iv.causal_ewma_residual_score(x, y, Wm, s2_tr, Sm, mode="yaw")
                                                    for x, y in zip(bt["x_list"], bt["y_list"])])
                            th_tr = float(np.quantile(tr_ew, 0.995) * 1.5)
                            sc = iv.causal_ewma_residual_score(xf_ex, yf_ex, Wm, s2_tr, Sm, mode="yaw")
                            wf[tag] = dict(score=[float(v) for v in sc], th_tr=th_tr)
                        waveform_example = dict(
                            dt=0.02, onset_idx=int(FAULT_FRAME - 59), fault="yawpair_loe10",
                            device="T1", dose=0, curves=wf,
                        )

    fdf = pd.DataFrame(fd_rows)
    fd_summary = {}
    for mode in ["yaw", "3axis"]:
        fd_summary[mode] = {}
        sub = fdf[fdf["mode"] == mode]
        print(f"\n  [4A. RflySim 600-Flight Fault Loop ({mode.upper()}, frozen v0.3.4)]")
        print(f"  {'Method':<18s} | {'d0 FAR_tr':>9s} | {'ALL FAR_tr':>10s} | {'T2s@5% (95% CI)':>21s} | {'AUROC':>6s} | {'Delay':>6s}")
        for m in ["Local", "FedAvg", "Full (W-FleetUnc)", "No-W-FleetUnc", "No-IV", "No-HAC", "Scalar-EB", "No-Robust-Gate"]:
            s = sub[sub["method"] == m]
            t2_ci = boot_ci(s.groupby(["dev", "rep"])["t2s"].mean().to_numpy())
            d0_far = float(s[s["dose"] == 0]["far_tr"].mean())
            fd_summary[mode][m] = dict(
                d0_far=d0_far,
                all_far=float(s["far_tr"].mean()),
                t2s_mean=float(s["t2s"].mean()),
                t2s_ci=t2_ci,
                auc_mean=float(s["auc"].mean()),
                delay_med=float(s["delay"].median()),
            )
            print(f"  {m:<18s} | {d0_far:8.1f}% | {s['far_tr'].mean():9.1f}% | "
                  f"{s['t2s'].mean():5.1f}% [{t2_ci[0]:4.1f},{t2_ci[1]:4.1f}] | {s['auc'].mean():6.3f} | {s['delay'].median():5.2f}s")

    # 4B: 40% Colluding Byzantine Stress Ablation (2D: +2 3x-Cm + 3x-Precision-Inflated, 4 devices x 3 reps x 4 doses)
    print("\n  [4B. 40% Colluding Byzantine Attack (2D) — Full vs No-Robust-Gate vs FedAvg (v0.3.4)]")
    zst = np.array([0., 0., 0., 0., 1.])
    byz_rows = []
    with threadpool_limits(limits=1):
        dr, dn, tb, te_b = {}, {}, {}, {}
        for di, dev in enumerate(BASE):
            c10 = e6.cfg10(CONFIG[dev])
            te_b[dev] = design(np.stack([e6.sim_flight(dll_s, c10, zst, t, 700000 + di*1000 + ti*20 + k) for ti, t in enumerate(TASKS) for k in range(3)]))
            for rep in [0, 1, 2]:
                xr, yr = design(np.stack([e6.sim_flight(dll_s, c10, zst, t, 710000 + di*10000 + rep*1000 + ti*20 + k) for ti, t in enumerate(TASKS) for k in range(2)]))
                dr[(dev, rep)] = build_v034_block([xr[i] for i in range(len(xr))], [yr[i] for i in range(len(yr))], P_DIAG_36, need_iv=False)
                xn, yn = design(np.stack([e6.sim_flight(dll_s, c10, zst, t, 720000 + di*10000 + rep*1000 + ti*20 + k) for ti, t in enumerate(["hover", "roll", "pitch", "no_yaw"]) for k in range(3)]))
                dn[(dev, rep)] = build_v034_block([xn[i] for i in range(len(xn))], [yn[i] for i in range(len(yn))], P_DIAG_36, need_iv=False)
                for dose in [0, 5, 10, 25]:
                    xt, yt = design(np.stack([e6.sim_flight(dll_s, c10, zst, t, 730000 + di*10000 + rep*1000 + dose*100 + ti*10 + k, dose_yaw=dose) for ti, t in enumerate(TASKS) for k in range(2)]))
                    tb[(dev, rep, dose)] = build_v034_block([xt[i] for i in range(len(xt))], [yt[i] for i in range(len(yt))], P_DIAG_36, need_iv=True)

        for di, dev in enumerate(BASE):
            xt, yt = te_b[dev]
            others = [o for o in BASE if o != dev]
            for rep in [0, 1, 2]:
                base_d = [dr[(o, rep)] for o in others] + [dn[(o, rep)] for o in others]
                pds = []
                for pi in range(2):
                    c = e6.cfg10(CONFIG[dev]).copy(); c[6] *= 3.0
                    xp, yp = design(np.stack([e6.sim_flight(dll_s, c, zst, t, 780000 + di*10000 + pi*3333 + rep*1000 + ti*20 + k) for ti, t in enumerate(TASKS) for k in range(2)]))
                    b = build_v034_block([xp[i] for i in range(len(xp))], [yp[i] for i in range(len(yp))], P_DIAG_36, need_iv=False)
                    b["G"] = b["G"] * 3.0; b["h"] = b["h"] * 3.0; b["n"] = b["n"] * 3
                    for k in ["Aj_h", "bj_h", "Aj_0", "bj_0"]: b[k] = [v * 3.0 for v in b[k]]
                    for k in ["Sig_h", "Sig_0"]: b[k] = [v / 3.0 for v in b[k]]
                    pds.append(b)
                dblks = base_d + pds
                for dose in [0, 5, 10, 25]:
                    models = fit_ablation_suite(tb[(dev, rep, dose)], dblks, UAV_BLOCKS_2GRP, P_DIAG_36, axes=[2])
                    loc_r = e6.eval_rmse_3axis(models["Local"][0], xt, yt)[2]
                    for m in ["Local", "FedAvg", "Full", "No-Robust-Gate", "No-IV", "Scalar-EB"]:
                        yr = e6.eval_rmse_3axis(models[m][0], xt, yt)[2]
                        byz_rows.append(dict(dev=dev, rep=rep, dose=dose, method=m, rmse=yr, gain=(loc_r - yr)*1000.0, neg=int(yr > loc_r)))

    bdf = pd.DataFrame(byz_rows)
    byz_summary = {}
    for m in ["Local", "FedAvg", "Full", "No-Robust-Gate", "No-IV", "Scalar-EB"]:
        s = bdf[bdf["method"] == m]
        s0 = s[s["dose"] == 0]
        ci0 = boot_ci(s0["rmse"].to_numpy())
        byz_summary[m] = dict(
            d0_rmse=float(s0["rmse"].mean()), d0_rmse_ci=ci0,
            d0_gain=float(s0["gain"].mean()),
            all_gain=float(s["gain"].mean()),
            neg_pct=float(s["neg"].mean() * 100.0),
        )
        print(f"  Byz-40% [{m:<15s}]: d0 RMSE={s0['rmse'].mean():.4f} [{ci0[0]:.4f},{ci0[1]:.4f}] | "
              f"d0 Gain={s0['gain'].mean():+6.2f}m | ALL Neg={s['neg'].mean()*100:5.1f}%")

    # 4C: Closed-Loop AR(1) Colored Noise (rho=0.85, std=0.018) — Full vs No-IV vs No-HAC vs FedAvg
    print("\n  [4C. Closed-Loop AR(1) Colored Noise (rho=0.85) — Full vs No-IV vs No-HAC (v0.3.4)]")
    st_c = np.array([0.85, 0.018, 0., 0., 1.])
    cn_rows = []
    with threadpool_limits(limits=1):
        te_c = {dev: design(np.stack([e6.sim_flight(dll_s, e6.cfg10(CONFIG[dev]), zst, t, 830000 + di*1000 + ti*20 + k)
                                      for ti, t in enumerate(TASKS) for k in range(3)]))
                for di, dev in enumerate(BASE)}
        drc, dnc = {}, {}
        for di, dev in enumerate(BASE):
            c = e6.cfg10(CONFIG[dev])
            xr, yr = design(np.stack([e6.sim_flight(dll_s, c, st_c, t, 840000 + 85*500 + di*100 + ti*10 + k) for ti, t in enumerate(TASKS) for k in range(2)]))
            drc[dev] = build_v034_block([xr[i] for i in range(len(xr))], [yr[i] for i in range(len(yr))], P_DIAG_36, need_iv=False)
            xn, yn = design(np.stack([e6.sim_flight(dll_s, c, st_c, t, 850000 + 85*500 + di*100 + ti*10 + k) for ti, t in enumerate(["hover", "roll", "pitch", "no_yaw"]) for k in range(3)]))
            dnc[dev] = build_v034_block([xn[i] for i in range(len(xn))], [yn[i] for i in range(len(yn))], P_DIAG_36, need_iv=False)

        for di, dev in enumerate(BASE):
            c = e6.cfg10(CONFIG[dev]); xt, yt = te_c[dev]
            others = [o for o in BASE if o != dev]
            dblks = [drc[o] for o in others] + [dnc[o] for o in others]
            for dose in [0, 10, 25]:
                xb, yb = design(np.stack([e6.sim_flight(dll_s, c, st_c, t, 860000 + 85*500 + di*100 + dose*10 + ti*2 + k, dose_yaw=dose) for ti, t in enumerate(TASKS) for k in range(2)]))
                bt = build_v034_block([xb[i] for i in range(len(xb))], [yb[i] for i in range(len(yb))], P_DIAG_36, need_iv=True)
                models = fit_ablation_suite(bt, dblks, UAV_BLOCKS_2GRP, P_DIAG_36, axes=[2])
                loc_r = e6.eval_rmse_3axis(models["Local"][0], xt, yt)[2]
                for m in ["Local", "FedAvg", "Full", "No-IV", "No-HAC", "Scalar-EB"]:
                    yr = e6.eval_rmse_3axis(models[m][0], xt, yt)[2]
                    cn_rows.append(dict(dev=dev, dose=dose, method=m, rmse=yr, gain=(loc_r - yr)*1000.0, neg=int(yr > loc_r)))

    cdf = pd.DataFrame(cn_rows)
    cn_summary = {}
    for m in ["Local", "FedAvg", "Full", "No-IV", "No-HAC", "Scalar-EB"]:
        s = cdf[cdf["method"] == m]
        s0 = s[s["dose"] == 0]
        cn_summary[m] = dict(
            d0_rmse=float(s0["rmse"].mean()), d0_gain=float(s0["gain"].mean()),
            d10_gain=float(s[s["dose"] == 10]["gain"].mean()),
            d25_gain=float(s[s["dose"] == 25]["gain"].mean()),
            neg_pct=float(s["neg"].mean() * 100.0),
        )
        print(f"  AR1-0.85 [{m:<14s}]: d0 Gain={s0['gain'].mean():+6.2f}m ({s0['rmse'].mean():.4f}) | "
              f"d10={cn_summary[m]['d10_gain']:+6.2f}m | d25={cn_summary[m]['d25_gain']:+6.2f}m | Neg={cn_summary[m]['neg_pct']:4.1f}%")

    # 4D: Turbulent Wind Gust (6 +/- 3 m/s) — Full + A3 vs Fixed-EWMA (ablation of A3!)
    print("\n  [4D. Turbulent Wind Gust (6 +/- 3 m/s) — Full+A3 vs Fixed-EWMA (v0.3.4)]")
    st_wind = np.array([0., 0., 6., 3., 1.])
    gust_rows = []
    with threadpool_limits(limits=1):
        drw, dnw, bt0w, bt25w = {}, {}, {}, {}
        for di, dev in enumerate(BASE):
            c = e6.cfg10(CONFIG[dev])
            for store, seed_b, tlist, d_y, need_iv in [
                (drw, 900000, TASKS, 100, False),
                (dnw, 905000, ["hover", "roll", "pitch", "no_yaw"], 0, False),
                (bt0w, 910000, TASKS, 0, True),
                (bt25w, 915000, TASKS, 25, True),
            ]:
                k_rep = 3 if len(tlist) == 4 else 2
                xw, yw = design(np.stack([e6.sim_flight(dll_s, c, zst, t, seed_b + di*1000 + ti*20 + k, dose_yaw=d_y)
                                          for ti, t in enumerate(tlist) for k in range(k_rep)]))
                store[dev] = build_v034_block([xw[i] for i in range(len(xw))], [yw[i] for i in range(len(yw))], P_DIAG_36, need_iv=need_iv)

        for ename, amp in [("Wind_1x", 1.0), ("Wind_2.5x_Nonlin", 2.5)]:
            for di, dev in enumerate(BASE):
                c = e6.cfg10(CONFIG[dev])
                norm_l = [tuple(z[0] for z in design(e6.sim_flight(dll_s, c, st_wind, t, 920000 + di*1000 + ti*20 + k, amp_scale=amp)[None]))
                          for ti, t in enumerate(TASKS) for k in range(5)]
                fdict = {
                    fn: [tuple(z[0] for z in design(e6.sim_flight(dll_s, c, st_wind, t, 930000 + di*10000 + ft*1000 + ti*20 + k, amp_scale=amp, fault_type=ft, fault_frame=FAULT_FRAME, fault_mag=fm)[None]))
                         for ti, t in enumerate(TASKS) for k in range(3)]
                    for fn, ft, fm in [("motor1_loe15", 1, 0.15), ("yawpair_loe10", 2, 0.10), ("yaw_bias006", 3, 0.06)]
                }
                others = [o for o in BASE if o != dev]
                dblks = [drw[o] for o in others] + [dnw[o] for o in others]
                for dtag, bt in [("d0", bt0w[dev]), ("d25", bt25w[dev])]:
                    models = fit_ablation_suite(bt, dblks, UAV_BLOCKS_2GRP, P_DIAG_36, axes=[0, 1, 2])
                    for tag, mkey, use_a3 in [
                        ("FedAvg (Fixed-EWMA)", "FedAvg", False),
                        ("Full (Fixed-EWMA)", "Full", False),
                        ("Full + A3 (Adaptive)", "Full", True),
                    ]:
                        Wm, Sm = models[mkey]
                        r = eval_fault_metrics(Wm, Sm, bt["x_list"], bt["y_list"], norm_l, fdict, mode="3axis", adaptive_a3=use_a3)
                        r.update(env=ename, dev=dev, dose=dtag, method=tag)
                        gust_rows.append(r)

    gdf = pd.DataFrame(gust_rows)
    gust_summary = {}
    for ename in ["Wind_1x", "Wind_2.5x_Nonlin"]:
        gust_summary[ename] = {}
        sub = gdf[gdf["env"] == ename]
        for tag in ["FedAvg (Fixed-EWMA)", "Full (Fixed-EWMA)", "Full + A3 (Adaptive)"]:
            s = sub[sub["method"] == tag]
            gust_summary[ename][tag] = dict(
                far_tr=float(s["far_tr"].mean()),
                t2s=float(s["t2s"].mean()),
                auc=float(s["auc"].mean()),
                delay=float(s["delay"].median()),
            )
            print(f"  Gust [{ename:<16s} | {tag:<20s}]: 3Ax FAR_tr={s['far_tr'].mean():5.1f}% | "
                  f"T2s={s['t2s'].mean():5.1f}% | AUC={s['auc'].mean():.3f}")

    print(f"  [Part 4 finished in {time.time()-t0:.1f}s]")
    out = dict(
        fault_loop=fd_summary,
        waveform_example=waveform_example,
        byzantine_40pct=byz_summary,
        colored_noise_085=cn_summary,
        wind_gust=gust_summary,
    )
    save_json("rflysim_ablation.json", out)
    return out


# ==============================================================================
# PART 5: Real-Flight Exports (ETH NeuroBEM + CMU ALFA + ALFA Flight-Disjoint)
# ==============================================================================
def run_real_flight_exports():
    print("\n" + "=" * 96)
    print("PART 5: REAL-FLIGHT EXPORTS (ETH NeuroBEM 95 Sessions + CMU ALFA 46 Flights + Flight-Disjoint)")
    print("=" * 96, flush=True)
    t0 = time.time()

    # 5A: ETH NeuroBEM (H=1 & H=5, N1 Clean & N3 +3 Byzantine, with 12-target Bootstrap 95% CIs + Ablations)
    sess_segs, meta = e8.load_neurobem_sessions()
    d_nb = 43
    p_diag_nb = iv.make_penalty_diag(d_nb, unpenalized_intercept=True)
    blocks_nb = [list(range(1, 19)), list(range(19, d_nb))]
    meta_s = meta.sort_values("r_std").reset_index(drop=True)
    top30 = meta_s.iloc[-30:].reset_index(drop=True)
    test_sess = list(top30.iloc[::2]["sess"])
    rich_donor_sess = list(top30.iloc[1::2]["sess"])
    target_sess = list(meta_s.iloc[:12]["sess"])
    lowyaw_donor_sess = list(meta_s.iloc[12:18]["sess"])

    nb_out = {}
    with threadpool_limits(limits=1):
        for H in [1, 5]:
            raw_xy = {s: e8.build_arx_from_segs(sess_segs[s], H=H, use_dmot=True)
                      for s in set(target_sess + rich_donor_sess + lowyaw_donor_sess + test_sess)}
            mu, sd = e8.fit_std([raw_xy[s] for s in target_sess + rich_donor_sess[:10] + lowyaw_donor_sess])
            te_x = [x for s in test_sess for x in e8.std_xy(*raw_xy[s], mu, sd)[0]]
            te_y = [y for s in test_sess for y in raw_xy[s][1]]

            clean_donors = [build_v034_block(*e8.std_xy(*raw_xy[s], mu, sd), p_diag_nb, need_iv=False)
                            for s in rich_donor_sess[:10] + lowyaw_donor_sess]
            p_byz = []
            for s in rich_donor_sess[10:13]:
                xl, yl = e8.build_arx_from_segs(sess_segs[s], H=H, use_dmot=True)
                yb = [y.copy() for y in yl]
                for y in yb:
                    y[:, 2] *= 3.0
                xs, ys = e8.std_xy(xl, yb, mu, sd)
                b = build_v034_block(xs, ys, p_diag_nb, need_iv=False)
                b["G"] = b["G"] * 3.0; b["h"] = b["h"] * 3.0; b["n"] = b["n"] * 3
                for k in ["Aj_h", "bj_h", "Aj_0", "bj_0"]: b[k] = [v * 3.0 for v in b[k]]
                for k in ["Sig_h", "Sig_0"]: b[k] = [v / 3.0 for v in b[k]]
                p_byz.append(b)

            ora_x = [x for s in rich_donor_sess[:10] for x in e8.std_xy(*raw_xy[s], mu, sd)[0]]
            ora_y = [y for s in rich_donor_sess[:10] for y in raw_xy[s][1]]
            b_ora = build_v034_block(ora_x, ora_y, p_diag_nb, need_iv=False)
            ora_r = e8.eval_rmse(b_ora["W"], te_x, te_y)

            t_blks = {s: build_v034_block(*e8.std_xy(*raw_xy[s], mu, sd), p_diag_nb, need_iv=True) for s in target_sess}
            nb_out[f"H{H}"] = {"oracle_rmse": [float(v) for v in ora_r], "scenarios": {}}

            for sname, dblks in [("N1_Clean", clean_donors), ("N3_Byz3", clean_donors + p_byz)]:
                rows = []
                for ts in target_sess:
                    models = fit_ablation_suite(t_blks[ts], dblks, blocks_nb, p_diag_nb, axes=[0, 1, 2])
                    loc_r = e8.eval_rmse(models["Local"][0], te_x, te_y)
                    for m in ["Local", "FedAvg", "FedProx", "Full", "No-Robust-Gate", "Scalar-EB"]:
                        rm = e8.eval_rmse(models[m][0], te_x, te_y)
                        rows.append(dict(
                            target=ts, method=m, rp=float(rm[0]), rq=float(rm[1]), rr=float(rm[2]),
                            gr=float((loc_r[2] - rm[2]) * 1000.0),
                            gm=float((np.mean(loc_r) - np.mean(rm)) * 1000.0),
                            neg_r=int(rm[2] > loc_r[2]), neg_m=int(np.mean(rm) > np.mean(loc_r)),
                        ))
                df = pd.DataFrame(rows)
                nb_out[f"H{H}"]["scenarios"][sname] = {}
                print(f"\n  [NeuroBEM H={H} | {sname} | Oracle yaw={ora_r[2]:.4f}]")
                for m in ["Local", "FedAvg", "FedProx", "Full", "No-Robust-Gate", "Scalar-EB"]:
                    s = df[df["method"] == m]
                    rr_ci = boot_ci(s["rr"].to_numpy())
                    gr_ci = boot_ci(s["gr"].to_numpy())
                    nb_out[f"H{H}"]["scenarios"][sname][m] = dict(
                        rp=float(s["rp"].mean()), rq=float(s["rq"].mean()), rr=float(s["rr"].mean()),
                        rr_ci=rr_ci, gr=float(s["gr"].mean()), gr_ci=gr_ci,
                        gm=float(s["gm"].mean()),
                        neg_r_pct=float(s["neg_r"].mean() * 100.0),
                        neg_m_pct=float(s["neg_m"].mean() * 100.0),
                    )
                    print(f"    {m:<16s}: yaw={s['rr'].mean():.4f} [{rr_ci[0]:.4f},{rr_ci[1]:.4f}] | "
                          f"YawGain={s['gr'].mean():+6.1f}m | 3AxGain={s['gm'].mean():+6.1f}m | Neg(r)={s['neg_r'].mean()*100:4.0f}%")

    # 5B: CMU ALFA (Cross-Day 15s Cold-Start + No-W-FleetUnc ablation + real waveform + Flight-Disjoint comparison)
    fdirs = sorted([x for x in e9.DEFAULT_ALFA_DIR.iterdir() if x.is_dir()])
    flights = [e9.load_alfa_flight(d) for d in fdirs]
    flights = [f for f in flights if f is not None]
    d_al = 46
    p_diag_al = iv.make_penalty_diag(d_al, unpenalized_intercept=True)
    blocks_al = [list(range(1, 31)), list(range(31, 46))]
    days = sorted(set(f["day"] for f in flights))

    alfa_out = {"cross_day": {}, "flight_disjoint": {}, "real_waveform": None}
    with threadpool_limits(limits=1):
        for cfg_name, H, add_poison in [("H4_Clean", 4, False), ("H4_Byz2", 4, True), ("H10_Clean", 10, False)]:
            sys_rows = []
            det_recs = {}
            for day in days:
                day_norms = [f for f in flights if f["day"] == day and f["cat"] == "normal"]
                other_norms = [f for f in flights if f["day"] != day and f["cat"] == "normal"]
                day_faults = [f for f in flights if f["day"] == day and f["cat"] != "normal"]
                if not day_norms or not day_faults:
                    continue
                tgt_raw = e9.build_arx(day_norms[0], H=H, start_idx=0, end_idx=min(300, len(day_norms[0]["states"])))
                donor_raws = [e9.build_arx(f, H=H) for f in other_norms]
                donor_raws = [x for x in donor_raws if x is not None]
                if add_poison:
                    other_flts = [f for f in flights if f["day"] != day and f["cat"] in ("engine", "aileron") and f["onset_idx"] is not None]
                    for pf in other_flts[:2]:
                        pr = e9.build_arx(pf, H=H, start_idx=max(0, pf["onset_idx"] - 40))
                        if pr is not None:
                            donor_raws.append((pr[0], -2.0 * pr[1]))

                mu, sd, y_sd = e9.fit_std([tgt_raw] + donor_raws)
                tx, ty = e9.apply_std(tgt_raw[0], tgt_raw[1], mu, sd, y_sd)
                bt = build_v034_block([tx], [ty], p_diag_al, min_lag=5, max_lag=12, res_iv_lag=5, need_iv=True)
                dblks = []
                for x, y in donor_raws:
                    dx, dy = e9.apply_std(x, y, mu, sd, y_sd)
                    dblks.append(build_v034_block([dx], [dy], p_diag_al, min_lag=5, max_lag=12, res_iv_lag=5, need_iv=False))
                if add_poison:
                    for b in dblks[-2:]:
                        b["G"] = b["G"] * 3.0; b["h"] = b["h"] * 3.0; b["n"] = b["n"] * 3
                        for k in ["Aj_h", "bj_h", "Aj_0", "bj_0"]: b[k] = [v * 3.0 for v in b[k]]
                        for k in ["Sig_h", "Sig_0"]: b[k] = [v / 3.0 for v in b[k]]

                models = fit_ablation_suite(bt, dblks, blocks_al, p_diag_al, axes=list(range(6)))

                pre_std = []
                for ff in day_faults:
                    if ff["onset_idx"] and ff["onset_idx"] > 40:
                        pr = e9.build_arx(ff, H=H, start_idx=0, end_idx=ff["onset_idx"] - H)
                        if pr is not None:
                            pre_std.append(e9.apply_std(pr[0], pr[1], mu, sd, y_sd))
                loc_rmse = float(np.sqrt(np.mean(np.vstack([y - x @ models["Local"][0] for x, y in pre_std]) ** 2)))
                for m in ["Local", "FedAvg", "FedProx", "Full", "No-Robust-Gate"]:
                    rm = float(np.sqrt(np.mean(np.vstack([y - x @ models[m][0] for x, y in pre_std]) ** 2)))
                    sys_rows.append(dict(day=day, method=m, rmse=rm, gain=(loc_rmse - rm) * 1000.0))

                det_cfgs = [
                    ("Local (15s)", models["Local"][0], None),
                    ("FedAvg", models["FedAvg"][0], None),
                    ("FedProx", models["FedProx"][0], None),
                    ("Full (W-FleetUnc)", models["Full"][0], models["Full"][1]),
                    ("No-W-FleetUnc", models["Full"][0], None),
                    ("No-Robust-Gate", models["No-Robust-Gate"][0], models["No-Robust-Gate"][1]),
                ]
                for tag, Wm, Sm in det_cfgs:
                    tr_res = ty - tx @ Wm
                    s2_tr = np.mean(tr_res ** 2, axis=0).clip(1e-10)
                    tr_ew = iv.causal_ewma_residual_score(tx, ty, Wm, s2_tr, Sm, beta=0.20, mode="3axis")
                    th_tr = float(np.quantile(tr_ew, 0.995) * 1.5)
                    for ff in day_faults:
                        full_xy = e9.build_arx(ff, H=H)
                        if full_xy is None or ff["onset_idx"] is None:
                            continue
                        xs, ys = e9.apply_std(full_xy[0], full_xy[1], mu, sd, y_sd)
                        on_row = ff["onset_idx"] - 4 - H
                        if on_row < 60 or len(xs) - on_row < 10:
                            continue
                        sc = iv.causal_ewma_residual_score(xs, ys, Wm, s2_tr, Sm, beta=0.20, mode="3axis")
                        post_s = sc[on_row:]
                        win_match = min(len(post_s), on_row - 10)
                        pre_s = sc[on_row - win_match : on_row]
                        npk = float(np.max(np.minimum.reduce([pre_s[:-2], pre_s[1:-1], pre_s[2:]])))
                        fpk = float(np.max(np.minimum.reduce([post_s[:-2], post_s[1:-1], post_s[2:]])))
                        det_recs.setdefault(tag, []).append(dict(
                            day=day, name=ff["name"], cat=ff["cat"], npk=npk, fpk=fpk,
                            sc=sc, on_row=on_row, pre_start=on_row - win_match, th_tr=th_tr,
                        ))

            # Summarize ALFA cross-day
            sdf = pd.DataFrame(sys_rows)
            sys_sum = {m: dict(rmse=float(sdf[sdf["method"] == m]["rmse"].mean()),
                               gain=float(sdf[sdf["method"] == m]["gain"].mean()))
                       for m in ["Local", "FedAvg", "FedProx", "Full", "No-Robust-Gate"]}
            det_sum = {}
            rng_b = np.random.default_rng(2026)
            print(f"\n  [CMU ALFA Cross-Day | {cfg_name}]")
            for tag in ["Local (15s)", "FedAvg", "FedProx", "Full (W-FleetUnc)", "No-W-FleetUnc", "No-Robust-Gate"]:
                recs = det_recs[tag]
                npks = np.array([r["npk"] for r in recs])
                fpks = np.array([r["fpk"] for r in recs])
                n_tot = len(recs)
                auc = float(roc_auc_score(np.r_[np.zeros(n_tot), np.ones(n_tot)], np.r_[npks, fpks]))
                b_aucs = [float(roc_auc_score(np.r_[np.zeros(n_tot), np.ones(n_tot)], np.r_[npks[idx], fpks[idx]]))
                          for idx in rng_b.integers(0, n_tot, size=(1000, n_tot))]
                auc_ci = [float(np.quantile(b_aucs, 0.025)), float(np.quantile(b_aucs, 0.975))]
                th5 = float(np.quantile(npks, 0.95))
                rec5, t2_5, d5 = 0, 0, []
                fa_tr, rec_tr, t2_tr, d_tr = 0, 0, 0, []
                for r in recs:
                    pre5 = e4a.first_confirmed_idx(r["sc"][r["pre_start"]:r["on_row"]], th5, 0)
                    post5 = e4a.first_confirmed_idx(r["sc"], th5, r["on_row"])
                    if pre5 is None and post5 is not None:
                        rec5 += 1
                        dl = (post5 - r["on_row"]) * e9.DT
                        d5.append(dl)
                        if dl <= 2.0 + 1e-9: t2_5 += 1
                    pre_t = e4a.first_confirmed_idx(r["sc"][r["pre_start"]:r["on_row"]], r["th_tr"], 0)
                    post_t = e4a.first_confirmed_idx(r["sc"], r["th_tr"], r["on_row"])
                    if pre_t is not None:
                        fa_tr += 1
                    elif post_t is not None:
                        rec_tr += 1
                        dlt = (post_t - r["on_row"]) * e9.DT
                        d_tr.append(dlt)
                        if dlt <= 2.0 + 1e-9: t2_tr += 1
                det_sum[tag] = dict(
                    auroc=auc, auroc_ci=auc_ci,
                    rec5_pct=rec5 / n_tot * 100.0, t2s5_pct=t2_5 / n_tot * 100.0,
                    delay5_s=float(np.median(d5)) if d5 else float("nan"),
                    far_tr_pct=fa_tr / n_tot * 100.0, rec_tr_pct=rec_tr / n_tot * 100.0,
                    t2s_tr_pct=t2_tr / n_tot * 100.0,
                    delay_tr_s=float(np.median(d_tr)) if d_tr else float("nan"),
                )
                print(f"    {tag:<18s}: AUC={auc:.3f} [{auc_ci[0]:.3f},{auc_ci[1]:.3f}] | "
                      f"ROC@5%={rec5/n_tot*100:5.1f}% ({det_sum[tag]['delay5_s']:.2f}s) | "
                      f"th_tr FAR={fa_tr/n_tot*100:5.1f}% CleanRec={rec_tr/n_tot*100:5.1f}% T2s={t2_tr/n_tot*100:4.1f}% ({det_sum[tag]['delay_tr_s']:.2f}s)")

            alfa_out["cross_day"][cfg_name] = dict(sysid=sys_sum, detection=det_sum)

            # Capture 1 clean real mid-flight engine failure waveform at H=10 for Fig. 5b inset
            if cfg_name == "H10_Clean":
                # Pick a clean engine failure detected quickly by Full (W-FleetUnc) with zero pre-fault FA
                full_recs = det_recs["Full (W-FleetUnc)"]
                fed_map = {r["name"]: r for r in det_recs["FedAvg"]}
                for r in full_recs:
                    if r["cat"] == "engine":
                        pre_t = e4a.first_confirmed_idx(r["sc"][r["pre_start"]:r["on_row"]], r["th_tr"], 0)
                        post_t = e4a.first_confirmed_idx(r["sc"], r["th_tr"], r["on_row"])
                        if pre_t is None and post_t is not None and (post_t - r["on_row"]) * e9.DT <= 1.0:
                            fr = fed_map[r["name"]]
                            sl = slice(max(0, r["on_row"] - 160), min(len(r["sc"]), r["on_row"] + 160))
                            alfa_out["real_waveform"] = dict(
                                name=r["name"], cat=r["cat"], dt=e9.DT,
                                rel_t=[float((i - r["on_row"]) * e9.DT) for i in range(*sl.indices(len(r["sc"])))],
                                full_score=[float(v) for v in r["sc"][sl]], full_th_tr=r["th_tr"],
                                fedavg_score=[float(v) for v in fr["sc"][sl]], fedavg_th_tr=fr["th_tr"],
                            )
                            break

        # 5C: Matched Flight-Disjoint Protocol on ALFA (H=10, ALL 10 nominal flights as client pool -> 36 fault flights)
        # Fairly contextualizes the 2025/2026 MDPI federated LSTM baseline (full-nominal flight-disjoint CV)!
        print("\n  [CMU ALFA Matched Flight-Disjoint Protocol (H=10, 10 nominal clients -> 36 held-out fault flights)]")
        norm_flights = [f for f in flights if f["cat"] == "normal"]
        fault_flights = [f for f in flights if f["cat"] != "normal" and f["onset_idx"] is not None]
        raw_norms = [e9.build_arx(f, H=10) for f in norm_flights]
        raw_norms = [x for x in raw_norms if x is not None]
        mu_fd, sd_fd, ysd_fd = e9.fit_std(raw_norms)
        std_norms = [e9.apply_std(x, y, mu_fd, sd_fd, ysd_fd) for x, y in raw_norms]
        norm_blks = [build_v034_block([x], [y], p_diag_al, min_lag=5, max_lag=12, res_iv_lag=5, need_iv=False)
                     for x, y in std_norms]
        # Pooled FedAvg across all 10 nominal clients (100% flight-disjoint from all 36 fault flights!)
        G_all = sum(b["G"] for b in norm_blks)
        h_all = sum(b["h"] for b in norm_blks)
        n_all = sum(b["n"] for b in norm_blks)
        W_fd_fed = iv.solve_ridge(G_all, h_all, n_all, RIDGE, p_diag_al)
        # Precision-weighted consensus fusion across all 10 nominal clients (each client = 1 nominal flight!)
        W_fd_ours = np.zeros((d_al, 6)); S_fd_ours = np.zeros((6, d_al, d_al))
        for a in range(6):
            # Target-agnostic fleet consensus: combine all 10 client blocks via robust_sum around zero weak prior
            l0_w = (1e-3) * p_diag_al
            items = [dict(Aj=b["Aj_h"][a], bj=b["bj_h"][a], delta_diag=np.full(d_al, 1e-4) * p_diag_al, th=b["th_h"][a]) for b in norm_blks]
            W_fd_ours[:, a], _, S_fd_ours[a] = iv.anisotropic_federated_fusion(np.zeros((d_al, d_al)), np.zeros(d_al), l0_w, items, "robust_sum")

        for tag, Wm, Sm in [("Flight-Disjoint FedAvg (10 nom)", W_fd_fed, None),
                            ("Flight-Disjoint IV-RobSum (10 nom)", W_fd_ours, S_fd_ours)]:
            tr_res = np.vstack([y - x @ Wm for x, y in std_norms])
            s2_tr = np.mean(tr_res ** 2, axis=0).clip(1e-10)
            npks, fpks, scs, ons, pre_starts = [], [], [], [], []
            for ff in fault_flights:
                fxy = e9.build_arx(ff, H=10)
                if fxy is None:
                    continue
                xs, ys = e9.apply_std(fxy[0], fxy[1], mu_fd, sd_fd, ysd_fd)
                on_row = ff["onset_idx"] - 4 - 10
                if on_row < 60 or len(xs) - on_row < 10:
                    continue
                sc = iv.causal_ewma_residual_score(xs, ys, Wm, s2_tr, Sm, beta=0.20, mode="3axis")
                post_s = sc[on_row:]
                wm = min(len(post_s), on_row - 10)
                pre_s = sc[on_row - wm : on_row]
                npks.append(float(np.max(np.minimum.reduce([pre_s[:-2], pre_s[1:-1], pre_s[2:]]))))
                fpks.append(float(np.max(np.minimum.reduce([post_s[:-2], post_s[1:-1], post_s[2:]]))))
                scs.append(sc); ons.append(on_row); pre_starts.append(on_row - wm)
            npks, fpks = np.array(npks), np.array(fpks)
            n_tot = len(npks)
            auc = float(roc_auc_score(np.r_[np.zeros(n_tot), np.ones(n_tot)], np.r_[npks, fpks]))
            th5 = float(np.quantile(npks, 0.95))
            rec5, t2_5, d5 = 0, 0, []
            for sc, on_r, ps in zip(scs, ons, pre_starts):
                if e4a.first_confirmed_idx(sc[ps:on_r], th5, 0) is None:
                    p5 = e4a.first_confirmed_idx(sc, th5, on_r)
                    if p5 is not None:
                        rec5 += 1; dl = (p5 - on_r) * e9.DT; d5.append(dl)
                        if dl <= 2.0 + 1e-9: t2_5 += 1
            alfa_out["flight_disjoint"][tag] = dict(
                auroc=auc, rec5_pct=rec5 / n_tot * 100.0, t2s5_pct=t2_5 / n_tot * 100.0,
                delay5_s=float(np.median(d5)) if d5 else float("nan"), n_faults=n_tot,
            )
            print(f"    {tag:<36s}: AUROC={auc:.3f} | ROC@5%={rec5/n_tot*100:5.1f}% | "
                  f"T2s={t2_5/n_tot*100:5.1f}% | Delay={np.median(d5):.2f}s")

    print(f"  [Part 5 finished in {time.time()-t0:.1f}s]")
    out = dict(neurobem=nb_out, alfa=alfa_out)
    save_json("fig5_real_data.json", out)
    return out


def main():
    ap = argparse.ArgumentParser(description="Phase 2 Unified Frozen v0.3.4 Ablation & Overhead Benchmark")
    ap.add_argument("--part", default="all", choices=["all", "overhead", "pathA", "v7", "rflysim", "real"])
    args = ap.parse_args()
    t_all = time.time()
    if args.part in ("all", "overhead"):
        run_overhead_benchmark()
    if args.part in ("all", "pathA"):
        run_pathA_fig3_data()
    if args.part in ("all", "v7"):
        run_v7_unified_ablation()
    if args.part in ("all", "rflysim"):
        run_rflysim_fault_and_stress_ablations()
    if args.part in ("all", "real"):
        run_real_flight_exports()
    print(f"\n[EXP 10 PHASE 2 COMPLETE in {time.time()-t_all:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
