"""
Experiment 8: Unmodified v0.2 Out-of-the-Box Generalization on ETH Zurich NeuroBEM
==================================================================================
100% REAL agile quadrotor flight data (74.9 min, 95 flight sessions across 4 days:
2021-02-03, 02-05, 02-18, 02-23; 400 Hz downsampled cleanly to 50 Hz = 20 ms).
ZERO modifications to iv_afedsysid.py (exact same v0.2 code as RflySim)!

Physical 2-Group ARX (exact same State A vs Input B structure):
  - Outputs: H-step angular-velocity increment [dp, dq, dr] (tested at H=1 [20ms] & H=5 [100ms])
  - State block A (15 + 3 = 18d): 5 lags of body rates [p, q, r] + Euler gyroscopic [p*q, q*r, p*r]
  - Input block B (20d): 5 lags of physical squared motor speeds [m1^2..m4^2] (in (krad/s)^2)
    (plus check adding motor angular accel dmot [dm1..dm4] for rotor-inertia yaw torque!)

Scenarios (ALL strictly session-disjoint — ZERO temporal overlap between target, donors, and test!):
  N1 — Clean Real Multi-Session Transfer (12 low-yaw real targets, 12 real donors: 8 rich-yaw + 4 low-yaw)
  N2 — Real Fleet + 2 Poisoned / Precision-Inflated Byzantine Donors (Attack 2D on REAL NeuroBEM data!)
  N3 — Cross-Regime Aerodynamic Heterogeneity (gentle target + mix of gentle/rich + extreme 15m/s racing donors)
"""
import argparse
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

PILOT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PILOT_DIR.parent
DEFAULT_ZIP_PATH = REPO_ROOT / "datasets" / "neurobem" / "processed_data.zip"
sys.path.insert(0, str(PILOT_DIR))
import iv_afedsysid as iv  # noqa: E402

RIDGE = 1e-3
OFFSET = 0.03
STRIDE_50HZ = 8  # 400 Hz / 8 = 50 Hz (dt = 20 ms)


def load_neurobem_sessions(zip_path: Path = DEFAULT_ZIP_PATH):
    """Load all 95 sessions from NeuroBEM zip downsampled cleanly to 50 Hz."""
    z = zipfile.ZipFile(zip_path)
    csvs = sorted([n for n in z.namelist() if n.endswith(".csv")])
    cols = ["t", "ang vel x", "ang vel y", "ang vel z",
            "mot 1", "mot 2", "mot 3", "mot 4",
            "dmot 1", "dmot 2", "dmot 3", "dmot 4",
            "vel x", "vel y", "vel z", "vbat"]
    sess_segs = {}
    sess_meta = []
    for name in csvs:
        sess = name.split("/")[-1].split("_seg_")[0]
        with z.open(name) as f:
            df = pd.read_csv(f, usecols=cols)
        # Downsample cleanly by stride 8 (400 Hz -> 50 Hz)
        arr = df.to_numpy(dtype=np.float64)[::STRIDE_50HZ]
        if len(arr) < 40:
            continue
        sess_segs.setdefault(sess, []).append(arr)
    for sess, segs in sorted(sess_segs.items()):
        cat = np.vstack(segs)
        spd = np.sqrt(cat[:, 12]**2 + cat[:, 13]**2 + cat[:, 14]**2)
        sess_meta.append(dict(
            sess=sess, day=sess.split("_")[1][:10], n50=len(cat), sec=len(cat)*0.02,
            p_std=float(np.std(cat[:, 1])), q_std=float(np.std(cat[:, 2])), r_std=float(np.std(cat[:, 3])),
            g_max=float(np.max(np.abs(cat[:, 1:4]))), v_max=float(np.max(spd)),
            v_mean=float(np.mean(spd)), vbat=float(np.mean(cat[:, 15])),
        ))
    return sess_segs, pd.DataFrame(sess_meta)


def build_arx_from_segs(segs, H=1, use_dmot=True):
    """
    Build strictly causal ARX (x_list, y_list) from list of 50 Hz segment arrays.
    Columns of arr:
      1..3  : gyro [p, q, r]
      4..7  : mot 1..4 [rad/s] -> m^2 / 1e6 (physical thrust/torque!)
      8..11 : dmot 1..4 [rad/s^2] -> dm / 1e4 (physical rotor-inertia yaw torque!)
    """
    x_list, y_list = [], []
    for arr in segs:
        N = len(arr)
        if N < 15 + H:
            continue
        end = np.arange(4, N - H)
        lag = end[:, None] - np.arange(5)
        g = arr[:, 1:4]
        m2 = (arr[:, 4:8] ** 2) / 1e6
        dm = arr[:, 8:12] / 1e4

        gyro_lag = g[lag].reshape(len(end), 15)
        g0 = g[end]
        quad = np.column_stack([g0[:, 0] * g0[:, 1], g0[:, 1] * g0[:, 2], g0[:, 0] * g0[:, 2]])
        m2_lag = m2[lag].reshape(len(end), 20)
        if use_dmot:
            dm_lag = dm[end]  # current 4 motor accelerations (4 dims)
            x = np.column_stack([np.ones(len(end)), gyro_lag, quad, m2_lag, dm_lag])  # 1 + 18 + 24 = 43 dims
        else:
            x = np.column_stack([np.ones(len(end)), gyro_lag, quad, m2_lag])          # 1 + 18 + 20 = 39 dims
        y = g[end + H] - g[end]
        x_list.append(x)
        y_list.append(y)
    return x_list, y_list


def fit_std(xy_pairs):
    X = np.vstack([x for xl, _ in xy_pairs for x in xl])
    mu = X[:, 1:].mean(axis=0)
    sd = X[:, 1:].std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return mu, sd


def std_xy(x_list, y_list, mu, sd):
    out_x = []
    for x in x_list:
        xs = x.copy()
        xs[:, 1:] = (xs[:, 1:] - mu) / sd
        out_x.append(xs)
    return out_x, y_list


def build_block(
    x_list, y_list, p_diag, min_lag=5, max_lag=11, need_iv=True,
    res_source="iv", residual_iv_lag=None, fixed_lag=None,
):
    xf = np.vstack(x_list)
    yf = np.vstack(y_list)
    n, d = xf.shape
    G = xf.T @ xf
    h = xf.T @ yf
    W = iv.solve_ridge(G, h, n, RIDGE, p_diag)
    res_ridge = [y_list[i] - x_list[i] @ W for i in range(len(x_list))]
    res_lag = int(min_lag if residual_iv_lag is None else residual_iv_lag)
    iv_diag = iv.diagnose_iv_identifiability(x_list, lag=res_lag)
    if res_source == "iv":
        # v0.3.4 (R16/F1): Independent `residual_iv_lag` for 1st-stage 2SLS/IV residuals.
        res_hac, _ = iv.compute_first_stage_iv_residuals(x_list, y_list, RIDGE, p_diag, lag=res_lag)
    elif res_source == "ridge":
        res_hac = res_ridge
    else:
        raise ValueError(f"Unknown res_source: {res_source}")

    # v0.1 fixed L=5
    s2_1 = iv.hac_variance_flights(res_ridge, L_nw=min_lag)
    Aj1, bj1, Sig1, th1 = [], [], [], []
    for a in range(3):
        Aj = G / s2_1[a]; bj = h[:, a] / s2_1[a]
        l0 = (n * RIDGE / s2_1[a]) * p_diag; l0[0] = 1e-10
        Sj = np.linalg.inv(Aj + np.diag(l0)); Sj = 0.5 * (Sj + Sj.T)
        Aj1.append(Aj); bj1.append(bj); Sig1.append(Sj); th1.append(Sj @ bj)

    # v0.3.4: Optional fixed_lag (T3-A path) vs default A1 Bartlett-ACF adaptive lag (empirical branch)
    if fixed_lag is not None:
        lags = [int(fixed_lag)] * 3
    else:
        lags = iv.select_adaptive_iv_lag(res_hac, min_lag=min_lag, max_lag=max_lag)
    s2_2 = iv.hac_variance_flights_per_axis(res_hac, [iv.newey_west_bandwidth(n, min_bw=L) for L in lags])
    Aj2, bj2, Sig2, th2 = [], [], [], []
    for a in range(3):
        Aj = G / s2_2[a]; bj = h[:, a] / s2_2[a]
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
    return dict(n=n, G=G, h=h, W=W, s2_1=s2_1, Aj1=Aj1, bj1=bj1, Sig1=Sig1, th1=th1, iv1=iv1,
                s2_2=s2_2, Aj2=Aj2, bj2=bj2, Sig2=Sig2, th2=th2, iv2=iv2, lags=lags,
                iv_diag=iv_diag, res_lag=res_lag)


def eval_rmse(W, x_list, y_list):
    errs = np.vstack([y - x @ W for x, y in zip(x_list, y_list)])
    return np.sqrt(np.mean(errs ** 2, axis=0))


def make_poisoned_real_donor(
    segs, H, use_dmot, mu, sd, p_diag, kind="yaw_3x_inflated",
    res_source="iv", residual_iv_lag=None, fixed_lag=None,
):
    """Create a realistic faulty/poisoned real donor (e.g., corrupted yaw actuator gain or inverted yaw + 3x precision inflation)."""
    x_list, y_list = build_arx_from_segs(segs, H=H, use_dmot=use_dmot)
    # Corrupt ONLY yaw output (real-world inverted or 3x-miscalibrated yaw torque/gyro!)
    y_bad = []
    for y in y_list:
        yb = y.copy()
        if kind == "yaw_3x_inflated":
            yb[:, 2] *= 3.0
        elif kind == "yaw_invert":
            yb[:, 2] *= -1.0
        y_bad.append(yb)
    xs, ys = std_xy(x_list, y_bad, mu, sd)
    # C3: Propagate residual_iv_lag & fixed_lag consistently to poisoned donors too!
    b = build_block(xs, ys, p_diag, need_iv=False, res_source=res_source,
                    residual_iv_lag=residual_iv_lag, fixed_lag=fixed_lag)
    if kind == "yaw_3x_inflated":
        b["G"] = b["G"] * 3.0; b["h"] = b["h"] * 3.0; b["n"] = b["n"] * 3
        for k in ["Aj1", "bj1", "Aj2", "bj2"]: b[k] = [v * 3.0 for v in b[k]]
        for k in ["Sig1", "Sig2"]: b[k] = [v / 3.0 for v in b[k]]
    return b


def run_benchmark(sess_segs, meta, H=1, use_dmot=True, res_source="iv", residual_iv_lag=None, fixed_lag=None):
    d = 43 if use_dmot else 39
    p_diag = iv.make_penalty_diag(d, unpenalized_intercept=True)
    # Exact same domain-agnostic 2-Group partition: State A (gyro + Euler quad) vs Input B (motors)
    blocks_2grp = [list(range(1, 19)), list(range(19, d))]

    # Split 95 real sessions cleanly with ZERO overlap:
    # 1. Held-out unseen test set: 15 rich/diverse real sessions (every 2nd among top-30 yaw sessions -> 15 test!)
    meta_s = meta.sort_values("r_std").reset_index(drop=True)
    top30 = meta_s.iloc[-30:].reset_index(drop=True)
    test_sess = list(top30.iloc[::2]["sess"])        # 15 unseen rich-yaw agile sessions
    rich_donor_sess = list(top30.iloc[1::2]["sess"]) # 15 rich-yaw donor sessions (disjoint!)

    # 2. Target clients: 12 lowest-yaw real flight sessions (r_std = 0.014 .. 0.033 rad/s!)
    target_sess = list(meta_s.iloc[:12]["sess"])
    # 3. Low-yaw (rank-deficient) donor clients: next 6 low-yaw sessions (indices 12..17)
    lowyaw_donor_sess = list(meta_s.iloc[12:18]["sess"])

    res_lag_eff = 5 if residual_iv_lag is None else int(residual_iv_lag)
    lag_mode_str = f"fixed_lag={fixed_lag}" if fixed_lag is not None else "A1_adaptive(5..11)"
    print(f"\n" + "=" * 96)
    print(f"EXP 8: ETH NeuroBEM REAL QUADROTOR | H={H} ({H*20} ms) | d={d} | res={res_source}(lag={res_lag_eff}) | iv_lag={lag_mode_str}")
    print(f"Targets: 12 low-yaw real sessions (r_std {meta_s.iloc[0].r_std:.3f}..{meta_s.iloc[11].r_std:.3f} rad/s)")
    print(f"Donors : 10 rich-yaw (r_std > 0.20) + 6 low-yaw real sessions | Test: 15 unseen agile sessions")
    print("=" * 96, flush=True)

    # Pre-build raw ARX pairs
    raw_xy = {s: build_arx_from_segs(sess_segs[s], H=H, use_dmot=use_dmot)
              for s in set(target_sess + rich_donor_sess + lowyaw_donor_sess + test_sess)}
    # Fit feature standardization strictly on non-test sessions
    mu, sd = fit_std([raw_xy[s] for s in target_sess + rich_donor_sess[:10] + lowyaw_donor_sess])

    te_x = [x for s in test_sess for x in std_xy(*raw_xy[s], mu, sd)[0]]
    te_y = [y for s in test_sess for y in raw_xy[s][1]]

    # Build clean donor pool: 10 rich-yaw + 6 low-yaw = 16 honest real donor sessions
    clean_donors = [
        build_block(*std_xy(*raw_xy[s], mu, sd), p_diag, need_iv=False,
                    res_source=res_source, residual_iv_lag=res_lag_eff, fixed_lag=fixed_lag)
        for s in rich_donor_sess[:10] + lowyaw_donor_sess
    ]
    # C3: Pass res_lag_eff & fixed_lag consistently to poisoned donors too!
    p_inv = [make_poisoned_real_donor(sess_segs[rich_donor_sess[10]], H, use_dmot, mu, sd, p_diag,
                                      "yaw_invert", res_source=res_source, residual_iv_lag=res_lag_eff, fixed_lag=fixed_lag)]
    p_byz = [make_poisoned_real_donor(sess_segs[s], H, use_dmot, mu, sd, p_diag,
                                      "yaw_3x_inflated", res_source=res_source, residual_iv_lag=res_lag_eff, fixed_lag=fixed_lag)
             for s in rich_donor_sess[10:13]]

    # Oracle trained on all 10 rich-yaw donor sessions combined
    ora_x = [x for s in rich_donor_sess[:10] for x in std_xy(*raw_xy[s], mu, sd)[0]]
    ora_y = [y for s in rich_donor_sess[:10] for y in raw_xy[s][1]]
    b_ora = build_block(ora_x, ora_y, p_diag, need_iv=False, res_source=res_source,
                        residual_iv_lag=res_lag_eff, fixed_lag=fixed_lag)
    ora_r = eval_rmse(b_ora["W"], te_x, te_y)
    print(f"Reference Oracle (10 rich-yaw real sessions pooled) Test RMSE (p/q/r): "
          f"{ora_r[0]:.4f} / {ora_r[1]:.4f} / {ora_r[2]:.4f}", flush=True)

    # Pre-build target blocks & print C1/C2 3-part Identifiability & Applicability Diagnostic
    t_blks = {
        s: build_block(*std_xy(*raw_xy[s], mu, sd), p_diag, need_iv=True,
                       res_source=res_source, residual_iv_lag=res_lag_eff, fixed_lag=fixed_lag)
        for s in target_sess
    }
    t_diags = [t_blks[s]["iv_diag"] for s in target_sess]
    d_all_diags = [b["iv_diag"] for b in clean_donors]       # ALL 16 honest donors (10 rich + 6 low-yaw)
    d_rich_diags = d_all_diags[:10]
    d_low_diags = d_all_diags[10:]
    p_diags = [b["iv_diag"] for b in p_inv + p_byz]
    t_full = sum(int(x["is_full_rank"]) for x in t_diags)
    d_full_all = sum(int(x["is_full_rank"]) for x in d_all_diags)
    empirical_id_ok = (t_full == len(t_diags)) and (d_full_all == len(d_all_diags))
    # C1/C2: Empirical full-rank alone NEVER certifies population E[z_t eta_t]=0, and A1 adaptive lag
    # belongs to the empirical A1 algorithm branch rather than fixed-lag T3-A!
    branch_lbl = (
        "A1 adaptive empirical branch (weak-excitation finite-sample approx)"
        if fixed_lag is None
        else ("Fixed-lag empirical approx (real-data E[z_t eta_t]=0 unverified)" if empirical_id_ok else "Fixed-lag weak-excitation approx")
    )
    print(
        f"[C1/C2 Gamma_ZX Diag | res_lag={res_lag_eff}] Targets={t_full}/{len(t_diags)} (med_rank={np.median([x['num_rank'] for x in t_diags]):.0f}/{d}, "
        f"med_cond={np.median([x['cond'] for x in t_diags]):.1e}) | "
        f"ALL Clean Donors={d_full_all}/{len(d_all_diags)} (rich={sum(int(x['is_full_rank']) for x in d_rich_diags)}/10, "
        f"lowyaw={sum(int(x['is_full_rank']) for x in d_low_diags)}/6) | "
        f"Poisoned={sum(int(x['is_full_rank']) for x in p_diags)}/{len(p_diags)} (res_lags={sorted(set(b['res_lag'] for b in clean_donors + p_inv + p_byz))})\n"
        f"  -> empirical_id_ok={empirical_id_ok} | instrument_validity=assumed/unverified_on_real_data | branch={branch_lbl}",
        flush=True,
    )

    scenarios = [
        ("N1: Clean Real Fleet (10 rich-yaw + 6 low-yaw real sessions -> 12 low-yaw targets)", clean_donors),
        ("N2: Real Fleet + 1 Stealthy Yaw-INVERTED (-1x) Faulty Donor", clean_donors + p_inv),
        ("N3: Real Fleet + 3 Byzantine (3x-Yaw + 3x-Precision-Inflated) Donors", clean_donors + p_byz),
    ]

    with threadpool_limits(limits=1):
        for sname, dblks in scenarios:
            rows = []
            lags_seen = []
            for ts in target_sess:
                bt = t_blks[ts]
                lags_seen.append(bt["lags"][2])
                nt, Gt, ht = bt["n"], bt["G"], bt["h"]
                W_loc = bt["W"]
                G_all = Gt + sum(b["G"] for b in dblks)
                h_all = ht + sum(b["h"] for b in dblks)
                n_all = nt + sum(b["n"] for b in dblks)
                W_fed = iv.solve_ridge(G_all, h_all, n_all, RIDGE, p_diag)
                Pmat = np.diag(p_diag)
                W_prox = np.linalg.solve(Gt / nt + (RIDGE + OFFSET) * Pmat, ht / nt + OFFSET * Pmat @ W_fed)

                W_v1_avg = np.zeros((d, 3)); W_v1_sum = np.zeros((d, 3)); W_v2_rob = np.zeros((d, 3))
                At1_iv, bt1_iv, st1_iv = bt["iv1"]
                At2_iv, bt2_iv, st2_iv = bt["iv2"]
                for a in range(3):
                    At1, bt1 = bt["Aj1"][a], bt["bj1"][a]
                    l0_1 = (nt * RIDGE / bt["s2_1"][a]) * p_diag
                    it1 = []
                    for b in dblks:
                        d1, _ = iv.fit_iv_eb_blocks(At1_iv[a], bt1_iv[a], st1_iv[a], b["Sig1"][a], b["th1"][a], blocks_2grp, p_diag)
                        it1.append(dict(Aj=b["Aj1"][a], bj=b["bj1"][a], delta_diag=d1, th=b["th1"][a]))
                    W_v1_avg[:, a], _, _ = iv.anisotropic_federated_fusion(At1, bt1, l0_1, it1, "avg")
                    W_v1_sum[:, a], _, _ = iv.anisotropic_federated_fusion(At1, bt1, l0_1, it1, "sum")

                    At2, bt2 = bt["Aj2"][a], bt["bj2"][a]
                    l0_2 = (nt * RIDGE / bt["s2_2"][a]) * p_diag
                    it2 = []
                    for b in dblks:
                        d2, _ = iv.fit_iv_eb_blocks(At2_iv[a], bt2_iv[a], st2_iv[a], b["Sig2"][a], b["th2"][a], blocks_2grp, p_diag)
                        it2.append(dict(Aj=b["Aj2"][a], bj=b["bj2"][a], delta_diag=d2, th=b["th2"][a]))
                    W_v2_rob[:, a], _, _ = iv.anisotropic_federated_fusion(At2, bt2, l0_2, it2, "robust_sum")

                loc_r = eval_rmse(W_loc, te_x, te_y)
                for m, Wm in [
                    ("Local (Real)", W_loc),
                    ("FedAvg", W_fed),
                    ("FedProx", W_prox),
                    ("v0.1 2Grp(Avg)", W_v1_avg),
                    ("v0.1 2GrpSum", W_v1_sum),
                    ("v0.2 AdaptRobSum", W_v2_rob),
                ]:
                    rm = eval_rmse(Wm, te_x, te_y)
                    rows.append(dict(
                        method=m, rp=rm[0], rq=rm[1], rr=rm[2],
                        gp=(loc_r[0] - rm[0]) * 1000, gq=(loc_r[1] - rm[1]) * 1000,
                        gr=(loc_r[2] - rm[2]) * 1000, gm=(np.mean(loc_r) - np.mean(rm)) * 1000,
                        neg_r=int(rm[2] > loc_r[2]), neg_m=int(np.mean(rm) > np.mean(loc_r)),
                    ))
            df = pd.DataFrame(rows)
            print(f"\n--- {sname} [v0.2 auto-yaw-lags={sorted(set(lags_seen))}] ---")
            print(f"{'Method':<18s} | {'p RMSE':>7s} {'q RMSE':>7s} {'r RMSE':>7s} | {'Yaw Gain':>9s} {'3Ax Gain':>9s} | {'Neg% (r/3Ax)':>12s}")
            for m in ["Local (Real)", "FedAvg", "FedProx", "v0.1 2Grp(Avg)", "v0.1 2GrpSum", "v0.2 AdaptRobSum"]:
                s = df[df["method"] == m]
                print(f"{m:<18s} | {s.rp.mean():7.4f} {s.rq.mean():7.4f} {s.rr.mean():7.4f} | "
                      f"{s.gr.mean():+8.1f}m {s.gm.mean():+8.1f}m | {s.neg_r.mean()*100:4.0f}% / {s.neg_m.mean()*100:4.0f}%")


def main():
    ap = argparse.ArgumentParser(description="Exp 8: ETH NeuroBEM Real Quadrotor Benchmark")
    ap.add_argument("--data-zip", type=Path, default=DEFAULT_ZIP_PATH, help="Path to NeuroBEM processed_data.zip")
    ap.add_argument("--res-source", choices=["iv", "ridge", "both"], default="iv",
                    help="Residual source for GMM-HAC: 'iv' (1st-stage 2SLS), 'ridge' (approx), or 'both'")
    ap.add_argument("--res-iv-lag", type=int, default=5,
                    help="Independent lag for 1st-stage IV residual estimator (must satisfy lag >= L_x + m_e for T3-A)")
    ap.add_argument("--fixed-lag", type=int, default=None,
                    help="Optional fixed IV compression lag (omitted -> A1 adaptive lag empirical branch)")
    args = ap.parse_args()

    t0 = time.time()
    print(f"Loading 95 real quadrotor flight sessions from {args.data_zip}...", flush=True)
    sess_segs, meta = load_neurobem_sessions(args.data_zip)
    print(f"Loaded {len(meta)} sessions in {time.time()-t0:.1f}s.", flush=True)
    sources = ["iv", "ridge"] if args.res_source == "both" else [args.res_source]
    for src in sources:
        run_benchmark(sess_segs, meta, H=1, use_dmot=True, res_source=src,
                      residual_iv_lag=args.res_iv_lag, fixed_lag=args.fixed_lag)
        run_benchmark(sess_segs, meta, H=5, use_dmot=True, res_source=src,
                      residual_iv_lag=args.res_iv_lag, fixed_lag=args.fixed_lag)
    print(f"\n[Exp 8 finished in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
