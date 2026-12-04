"""
Experiment 2: Zero-Label Unsupervised Head-to-Head on GPT's EXACT
federated_sysid_pilot_v7 Held-Out Benchmark (T1-T4, Base & Alt Controllers).

Strictly ZERO tuning on T1-T4 (or any historical labeled devices J-N / C1-C4).
All Empirical Bayes parameters are estimated purely from the target's own 4 training
flights and donors' sufficient statistics via Newey-West HAC variance + Exact Marginal Likelihood.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

PILOT_DIR = Path(__file__).resolve().parent
ROOT = PILOT_DIR.parent
V7 = ROOT / "federated_sysid_pilot_v7" / "results"
sys.path.insert(0, str(ROOT / "federated_sysid_pilot_v7"))
from arx import design, P, RIDGE, OFFSET  # noqa: E402


def hac_variance(res_flights, L_nw=5):
    """
    Newey-West (Bartlett) autocorrelation-robust variance per output axis
    for H=5 step-ahead overlapping ARX residuals.
    res_flights: shape (n_flights, T, 3)
    """
    n_f, T, _ = res_flights.shape
    g0 = np.mean(res_flights ** 2, axis=(0, 1))
    s = g0.copy()
    for lag in range(1, L_nw + 1):
        w = 1.0 - lag / (L_nw + 1.0)
        gl = np.mean(res_flights[:, :-lag, :] * res_flights[:, lag:, :], axis=(0, 1))
        s = s + 2.0 * w * gl
    # Never go below g0 (white-noise floor)
    return np.maximum(s, g0)


def solve_local_ridge(G, h, n):
    """Exact v7 local ARX/Ridge solver."""
    return np.linalg.solve(G / n + RIDGE * P, h / n)


def eb_nll_scalar(At, bt, st, Aj, bj, lam0_diag, tau2):
    """
    Exact marginal NLL of target axis given donor j with Delta_j = tau2 * P
    (intercept unpenalized / free). Uses exact d x d Woodbury identity.
    """
    d = At.shape[0]
    # Donor posterior under weak prior lam0_diag
    Sig_j = np.linalg.inv(Aj + np.diag(lam0_diag))
    th_j = Sig_j @ bj
    # Add heterogeneity covariance tau2 * P (tiny floor on intercept for numerical invertibility)
    Cj = Sig_j + tau2 * P
    Cj[0, 0] += 1e-10
    Cj = 0.5 * (Cj + Cj.T)
    vals, vecs = np.linalg.eigh(Cj)
    vals = np.maximum(vals, 1e-12)
    Om_j = (vecs / vals) @ vecs.T
    logdet_Om = -np.sum(np.log(vals))

    Mj = 0.5 * ((Om_j + At) + (Om_j + At).T)
    mvals, mvecs = np.linalg.eigh(Mj)
    mvals = np.maximum(mvals, 1e-12)
    logdet_M = np.sum(np.log(mvals))
    M_inv = (mvecs / mvals) @ mvecs.T

    rj = bt - At @ th_j
    Qj = max(0.0, float(st - 2.0 * bt @ th_j + th_j @ (At @ th_j)))
    quad = max(0.0, float(Qj - rj @ (M_inv @ rj)))
    return float((logdet_M - logdet_Om) + quad)


I36 = np.eye(36)
P_DIAG_SAFE = np.diag(P).copy()
P_DIAG_SAFE[0] = 1e-10


def fit_tau2_fast(At, bt, st, Sig_j, th_j):
    """
    Fast 1-D Empirical Bayes optimization of tau_j^2 via exact marginal likelihood
    using Cholesky (check_finite=False) -> ~0.5 ms per call.
    """
    rj = bt - At @ th_j
    Qj = max(0.0, float(st - 2.0 * bt @ th_j + th_j @ (At @ th_j)))

    def obj(log_tau2):
        tau2 = 0.0 if log_tau2 < -20.0 else float(np.exp(log_tau2))
        Cj = Sig_j.copy()
        Cj[np.diag_indices(36)] += tau2 * P_DIAG_SAFE
        try:
            c_fac = cho_factor(Cj, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            Cj[np.diag_indices(36)] += 1e-8
            c_fac = cho_factor(Cj, lower=True, check_finite=False)
        logdet_C = 2.0 * float(np.sum(np.log(np.diag(c_fac[0]))))
        Om_j = cho_solve(c_fac, I36, check_finite=False)
        Mj = Om_j + At
        try:
            m_fac = cho_factor(Mj, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            Mj[np.diag_indices(36)] += 1e-8
            m_fac = cho_factor(Mj, lower=True, check_finite=False)
        logdet_M = 2.0 * float(np.sum(np.log(np.diag(m_fac[0]))))
        quad = max(0.0, float(Qj - rj @ cho_solve(m_fac, rj, check_finite=False)))
        return float((logdet_M + logdet_C) + quad)

    grid = np.array([-25.0, -14.0, -10.0, -7.0, -5.0, -3.0, -1.0, 1.0, 3.0])
    vals = [obj(g) for g in grid]
    idx = int(np.argmin(vals))
    lo = grid[max(0, idx - 1)]
    hi = grid[min(len(grid) - 1, idx + 1)]
    res = minimize_scalar(obj, bounds=(lo, hi), method="bounded", options={"xatol": 2e-2, "maxiter": 18})
    best_lv = res.x if res.fun <= vals[idx] else grid[idx]
    return 0.0 if best_lv < -19.0 else float(np.exp(best_lv))


def donor_omega_rhs(Aj, bj, tau2):
    """Singularity-safe donor precision Omega_j = (I + Aj (tau2 P))^{-1} Aj."""
    d = Aj.shape[0]
    p_vec = np.diag(P) * tau2
    M = np.eye(d) + Aj * p_vec[None, :]
    Om = np.linalg.solve(M, Aj)
    Om = 0.5 * (Om + Om.T)
    rhs = np.linalg.solve(M, bj)
    return Om, rhs


def ping_if_mti_from_gram(Gt, ht, yt_norm2, nt, sig2_t, donor_thetas):
    """
    True Ping et al. (2025) IF-MTI implemented cleanly using target Gram statistics
    (exact algebraic equivalent to Eq. 8-12 & 22-26, O(d^3) via Woodbury instead of O(L^3)!).
    """
    d = Gt.shape[0]
    lam = nt * RIDGE
    # For each candidate th_s, e = y - X th_s; X^T e = ht - Gt th_s
    def mti_est(th_s):
        Xte = ht - Gt @ th_s
        d_hat = np.linalg.solve(Gt + lam * P, Xte)
        # Eq. (11): G_m e = d_hat * (d_hat^T X^T e) / (sig2 + d_hat^T Gt d_hat)
        hd2 = float(d_hat @ (Gt @ d_hat))
        denom = sig2_t + hd2
        th_m = th_s + d_hat * (float(d_hat @ Xte) / denom)
        return d_hat, denom, th_m

    # Reference G_ref from candidate 0 (Remark 2): G_ref = outer(d0, X d0) / denom0
    d0, denom0, _ = mti_est(donor_thetas[0])
    # Compute action of G_ref on X: G_ref X = outer(d0, d0^T Gt) / denom0
    # Compute action of Pi_2 = (2 sig2 I + X d0 d0^T X^T)^{-1} on X v:
    #   X^T Pi_2 X v = (Gt v - (Gt d0) (d0^T Gt v) / (2 sig2 + d0^T Gt d0)) / (2 sig2)
    hd0_sq = float(d0 @ (Gt @ d0))
    denom2 = 2.0 * sig2_t + hd0_sq
    Gtd0 = Gt @ d0

    best_eta = np.inf
    best_th = None
    for th_s in donor_thetas:
        dm, _, th_m = mti_est(th_s)
        # u = (I - G_ref X) dm = dm - d0 * (d0^T Gt dm) / denom0
        u = dm - d0 * (float(Gtd0 @ dm) / denom0)
        # Pi_3 = -2 X u
        # Compute X^T Pi_2 Pi_3 = -2 X^T Pi_2 X u
        Gt_u = Gt @ u
        Xt_Pi2_Pi3 = -2.0 * (Gt_u - Gtd0 * (float(Gtd0 @ u) / denom2)) / (2.0 * sig2_t)
        # Also need (X d0)^T Pi_2 Pi_3 = d0^T (X^T Pi_2 Pi_3)
        # Eq. (23): Pi_1 = -2 (I - G_ref X) dm dm^T X^T + 2 sig2 G_ref
        #   so Pi_1 Pi_2 Pi_3 = -2 u (dm^T (X^T Pi_2 Pi_3)) + 2 sig2 * (d0 / denom0) * (d0^T X^T Pi_2 Pi_3)
        gamma_m = -(-2.0 * u * float(dm @ Xt_Pi2_Pi3) + 2.0 * sig2_t * d0 * (float(d0 @ Xt_Pi2_Pi3) / denom0))
        eta_m = float(np.sum(np.abs(gamma_m)))
        if eta_m < best_eta:
            best_eta = eta_m
            best_th = th_m
    return best_th


def eval_test_mse(test_gram, W):
    """Exact test MSE for model W (36, 3) against test_gram (39, 39)."""
    b = np.vstack([W, -np.eye(3)])  # (39, 3)
    return np.einsum("ia,ij,ja->a", b, test_gram, b).clip(0.0)


def main():
    f = pd.read_csv(V7 / "flights.csv")
    tr = np.load(V7 / "train.npy", mmap_mode="r")
    te = np.load(V7 / "test.npy", mmap_mode="r")
    cases = pd.read_csv(V7 / "cases.csv").query("split=='test'").copy()
    v7_comp = pd.read_csv(V7 / "comparison.csv")

    print("Precomputing training sufficient statistics + HAC variance for T1-T4...", flush=True)
    # Only load test-cohort blocks (T1-T4 base & alt)
    test_devs = sorted(set(cases["target"]) | set(cases["donor"]))
    blocks = {}
    for key, g in f.query("split=='train' and device in @test_devs").groupby(["device", "role", "rep", "dose"]):
        x, y = design(tr[g.row.to_numpy()])  # (4, 291, 36), (4, 291, 3)
        xf, yf = x.reshape(-1, 36), y.reshape(-1, 3)
        n = len(xf)
        G = xf.T @ xf
        h = xf.T @ yf
        yy = np.sum(yf ** 2, axis=0)
        W_loc = solve_local_ridge(G, h, n)
        res = y - np.einsum("fti,ia->fta", x, W_loc)  # (4, 291, 3)
        s2_hac = hac_variance(res, L_nw=5)
        s2_raw = np.mean(res ** 2, axis=(0, 1))
        # Precompute per-axis donor posterior (Sig_j, th_j) once!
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
        blocks[key] = dict(
            n=n, G=G, h=h, yy=yy, W=W_loc, s2_hac=s2_hac, s2_raw=s2_raw,
            Aj=Aj_list, bj=bj_list, Sig=Sig_list, th=th_list,
        )

    test_grams = {}
    for t in sorted(cases["target"].unique()):
        ids = f.query("split=='test' and device==@t").row.to_numpy()
        x, y = design(te[ids])
        z = np.concatenate([x, y], axis=-1).reshape(-1, 39)
        test_grams[t] = (z.T @ z) / len(z)

    print("Precomputing EB (tau2, Omega_j, rhs_j) once for all 2,688 test cases...", flush=True)
    pair_cache = {}
    for row in cases.itertuples():
        bt_blk = blocks[(row.target, "local", row.rep, row.dose)]
        dj_blk = blocks[(row.donor, row.relation, row.rep, 100 if row.relation == "rich" else 0)]
        per_axis = []
        for a in range(3):
            At = bt_blk["Aj"][a]
            bt_vec = bt_blk["bj"][a]
            st_val = bt_blk["yy"][a] / bt_blk["s2_hac"][a]
            tau2 = fit_tau2_fast(At, bt_vec, st_val, dj_blk["Sig"][a], dj_blk["th"][a])
            Om, rhs = donor_omega_rhs(dj_blk["Aj"][a], dj_blk["bj"][a], tau2)
            per_axis.append((tau2, Om, rhs))
        pair_cache[int(row.case)] = per_axis

    print("Evaluating unsupervised methods across all 448 test groups x 3 pools...", flush=True)
    records = []
    # Evaluate on ALL 3 pools: 'all' (6 donors), 'rich' (3 rich donors), 'no_yaw' (3 no_yaw donors)
    for pool in ["all", "rich", "no_yaw"]:
        sub = cases if pool == "all" else cases[cases["relation"] == pool]
        for (target, rep, dose), g in sub.groupby(["target", "rep", "dose"]):
            ctrl = "alt" if target.endswith("_alt") else "base"
            bt_blk = blocks[(target, "local", rep, dose)]
            nt, Gt, ht, yyt, W_loc = bt_blk["n"], bt_blk["G"], bt_blk["h"], bt_blk["yy"], bt_blk["W"]
            s2t = bt_blk["s2_hac"]

            case_ids = g["case"].to_numpy()
            donor_blks = [
                blocks[(row.donor, row.relation, rep, 100 if row.relation == "rich" else 0)]
                for row in g.itertuples()
            ]

            # 1. Local ARX
            W_models = {"Local": W_loc}

            # 2. Equal-weight FedAvg (all donors in pool)
            G_all = Gt + sum(b["G"] for b in donor_blks)
            h_all = ht + sum(b["h"] for b in donor_blks)
            n_all = nt + sum(b["n"] for b in donor_blks)
            W_fed = solve_local_ridge(G_all, h_all, n_all)
            W_models["FedAvg (Pool)"] = W_fed

            # 3. Fixed Personalized FedProx toward FedAvg(Pool)
            W_prox = np.linalg.solve(Gt / nt + (RIDGE + OFFSET) * P, ht / nt + OFFSET * P @ W_fed)
            W_models["FedProx (Pool)"] = W_prox

            # 4. True Ping IF-MTI (per axis, single-source selection)
            W_ping = np.zeros((36, 3))
            for a in range(3):
                W_ping[:, a] = ping_if_mti_from_gram(
                    Gt, ht[:, a], yyt[a], nt, s2t[a], [b["W"][:, a] for b in donor_blks]
                )
            W_models["Ping IF-MTI (True)"] = W_ping

            # 5 & 6. Our Unsupervised A-FedSysID (Scalar-EB):
            W_afed_sum = np.zeros((36, 3))
            W_afed_avg = np.zeros((36, 3))
            W_afed_top1 = np.zeros((36, 3))
            M_cnt = len(donor_blks)

            for a in range(3):
                At = bt_blk["Aj"][a]
                bt_vec = bt_blk["bj"][a]
                lam0_t = (nt * RIDGE / s2t[a]) * np.diag(P)
                lam0_t_safe = lam0_t.copy()
                lam0_t_safe[0] = 1e-10

                P_sum = At + np.diag(lam0_t)
                r_sum = bt_vec.copy()
                P_avg = At + np.diag(lam0_t)
                r_avg = bt_vec.copy()

                best_trace = np.inf
                best_w1 = W_loc[:, a]

                for cid in case_ids:
                    tau2, Om, rhs = pair_cache[int(cid)][a]
                    P_sum += Om
                    r_sum += rhs
                    P_avg += Om / M_cnt
                    r_avg += rhs / M_cnt

                    # Bayesian A-optimal (expected posterior MSE trace) for single-donor selection
                    Post_1 = At + np.diag(lam0_t_safe) + Om
                    Post_1 = 0.5 * (Post_1 + Post_1.T)
                    evals = np.maximum(np.linalg.eigvalsh(Post_1), 1e-12)
                    tr_val = float(np.sum(1.0 / evals))
                    if tr_val < best_trace:
                        best_trace = tr_val
                        best_w1 = np.linalg.solve(At + np.diag(lam0_t) + Om, bt_vec + rhs)

                W_afed_sum[:, a] = np.linalg.solve(P_sum, r_sum)
                W_afed_avg[:, a] = np.linalg.solve(P_avg, r_avg)
                W_afed_top1[:, a] = best_w1

            W_models["A-FedSysID (Top1 EB)"] = W_afed_top1
            W_models["A-FedSysID (Multi-Avg)"] = W_afed_avg
            W_models["A-FedSysID (Multi-Sum)"] = W_afed_sum

            tg = test_grams[target]
            loc_mse = eval_test_mse(tg, W_loc)
            loc_rmse = np.sqrt(loc_mse)

            for mname, Wm in W_models.items():
                mse_vec = eval_test_mse(tg, Wm)
                rmse_vec = np.sqrt(mse_vec)
                for a, axis in enumerate("pqr"):
                    gain = float(loc_rmse[a] - rmse_vec[a])
                    records.append(
                        (ctrl, pool, target, rep, dose, axis, mname, float(mse_vec[a]), gain, int(gain < -1e-12))
                    )

    df = pd.DataFrame(
        records, columns=["controller", "pool", "target", "rep", "dose", "axis", "method", "mse", "gain", "neg"]
    )
    try:
        out_dir = ROOT / "anisotropic_fedsysid_pilot_v1"
        df.to_csv(out_dir / "exp2_uav_v7_results.csv", index=False)
    except PermissionError:
        import tempfile
        scratch_csv = Path(tempfile.gettempdir()) / "iv_afedsysid_scratch" / "exp2_uav_v7_results.csv"
        scratch_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(scratch_csv, index=False)

    # Print crystal-clear summary tables!
    for pool in ["all", "rich", "no_yaw"]:
        print(f"\n================ POOL = {pool.upper()} (YAW axis 'r', 224 groups each) ================")
        print(f"{'Method':<26} | {'Base Gain(mrad/s)':>17} | {'Base Neg%':>9} | {'Base RMSE':>9} | {'Alt Gain(mrad/s)':>16} | {'Alt Neg%':>8} | {'Alt RMSE':>8}")
        print("-" * 112)
        sub = df[(df.pool == pool) & (df.axis == "r")]
        for mname in [
            "Local",
            "FedAvg (Pool)",
            "FedProx (Pool)",
            "Ping IF-MTI (True)",
            "A-FedSysID (Top1 EB)",
            "A-FedSysID (Multi-Avg)",
            "A-FedSysID (Multi-Sum)",
        ]:
            sb = sub[(sub.controller == "base") & (sub.method == mname)]
            sa = sub[(sub.controller == "alt") & (sub.method == mname)]
            print(
                f"{mname:<26} | {sb.gain.mean()*1000:17.2f} | {sb.neg.mean()*100:8.1f}% | {np.sqrt(sb.mse.mean()):9.5f} | "
                f"{sa.gain.mean()*1000:16.2f} | {sa.neg.mean()*100:7.1f}% | {np.sqrt(sa.mse.mean()):8.5f}"
            )
        # Also print reference rows from GPT's v7 comparison.csv for direct comparison!
        print("-" * 112)
        for ref_m in ["Complement", "MMD", "XinWLS", "IF_prior", "v4", "Binary"]:
            rb = v7_comp.query("controller=='base' and pool==@pool and axis=='r' and method==@ref_m")
            ra = v7_comp.query("controller=='alt' and pool==@pool and axis=='r' and method==@ref_m")
            if len(rb) and len(ra):
                label = f"[v7 ref] {ref_m}" + (" (SUPERVISED)" if ref_m in ("v4", "Binary") else "")
                print(
                    f"{label:<26} | {rb.mean_gain.iloc[0]*1000:17.2f} | {rb.negative_rate.iloc[0]*100:8.1f}% | {rb.rmse.iloc[0]:9.5f} | "
                    f"{ra.mean_gain.iloc[0]*1000:16.2f} | {ra.negative_rate.iloc[0]*100:7.1f}% | {ra.rmse.iloc[0]:8.5f}"
                )

    # Also print ALL 3 AXES (p, q, r) summary for pool='all'
    print("\n================ POOL = ALL: 3-AXIS OVERALL (p / q / r) ================")
    sub_all = df[df.pool == "all"]
    for ctrl in ["base", "alt"]:
        print(f"\n--- Controller: {ctrl} ---")
        print(f"{'Method':<26} | {'p Gain':>8} | {'q Gain':>8} | {'r Gain':>8} | {'3-Axis RMSE':>11} | {'r Neg%':>7}")
        print("-" * 82)
        for mname in [
            "Local",
            "FedAvg (Pool)",
            "FedProx (Pool)",
            "Ping IF-MTI (True)",
            "A-FedSysID (Top1 EB)",
            "A-FedSysID (Multi-Avg)",
            "A-FedSysID (Multi-Sum)",
        ]:
            sc = sub_all[(sub_all.controller == ctrl) & (sub_all.method == mname)]
            gp = sc[sc.axis == "p"].gain.mean() * 1000
            gq = sc[sc.axis == "q"].gain.mean() * 1000
            gr = sc[sc.axis == "r"].gain.mean() * 1000
            r3 = np.sqrt(sc.mse.mean())
            rn = sc[sc.axis == "r"].neg.mean() * 100
            print(f"{mname:<26} | {gp:8.2f} | {gq:8.2f} | {gr:8.2f} | {r3:11.5f} | {rn:6.1f}%")

    # Breakdown by dose on pool='all', base controller, yaw axis
    print("\n================ DOSE BREAKDOWN (pool=all, base, yaw gain mrad/s) ================")
    piv = (
        df[(df.pool == "all") & (df.controller == "base") & (df.axis == "r")]
        .pivot_table(index="method", columns="dose", values="gain", aggfunc="mean")
        * 1000
    )
    print(piv.round(2).to_string())


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
