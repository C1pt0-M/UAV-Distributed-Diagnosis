"""
Experiment 1: Multi-Client Heterogeneous Linear System Identification
Under Anisotropic (Directional) Excitation & Anisotropic Heterogeneity.

Compares (ALL 100% UNSUPERVISED — zero historical labeled devices):
  1. Local Ridge
  2. FedAvg (Equal-Weight Sufficient Statistics / FedSysID)
  3. FedProx (Isotropic Personalization toward FedAvg)
  4. Xin WLS (Scalar weight q selected by local K-fold CV; plus Oracle Scalar q)
  5. Ping IF-MTI (2025, true Eq. 8-12 & 22-26 single-source selector)
  6. A-FedSysID (Scalar EB: Delta_j = tau_j^2 I, induces anisotropic Omega_j)
  7. A-FedSysID (Block-Anisotropic EB: Delta_j = block-diag(tau_{j,b}^2 I_b))
  8. Oracle Anisotropic Fusion (knows true delta_j — theoretical lower bound)
"""
import numpy as np
from scipy.optimize import minimize


def solve_ridge(G, h, lam):
    d = G.shape[0]
    return np.linalg.solve(G + lam * np.eye(d), h)


def eb_nll_from_delta(At, bt, st, Aj, bj, lam0, delta_diag):
    """Exact marginal negative log-likelihood of target given donor j (d x d Woodbury)."""
    d = At.shape[0]
    Sig_j = np.linalg.inv(Aj + lam0 * np.eye(d))
    th_j = Sig_j @ bj
    Cj = Sig_j + np.diag(delta_diag)
    # Numerically stable inversion via Cholesky / eigh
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


def fit_eb_scalar_delta(At, bt, st, Aj, bj, lam0):
    """Optimize single scalar log(tau_j^2) via exact marginal likelihood."""
    d = At.shape[0]
    # Grid init + local polish for global reliability
    grid = np.concatenate([[-30.0], np.linspace(-10.0, 4.0, 29)])
    vals = [eb_nll_from_delta(At, bt, st, Aj, bj, lam0, np.full(d, np.exp(lv))) for lv in grid]
    best_lv = grid[int(np.argmin(vals))]
    res = minimize(
        lambda x: eb_nll_from_delta(At, bt, st, Aj, bj, lam0, np.full(d, np.exp(np.clip(x[0], -30.0, 10.0)))),
        x0=[best_lv],
        method="Nelder-Mead",
        options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 80},
    )
    tau2 = 0.0 if res.x[0] < -20.0 else float(np.exp(np.clip(res.x[0], -20.0, 10.0)))
    return np.full(d, tau2)


def fit_eb_block_delta(At, bt, st, Aj, bj, lam0, blocks):
    """Optimize block-diagonal Delta_j = diag(tau_{j,b}^2 I_{d_b}) via exact marginal likelihood."""
    d = At.shape[0]
    B = len(blocks)
    # Initialize from scalar EB solution
    tau2_init = fit_eb_scalar_delta(At, bt, st, Aj, bj, lam0)[0]
    lv0 = -15.0 if tau2_init <= 1e-7 else np.log(tau2_init)

    def unpack(x):
        diag = np.zeros(d)
        for b_idx, cols in enumerate(blocks):
            v = 0.0 if x[b_idx] < -20.0 else np.exp(np.clip(x[b_idx], -20.0, 10.0))
            diag[cols] = v
        return diag

    res = minimize(
        lambda x: eb_nll_from_delta(At, bt, st, Aj, bj, lam0, unpack(x)),
        x0=np.full(B, lv0),
        method="L-BFGS-B",
        bounds=[(-22.0, 8.0)] * B,
        options={"maxiter": 80},
    )
    return unpack(res.x)


def donor_precision_and_rhs(Aj, bj, delta_diag):
    """
    Exact singularity-safe donor precision contribution:
      Omega_j     = (I + Aj Delta_j)^{-1} Aj
      Omega_j thj = (I + Aj Delta_j)^{-1} bj
    Works even when Aj is singular (rank-deficient donor)!
    """
    d = Aj.shape[0]
    M = np.eye(d) + Aj * delta_diag[None, :]
    Om = np.linalg.solve(M, Aj)
    Om = 0.5 * (Om + Om.T)
    rhs = np.linalg.solve(M, bj)
    return Om, rhs


def ping_if_mti(Xt, yt, sig2_t, donor_thetas, lam0):
    """
    Faithful implementation of Ping et al. (2025) IF-MTI (Eq. 8-12 & 22-26).
    Uses regularized LS on transfer innovation e = y - H th_s to estimate d_m,
    and Sherman-Morrison / Woodbury where needed for stability.
    """
    L, d = Xt.shape
    M = len(donor_thetas)
    Gt = Xt.T @ Xt
    # Reference MTI gain G_hat using first candidate (Remark 2)
    def mti_gain_and_est(th_s):
        e = yt - Xt @ th_s
        # Estimate d_m = theta - th_s from innovation e = H d_m + v
        d_hat = np.linalg.solve(Gt + lam0 * np.eye(d), Xt.T @ e)
        D_hat = np.outer(d_hat, d_hat)
        # Eq. (11): G_m = D_m H^T (H D_m H^T + sig2 I)^{-1}
        HD = Xt @ d_hat  # (L,)
        # By Sherman-Morrison: (sig2 I + HD HD^T)^{-1} = (1/sig2)(I - HD HD^T / (sig2 + ||HD||^2))
        denom = sig2_t + float(HD @ HD)
        # G_m (d x L) = outer(d_hat, HD) / denom
        G_m = np.outer(d_hat, HD) / denom
        th_m = th_s + G_m @ e
        return G_m, th_m, d_hat, D_hat

    G_ref, _, d0, D0 = mti_gain_and_est(donor_thetas[0])
    # Compute Eq. (24): Pi_2 = (2*sig2*I + H D0 H^T)^{-1} via Sherman-Morrison
    HD0 = Xt @ d0
    denom2 = 2.0 * sig2_t + float(HD0 @ HD0)

    def apply_pi2(vec):
        return (vec - HD0 * (float(HD0 @ vec) / denom2)) / (2.0 * sig2_t)

    best_eta = np.inf
    best_th = None
    I_n = np.eye(d)
    for m in range(M):
        _, th_m, dm, Dm = mti_gain_and_est(donor_thetas[m])
        # Eq. (23): Pi_1 = 2 (I - G H) D_m (-H^T) + 2 G Sigma  (d x L)
        A_mat = I_n - G_ref @ Xt
        Pi_1 = -2.0 * (A_mat @ Dm @ Xt.T) + 2.0 * sig2_t * G_ref
        # Eq. (25): Pi_3 = -2 H (I - G H) d_m  (L,)
        Pi_3 = -2.0 * (Xt @ (A_mat @ dm))
        # Eq. (22): gamma_m = - Pi_1 @ Pi_2 @ Pi_3  (d,)
        gamma_m = -Pi_1 @ apply_pi2(Pi_3)
        eta_m = float(np.sum(np.abs(gamma_m)))
        if eta_m < best_eta:
            best_eta = eta_m
            best_th = th_m
    return best_th


def run_benchmark(scenario_name, target_exc, donor_specs, n_trials=60, seed=42):
    """
    d = 12 parameters split into 3 coupled physical subsystems (blocks of 4: Roll, Pitch, Yaw).
    Within each block, covariates are correlated (rho=0.6) to test non-diagonal coupled Gram matrices.
    """
    rng = np.random.default_rng(seed)
    d = 12
    blocks = [list(range(0, 4)), list(range(4, 8)), list(range(8, 12))]
    # Correlated covariance template per block
    corr = np.array([[0.6 ** abs(i - j) for j in range(4)] for i in range(4)])
    L_corr = np.linalg.cholesky(corr)
    sig2 = 0.25  # observation noise variance
    lam0 = 1e-2  # baseline ridge

    def sample_X(n, block_scales):
        Z = rng.standard_normal((n, d))
        X = np.empty_like(Z)
        for b, cols in enumerate(blocks):
            X[:, cols] = (Z[:, cols] @ L_corr.T) * np.sqrt(block_scales[b])
        return X

    methods = [
        "Local Ridge",
        "FedAvg (All)",
        "FedProx (Iso)",
        "Xin WLS (CV)",
        "Ping IF-MTI",
        "A-FedSysID (Scalar EB)",
        "A-FedSysID (Block EB)",
        "Oracle Anisotropic",
    ]
    errs = {m: [] for m in methods}
    errs_by_block = {m: [[], [], []] for m in methods}

    for _ in range(n_trials):
        th_t = rng.normal(0.0, 1.0, size=d)
        nt = 120
        Xt = sample_X(nt, target_exc)
        yt = Xt @ th_t + rng.normal(0.0, np.sqrt(sig2), size=nt)
        Gt = Xt.T @ Xt
        ht = Xt.T @ yt
        st = float(yt @ yt)
        th_loc = solve_ridge(Gt, ht, lam0)
        # Estimate target noise variance (unbiased on residual)
        res_t = yt - Xt @ th_loc
        dof_t = max(nt - np.trace(Gt @ np.linalg.inv(Gt + lam0 * np.eye(d))), 1.0)
        sig2_t_hat = float((res_t @ res_t) / dof_t)

        donors = []
        for (nj, d_exc, d_shift) in donor_specs:
            delta_true = np.zeros(d)
            for b, cols in enumerate(blocks):
                if d_shift[b] > 0:
                    delta_true[cols] = rng.normal(0.0, d_shift[b], size=len(cols))
            th_j = th_t + delta_true
            Xj = sample_X(nj, d_exc)
            yj = Xj @ th_j + rng.normal(0.0, np.sqrt(sig2), size=nj)
            Gj = Xj.T @ Xj
            hj = Xj.T @ yj
            th_j_hat = solve_ridge(Gj, hj, lam0)
            res_j = yj - Xj @ th_j_hat
            dof_j = max(nj - np.trace(Gj @ np.linalg.inv(Gj + lam0 * np.eye(d))), 1.0)
            sig2_j_hat = float((res_j @ res_j) / dof_j)
            donors.append((Xj, yj, Gj, hj, th_j_hat, sig2_j_hat, delta_true, d_shift))

        # 1. Local
        est = {"Local Ridge": th_loc}

        # 2. FedAvg (all donors equal weight)
        G_all = Gt + sum(x[2] for x in donors)
        h_all = ht + sum(x[3] for x in donors)
        th_fed = solve_ridge(G_all, h_all, lam0)
        est["FedAvg (All)"] = th_fed

        # 3. FedProx (isotropic personalization toward th_fed)
        est["FedProx (Iso)"] = np.linalg.solve(Gt + (lam0 + 10.0) * np.eye(d), ht + 10.0 * th_fed)

        # 4. Xin WLS (select best donor & scalar q via 4-fold CV on target)
        q_grid = [0.0, 0.02, 0.1, 0.25, 0.5, 1.0]
        folds = np.array_split(np.arange(nt), 4)
        best_cv = np.inf
        best_xin = th_loc
        for (_, _, Gj, hj, _, _, _, _) in donors:
            for q in q_grid:
                cv_mse = 0.0
                for idx in folds:
                    Xf, yf = Xt[idx], yt[idx]
                    Gf, hf = Xf.T @ Xf, Xf.T @ yf
                    w_f = solve_ridge((Gt - Gf) + q * Gj, (ht - hf) + q * hj, lam0)
                    cv_mse += float(np.mean((Xf @ w_f - yf) ** 2))
                if cv_mse < best_cv:
                    best_cv = cv_mse
                    best_xin = solve_ridge(Gt + q * Gj, ht + q * hj, lam0)
        est["Xin WLS (CV)"] = best_xin

        # 5. Ping IF-MTI (2025)
        est["Ping IF-MTI"] = ping_if_mti(Xt, yt, sig2_t_hat, [x[4] for x in donors], lam0)

        # Scaled target sufficient statistics for Empirical Bayes
        At = Gt / sig2_t_hat
        bt = ht / sig2_t_hat
        st_sc = st / sig2_t_hat
        lam0_sc = lam0 / sig2_t_hat

        # 6. A-FedSysID (Scalar EB Delta_j = tau_j^2 I -> induces anisotropic Omega_j)
        P_sum_sc = At + lam0_sc * np.eye(d)
        r_sum_sc = bt.copy()
        for (_, _, Gj, hj, _, s2j, _, _) in donors:
            Aj, bj = Gj / s2j, hj / s2j
            dd = fit_eb_scalar_delta(At, bt, st_sc, Aj, bj, lam0 / s2j)
            Om, rhs = donor_precision_and_rhs(Aj, bj, dd)
            P_sum_sc += Om
            r_sum_sc += rhs
        est["A-FedSysID (Scalar EB)"] = np.linalg.solve(P_sum_sc, r_sum_sc)

        # 7. A-FedSysID (Block-Anisotropic EB Delta_j = block-diag(tau_{j,b}^2))
        P_sum_bk = At + lam0_sc * np.eye(d)
        r_sum_bk = bt.copy()
        for (_, _, Gj, hj, _, s2j, _, _) in donors:
            Aj, bj = Gj / s2j, hj / s2j
            dd = fit_eb_block_delta(At, bt, st_sc, Aj, bj, lam0 / s2j, blocks)
            Om, rhs = donor_precision_and_rhs(Aj, bj, dd)
            P_sum_bk += Om
            r_sum_bk += rhs
        est["A-FedSysID (Block EB)"] = np.linalg.solve(P_sum_bk, r_sum_bk)

        # 8. Oracle Anisotropic Fusion (knows true variance d_shift[b]^2 of each block)
        P_sum_or = Gt / sig2 + (lam0 / sig2) * np.eye(d)
        r_sum_or = ht / sig2
        for (_, _, Gj, hj, _, _, _, d_shift) in donors:
            Aj, bj = Gj / sig2, hj / sig2
            dd = np.zeros(d)
            for b, cols in enumerate(blocks):
                dd[cols] = d_shift[b] ** 2
            Om, rhs = donor_precision_and_rhs(Aj, bj, dd)
            P_sum_or += Om
            r_sum_or += rhs
        est["Oracle Anisotropic"] = np.linalg.solve(P_sum_or, r_sum_or)

        for m, th_hat in est.items():
            diff2 = (th_hat - th_t) ** 2
            errs[m].append(float(np.mean(diff2)))
            for b, cols in enumerate(blocks):
                errs_by_block[m][b].append(float(np.mean(diff2[cols])))

    print(f"\n=== {scenario_name} (n_trials={n_trials}) ===")
    print(f"{'Method':<26} | {'Total MSE':>10} | {'Block1(R)':>10} | {'Block2(P)':>10} | {'Block3(Y)':>10} | {'NegTrans%':>9}")
    print("-" * 92)
    loc_arr = np.array(errs["Local Ridge"])
    for m in methods:
        arr = np.array(errs[m])
        neg = 100.0 * np.mean(arr > loc_arr + 1e-12)
        b_means = [np.mean(errs_by_block[m][b]) for b in range(3)]
        print(f"{m:<26} | {np.mean(arr):10.5f} | {b_means[0]:10.5f} | {b_means[1]:10.5f} | {b_means[2]:10.5f} | {neg:8.1f}%")


if __name__ == "__main__":
    # Scenario 1: Target severely lacks Yaw excitation (0.005), donors have mixed excitation & Yaw mismatch
    run_benchmark(
        "Scenario 1: Severe Yaw Deficit + Directional Mismatch (6 Heterogeneous Donors)",
        target_exc=[1.0, 1.0, 0.005],
        donor_specs=[
            (300, [1.0, 1.0, 1.0], [0.0, 0.0, 0.15]),   # yaw-rich, small yaw mismatch
            (300, [1.0, 1.0, 1.0], [0.0, 0.0, 0.80]),   # yaw-rich, large yaw mismatch
            (300, [1.0, 1.0, 0.005], [0.0, 0.0, 0.0]),  # no-yaw donor, matching roll/pitch
            (300, [1.0, 1.0, 0.005], [0.6, 0.6, 0.6]),  # no-yaw donor, all-axis mismatch
            (300, [0.05, 1.0, 1.0], [0.8, 0.0, 0.10]),  # yaw-rich & pitch-match, roll-mismatch
            (300, [1.0, 0.05, 1.0], [0.0, 0.8, 0.90]),  # roll-match, pitch/yaw mismatch
        ],
    )

    # Scenario 2: Moderate Yaw excitation (0.25) where FedAvg fails due to directional mismatch
    run_benchmark(
        "Scenario 2: Moderate Yaw Excitation + Directional Mismatch (Negative Transfer Trap)",
        target_exc=[1.0, 1.0, 0.25],
        donor_specs=[
            (300, [1.0, 1.0, 1.0], [0.0, 0.0, 0.80]),   # matches R/P, large Yaw mismatch
            (300, [1.0, 1.0, 1.0], [0.0, 0.0, 0.60]),   # matches R/P, med-large Yaw mismatch
            (300, [1.0, 1.0, 1.0], [0.8, 0.8, 0.0]),    # matches Yaw, large R/P mismatch!
            (300, [1.0, 1.0, 1.0], [0.7, 0.0, 0.7]),    # matches Pitch only
            (300, [1.0, 1.0, 0.01], [0.0, 0.7, 0.9]),   # matches Roll only
            (300, [1.0, 1.0, 1.0], [0.9, 0.9, 0.9]),    # all-bad outlier donor
        ],
    )

    # Scenario 3: ALL donors severely mismatched (Stress test: must avoid negative transfer!)
    run_benchmark(
        "Scenario 3: All-Bad Donors Stress Test (Must Reject / Avoid Negative Transfer)",
        target_exc=[1.0, 1.0, 1.0],
        donor_specs=[
            (300, [1.0, 1.0, 1.0], [0.6, 0.6, 0.6]),
            (300, [1.0, 1.0, 1.0], [0.8, 0.4, 0.9]),
            (300, [1.0, 1.0, 1.0], [0.5, 0.9, 0.5]),
            (300, [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]),
        ],
    )
