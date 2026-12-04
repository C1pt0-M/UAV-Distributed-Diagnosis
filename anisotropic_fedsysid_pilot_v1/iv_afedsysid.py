"""
IV-A-FedSysID v1: Unified Core Library
======================================
Instrumental-Variable Debiased, Block-Anisotropic Empirical-Bayes Federated System
Identification with Precision-Weighted Fleet Uncertainty for Online Residual Fault Detection.

All operations require ONLY compact second-order sufficient statistics (G_j, h_j, s2_j)
in one communication round — zero raw trajectories shared, zero historical labeled devices.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize, minimize_scalar


def make_penalty_diag(d, unpenalized_intercept=True):
    """Diagonal penalty indicator P (0 on intercept col 0 if unpenalized, 1 elsewhere)."""
    p = np.ones(d, dtype=np.float64)
    if unpenalized_intercept:
        p[0] = 0.0
    return p


def solve_ridge(G, h, n, ridge, p_diag):
    """Standard normalized Ridge: (G/n + ridge * diag(p_diag))^{-1} (h/n)."""
    A = G / n + np.diag(ridge * p_diag)
    return np.linalg.solve(A, h / n)


def hac_variance_flights(res_list, L_nw=5):
    """
    Newey-West (Bartlett-kernel) autocorrelation-robust variance per output channel
    for H-step overlapping ARX residuals.
    res_list: list (or 3D array) of residual arrays each of shape (T_f, n_out).
    """
    n_out = res_list[0].shape[1]
    g0_num = np.zeros(n_out, dtype=np.float64)
    n_tot = 0
    lag_num = [np.zeros(n_out, dtype=np.float64) for _ in range(L_nw)]
    lag_cnt = [0 for _ in range(L_nw)]
    for res in res_list:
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
    return np.maximum(s, g0).clip(1e-12)


def select_adaptive_iv_lag(res_list, min_lag=5, max_lag=11, excess_thresh=0.35, gain=8.0):
    """
    v0.2 Upgrade 1: Data-Driven Bartlett-ACF Adaptive IV Lag Selection.
    In an H-step increment ARX system, local OLS absorbs AR(1) colored noise at lags >= H,
    making residual ACF at k >= H vanish even when sensor noise is strongly colored (rho=0.85).
    However, inside the prediction horizon k = 1 .. H-1, the moving-average innovation sum
    preserves a strong positive ACF integral I_pos = sum_{k=1}^{H-1} max(0, rho_r(k))
    (white noise: I_pos ~ 0.04..0.31; colored noise rho >= 0.6: I_pos ~ 0.73..1.10).
    Automatically selects lag_iv = min_lag under white noise and stretches lag_iv up to
    max_lag under colored noise (matching HAC bandwidth L_nw = lag_iv).
    """
    n_out = res_list[0].shape[1]
    n_tot = sum(len(r) for r in res_list)
    mean_r = sum(np.sum(r, axis=0) for r in res_list) / max(n_tot, 1)
    var_r = sum(np.sum((r - mean_r) ** 2, axis=0) for r in res_list) / max(n_tot, 1)
    var_r = np.maximum(var_r, 1e-14)

    I_pos = np.zeros(n_out, dtype=np.float64)
    for k in range(1, max(2, min_lag)):
        num = np.zeros(n_out, dtype=np.float64)
        cnt = 0
        for r in res_list:
            if len(r) > k:
                rc = r - mean_r
                num += np.sum(rc[:-k] * rc[k:], axis=0)
                cnt += len(r) - k
        acf_k = (num / max(cnt, 1)) / var_r
        I_pos += np.maximum(0.0, acf_k)

    lags_out = []
    for a in range(n_out):
        extra = int(np.ceil(gain * max(0.0, float(I_pos[a]) - excess_thresh)))
        lags_out.append(int(min(max_lag, min_lag + extra)))
    return lags_out


def hac_variance_flights_per_axis(res_list, L_nw_list):
    """Per-axis Newey-West HAC variance matching each axis's adaptive bandwidth L_nw_list[a]."""
    n_out = res_list[0].shape[1]
    out = np.zeros(n_out, dtype=np.float64)
    for a in range(n_out):
        sub = [r[:, a : a + 1] for r in res_list]
        out[a] = hac_variance_flights(sub, L_nw=int(L_nw_list[a]))[0]
    return out


def hac_moment_matrix_flights(Z_list, res_list, L_nw):
    """
    v0.3 (Theorem 3 exact GMM Sandwich): Newey-West Bartlett-kernel long-run covariance matrix
    of the d-dimensional IV moment process q_t = z_t * eta_t:
      Omega_q = Gamma_q(0) + sum_{l=1}^{L_nw} (1 - l/(L_nw+1)) (Gamma_q(l) + Gamma_q(l)^T)
    where Gamma_q(l) = (1 / n_tot) * sum_f sum_{t=l}^{T_f-1} q_{f,t} q_{f,t-l}^T.
    Dividing ALL lags by n_tot (not n_tot - l) guarantees exact Newey-West (1987) positive
    semi-definiteness for every finite sample size!
    Z_list  : list of (T_f, d) instrument arrays
    res_list: list of (T_f,) scalar residual arrays for a single output channel
    """
    d = Z_list[0].shape[1]
    n_tot = sum(len(z) for z in Z_list)
    if n_tot <= 0:
        return np.zeros((d, d), dtype=np.float64)

    Q_list = [z * r[:, None] for z, r in zip(Z_list, res_list)]
    Om = np.zeros((d, d), dtype=np.float64)
    for Q in Q_list:
        Om += Q.T @ Q
    for lag in range(1, int(L_nw) + 1):
        w = 1.0 - lag / (float(L_nw) + 1.0)
        Gl = np.zeros((d, d), dtype=np.float64)
        for Q in Q_list:
            if len(Q) > lag:
                Gl += Q[lag:].T @ Q[:-lag]
        Om += w * (Gl + Gl.T)
    Om = Om / float(n_tot)
    Om = 0.5 * (Om + Om.T)
    return Om


def diagnose_iv_identifiability(x_list, lag=5, rtol=1e-4):
    """
    v0.3.3 (F2): Diagnose empirical IV identification matrix Gamma_hat_ZX = (1 / n_iv) Z^T X.
    Returns dict(n_iv, d, s_min, s_max, cond, num_rank, is_full_rank) so experiments cleanly
    distinguish full-rank T3-A clients from weak-excitation finite-sample approximations.
    """
    Zs, Xs = [], []
    for x in x_list:
        if len(x) > lag:
            Zs.append(x[:-lag])
            Xs.append(x[lag:])
    d = int(x_list[0].shape[1])
    if not Zs:
        return dict(n_iv=0, d=d, s_min=0.0, s_max=0.0, cond=np.inf, num_rank=0, is_full_rank=False)
    Z = np.vstack(Zs)
    X = np.vstack(Xs)
    n_iv = int(len(Z))
    Gzx = (Z.T @ X) / float(n_iv)
    sv = np.linalg.svd(Gzx, compute_uv=False)
    s_max = float(sv[0]) if len(sv) > 0 else 0.0
    s_min = float(sv[-1]) if len(sv) > 0 else 0.0
    cond = (s_max / s_min) if s_min > 1e-18 else np.inf
    num_rank = int(np.sum(sv > rtol * max(s_max, 1e-18)))
    return dict(
        n_iv=n_iv, d=d, s_min=s_min, s_max=s_max, cond=cond,
        num_rank=num_rank, is_full_rank=(num_rank == d and s_min > 1e-6),
    )


def compute_first_stage_iv_residuals(x_list, y_list, ridge, p_diag, lag=5):
    """
    v0.3.3 (R16 / F1): Regularized first-stage 2SLS / IV residual estimator for GMM-HAC:
      Z = X(t - lag), X_c = X(t), Y_c = Y(t)
      P_Z_ridge = (Z^T Z + n_iv * lam_n * P)^{-1}
      theta_IV  = ((Z^T X_c)^T P_Z_ridge (Z^T X_c) + n_iv * lam_n * P)^{-1}
                  * (Z^T X_c)^T P_Z_ridge (Z^T Y_c)
    with vanishing lam_n = ridge / sqrt(n_iv).

    Consistency conditions (F1):
      1. Instrument validity at `lag`: E[x(t - lag) * eta_t] = 0 (under m_e-dependent sensor noise
         and L_x regressor lags, requires `lag >= L_x + m_e`, independently of GMM compression lag!);
      2. Full-rank identification matrix Gamma_ZX = E[x(t - lag) x(t)^T] (rank == d);
      3. Standard finite-moment & LLN/ergodicity conditions on (z_t, x_t, eta_t);
      4. Vanishing regularization lam_n -> 0.
    Under weak/zero excitation (rank(Gamma_ZX) < d) or insufficient `lag`, this returns a
    numerically stable finite-sample approximation (NOT a theoretically consistent T3-A residual).
    """
    Zs, Xs, Ys = [], [], []
    for x, y in zip(x_list, y_list):
        if len(x) > lag:
            Zs.append(x[:-lag])
            Xs.append(x[lag:])
            Ys.append(y[lag:])
    if not Zs:
        # Fallback if all flights are shorter than lag
        X_all = np.vstack(x_list)
        Y_all = np.vstack(y_list)
        W = solve_ridge(X_all.T @ X_all, X_all.T @ Y_all, len(X_all), ridge, p_diag)
        return [y - x @ W for x, y in zip(x_list, y_list)], W

    Z = np.vstack(Zs)
    X = np.vstack(Xs)
    Y = np.vstack(Ys)
    n_iv = len(Z)
    d = Z.shape[1]
    lam_n = float(ridge) / np.sqrt(max(float(n_iv), 1.0))
    reg_mat = np.diag((n_iv * lam_n) * p_diag + np.where(p_diag == 0.0, 1e-12 * n_iv * lam_n, 0.0))

    ZtZ = 0.5 * ((Z.T @ Z) + (Z.T @ Z).T) + reg_mat
    ZtX = Z.T @ X
    ZtY = Z.T @ Y
    Pz_ZtX = np.linalg.solve(ZtZ, ZtX)
    Pz_ZtY = np.linalg.solve(ZtZ, ZtY)
    H_iv = ZtX.T @ Pz_ZtX
    H_iv = 0.5 * (H_iv + H_iv.T) + reg_mat
    W_iv = np.linalg.solve(H_iv, ZtX.T @ Pz_ZtY)
    res_list = [y - x @ W_iv for x, y in zip(x_list, y_list)]
    return res_list, W_iv


def matrix_parallel_sum_psd(A, B, rtol=1e-10):
    """
    v0.3.2 (Lemma L4 spectral-truncated symmetric PSD numerical implementation):
      H(A, B) = A (A + B)^+ B
    Computed via eigendecomposition of S = A + B = Q diag(ev) Q^T:
      On the numerically active subspace (ev > rtol * max(ev)), let C = Q_+ diag(ev_+^{-1/2})
      so C^T(A+B)C = I_r. Then M = C^T A C satisfies 0 <= M <= I_r (clamped to [0, 1] against
      floating-point roundoff) and C^T B C = I_r - M commutes strictly with M, giving
      H(A, B) = K M (I_r - M) K^T with K = Q_+ diag(ev_+^{1/2}).
    Numerical boundary (R1 / R19 / F4):
      - Unconditionally guarantees symmetry (H == H^T), PSD (H >= 0), and commutativity H(A,B)==H(B,A).
      - Exact bilateral Loewner bounds H <= A, B and non-orthogonal congruence invariance
        H(T^T A T, T^T B T) = T^T H(A, B) T hold for the exact mathematical operator, but CAN be
        broken by rtol spectral truncation on severely ill-conditioned non-commuting matrices
        (verified in Test 7 & Test 15). Theorem 4's order-statistic proof relies only on H >= 0.
    """
    A_s = 0.5 * (A + A.T)
    B_s = 0.5 * (B + B.T)
    S = 0.5 * ((A_s + B_s) + (A_s + B_s).T)
    ev, Q = np.linalg.eigh(S)
    max_ev = float(np.max(ev)) if len(ev) > 0 else 0.0
    if max_ev <= 1e-18:
        return np.zeros_like(A_s)
    mask = ev > (rtol * max_ev)
    if not np.any(mask):
        return np.zeros_like(A_s)
    ev_p = ev[mask]
    Q_p = Q[:, mask]
    C = Q_p / np.sqrt(ev_p)[None, :]
    M = C.T @ A_s @ C
    M = 0.5 * (M + M.T)
    lam, U = np.linalg.eigh(M)
    lam = np.clip(lam, 0.0, 1.0)
    prod_ev = lam * (1.0 - lam)
    K = (Q_p * np.sqrt(ev_p)[None, :]) @ U
    H = (K * prod_ev[None, :]) @ K.T
    return 0.5 * (H + H.T)


def newey_west_bandwidth(n_eff, min_bw=0):
    """
    Standard Newey-West (1994) Bartlett-kernel bandwidth growth rule:
      L_nw(n) = max(min_bw, floor(4 * (n / 100)^{2/9}))
    Satisfies L_nw -> inf and L_nw = O(n^{2/9}) = o(n^{1/3}) for HAC consistency under
    both finite-order m-dependent and strong-mixing (e.g. AR(1)) moment processes.
    """
    nw = int(np.floor(4.0 * ((max(int(n_eff), 1) / 100.0) ** (2.0 / 9.0))))
    return max(int(min_bw), nw)


def build_iv_compressed_adaptive(
    x_list,
    y_list,
    res_list,
    ridge,
    p_diag,
    min_lag=5,
    max_lag=11,
    whitening="gmm_hac",
    fixed_lag=None,
    hac_bw="newey_west",
    gmm_reg="vanishing",
):
    """
    v0.3.1: Decoupled IV-lag & Newey-West HAC GMM-whitened compressed target system.

    Parameters:
      fixed_lag : None (default: Bartlett-ACF adaptive L_iv in [min_lag, max_lag]) or int
                  (fixed L_iv covering Theorem 3-A directly).
      hac_bw    : 'newey_west' (v0.3.1 default: growing L_nw = max(L_iv, floor(4*(n_iv/100)^{2/9})),
                  decoupled from L_iv so L_nw -> inf, L_nw = o(n_iv^{1/3}) for Bartlett HAC consistency!),
                  'match' (legacy v0.3 fixed L_nw = L_iv), or explicit int.
      gmm_reg   : 'vanishing' (v0.3.1 default: HAC-error-rate vanishing regularization
                  lambda_n = ridge * sqrt(d * L_nw / n_iv) = O(n_iv^{-7/18}) -> 0, scaling
                  with the exact matrix-HAC estimation uncertainty in finite samples while
                  restoring exact I_d asymptotic covariance for iv_eb_nll_and_grad()),
                  'fixed' (legacy v0.3 fixed lambda = ridge, yielding C_lambda <= I_d quasi-likelihood).
      whitening : 'gmm_hac' (default: exact d x d IV moment-process Newey-West HAC Omega_q)
                  or 'scalar_hac' (legacy v0.1/v0.2).
      res_list  : per-flight residual arrays (T_f, n_out) used to form q_hat_t = z_t * eta_hat_t.
                  Asymptotic consistency in Theorem 3 assumes independent flights and consistent
                  residuals (e.g., first-stage IV or null residuals under H0).

    Returns (At_iv, bt_iv, st_iv, s2_hac_adapt, lags_used).
    """
    n_out = y_list[0].shape[1]
    if fixed_lag is not None:
        lags_used = [int(fixed_lag)] * n_out
    else:
        lags_used = select_adaptive_iv_lag(res_list, min_lag=min_lag, max_lag=max_lag)

    def _resolve_lnw(L_iv, n_iv):
        if isinstance(hac_bw, (int, np.integer)):
            return int(hac_bw)
        if hac_bw == "match":
            return int(L_iv)
        if hac_bw == "newey_west":
            return newey_west_bandwidth(n_iv, min_bw=L_iv)
        raise ValueError(f"Unknown hac_bw: {hac_bw}")

    n_tot_est = sum(max(0, len(x) - min(lags_used)) for x in x_list)
    lnw_for_scalar = [_resolve_lnw(L, n_tot_est) for L in lags_used]
    s2_hac = hac_variance_flights_per_axis(res_list, lnw_for_scalar)

    At_iv, bt_iv, st_iv = [], [], []
    if whitening == "scalar_hac":
        cache = {}
        for a in range(n_out):
            L = lags_used[a]
            if L not in cache:
                Zs, Xs, Ys = [], [], []
                for x, y in zip(x_list, y_list):
                    if len(x) > L:
                        Zs.append(x[:-L]); Xs.append(x[L:]); Ys.append(y[L:])
                Z, X, Y = np.vstack(Zs), np.vstack(Xs), np.vstack(Ys)
                n_iv = len(Z)
                ZtZ = Z.T @ Z + np.diag((n_iv * ridge) * p_diag)
                ZtZ = 0.5 * (ZtZ + ZtZ.T)
                vals, vecs = np.linalg.eigh(ZtZ)
                vals = np.maximum(vals, 1e-12)
                Wz = (vecs / np.sqrt(vals)) @ vecs.T
                Xt_iv = Wz @ (Z.T @ X)
                Yt_iv = Wz @ (Z.T @ Y)
                Gt_iv = 0.5 * (Xt_iv.T @ Xt_iv + (Xt_iv.T @ Xt_iv).T)
                ht_iv = Xt_iv.T @ Yt_iv
                yy_iv = np.sum(Yt_iv ** 2, axis=0)
                cache[L] = (Gt_iv, ht_iv, yy_iv)
            Gt_iv, ht_iv, yy_iv = cache[L]
            At_iv.append(Gt_iv / s2_hac[a])
            bt_iv.append(ht_iv[:, a] / s2_hac[a])
            st_iv.append(float(yy_iv[a] / s2_hac[a]))
        return At_iv, bt_iv, st_iv, s2_hac, lags_used

    # v0.3.1 GMM Moment-Process Matrix HAC whitening per output axis
    lag_cache = {}
    for a in range(n_out):
        L = lags_used[a]
        if L not in lag_cache:
            Z_fl, X_fl, Y_fl, R_fl = [], [], [], []
            for x, y, r in zip(x_list, y_list, res_list):
                if len(x) > L:
                    Z_fl.append(x[:-L]); X_fl.append(x[L:]); Y_fl.append(y[L:]); R_fl.append(r[L:])
            Z_all = np.vstack(Z_fl)
            X_all = np.vstack(X_fl)
            Y_all = np.vstack(Y_fl)
            n_iv = len(Z_all)
            ZtX = Z_all.T @ X_all
            ZtY = Z_all.T @ Y_all
            lag_cache[L] = (Z_fl, R_fl, n_iv, ZtX, ZtY)
        Z_fl, R_fl, n_iv, ZtX, ZtY = lag_cache[L]
        res_a_fl = [r[:, a] for r in R_fl]
        L_nw_a = _resolve_lnw(L, n_iv)
        Om_q = hac_moment_matrix_flights(Z_fl, res_a_fl, L_nw=L_nw_a)

        if gmm_reg == "vanishing":
            d_dim = int(len(p_diag))
            hac_scale = np.sqrt(float(d_dim * max(L_nw_a, 1)) / max(float(n_iv), 1.0))
            lam_n = float(ridge) * hac_scale
            # R18/C4: Strictly vanishing intercept floor within non-degenerate scale (s2_hac > 1e-12;
            # absolute 1e-12 floor is a degenerate zero-variance numerical fallback only).
            eps_intercept = (1e-10 * hac_scale) * max(s2_hac[a], 1e-12)
        elif gmm_reg == "fixed":
            lam_n = float(ridge)
            eps_intercept = 1e-10 * max(s2_hac[a], 1e-12)
        else:
            raise ValueError(f"Unknown gmm_reg: {gmm_reg}")

        reg_diag = (lam_n * s2_hac[a]) * p_diag
        reg_diag = np.where(p_diag == 0.0, eps_intercept, reg_diag)
        S_gmm = float(n_iv) * (Om_q + np.diag(reg_diag))
        S_gmm = 0.5 * (S_gmm + S_gmm.T)
        vals, vecs = np.linalg.eigh(S_gmm)
        # F6/C4 (Route A): Scale-relative float64 safeguard within non-degenerate range
        # (max_val > 1e-30 and s2_hac > 1e-12); below 1e-30, absolute fallback 1e-12 guards zero matrices.
        max_val = float(np.max(vals)) if len(vals) > 0 else 0.0
        if max_val <= 1e-30:
            vals = np.full_like(vals, 1e-12)
        else:
            vals = np.maximum(vals, 1e-14 * max_val)
        W_gmm = (vecs / np.sqrt(vals)) @ vecs.T
        Xt_iv = W_gmm @ ZtX
        yt_iv = W_gmm @ ZtY[:, a]
        At_a = Xt_iv.T @ Xt_iv
        At_a = 0.5 * (At_a + At_a.T)
        bt_a = Xt_iv.T @ yt_iv
        st_a = float(yt_iv @ yt_iv)
        At_iv.append(At_a)
        bt_iv.append(bt_a)
        st_iv.append(st_a)
    return At_iv, bt_iv, st_iv, s2_hac, lags_used


def build_iv_compressed(x_list, y_list, s2_hac, ridge, p_diag, lag=5):
    """
    Theorem 3: Lag-H Instrumental Variable (IV) whitened d x d compressed target system.
      Z = X(t - lag),  X_cur = X(t),  Y_cur = Y(t)
      W_Z = (Z^T Z + n_iv * ridge * P)^{-1/2}
      X_tilde = W_Z (Z^T X_cur)  in R^{d x d}
      Y_tilde = W_Z (Z^T Y_cur)  in R^{d x n_out}
    Under H0 (zero physical mismatch), Y_tilde - X_tilde theta_j has ZERO EIV phantom bias
    even when target excitation SNR -> 0!
    """
    Zs, Xs, Ys = [], [], []
    for x, y in zip(x_list, y_list):
        if len(x) > lag:
            Zs.append(x[:-lag])
            Xs.append(x[lag:])
            Ys.append(y[lag:])
    Z = np.vstack(Zs)
    X = np.vstack(Xs)
    Y = np.vstack(Ys)
    n_iv = len(Z)
    n_out = Y.shape[1]

    ZtZ = Z.T @ Z + np.diag((n_iv * ridge) * p_diag)
    ZtZ = 0.5 * (ZtZ + ZtZ.T)
    vals, vecs = np.linalg.eigh(ZtZ)
    vals = np.maximum(vals, 1e-12)
    Wz = (vecs / np.sqrt(vals)) @ vecs.T  # symmetric inverse square root

    Xt_iv = Wz @ (Z.T @ X)  # (d, d)
    Yt_iv = Wz @ (Z.T @ Y)  # (d, n_out)
    Gt_iv = Xt_iv.T @ Xt_iv
    Gt_iv = 0.5 * (Gt_iv + Gt_iv.T)
    ht_iv = Xt_iv.T @ Yt_iv
    yy_iv = np.sum(Yt_iv ** 2, axis=0)

    At_iv = [Gt_iv / s2_hac[a] for a in range(n_out)]
    bt_iv = [ht_iv[:, a] / s2_hac[a] for a in range(n_out)]
    st_iv = [float(yy_iv[a] / s2_hac[a]) for a in range(n_out)]
    return At_iv, bt_iv, st_iv


def iv_eb_nll_and_grad(log_tau2_vec, blocks, At_iv, bt_iv, st_iv, Sig_j, th_j, rj, Qj, p_diag):
    """
    Exact marginal negative log-likelihood AND exact analytical gradient wrt log(tau_{j,b}^2):
      L = log|C_j| + log|C_j^{-1} + At_iv| + Qj - rj^T M_j^{-1} rj
      dL / d C_{j,ii} = (Om_j - Om_j M_j^{-1} Om_j)_{ii} - w_{j,i}^2,   w_j = Om_j M_j^{-1} rj
      dL / d log(tau_b^2) = tau_b^2 * sum_{i in block b} (dL / d C_{j,ii})
    Uses fast Cholesky solves (check_finite=False).
    """
    d = At_iv.shape[0]
    Id = np.eye(d, dtype=np.float64)
    delta_diag = np.zeros(d, dtype=np.float64)
    tau_blocks = np.zeros(len(blocks), dtype=np.float64)
    for b_idx, cols in enumerate(blocks):
        lv = float(np.clip(log_tau2_vec[b_idx], -26.0, 8.0))
        v = 0.0 if lv < -22.0 else np.exp(lv)
        tau_blocks[b_idx] = v
        delta_diag[cols] = v
    # Tiny numerical floor on unpenalized intercept if any
    delta_diag += np.where(p_diag == 0.0, 1e-10, 0.0)

    Cj = Sig_j.copy()
    Cj[np.diag_indices(d)] += delta_diag
    try:
        c_fac = cho_factor(Cj, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        Cj[np.diag_indices(d)] += 1e-8
        c_fac = cho_factor(Cj, lower=True, check_finite=False)

    logdet_C = 2.0 * float(np.sum(np.log(np.diag(c_fac[0]))))
    Om_j = cho_solve(c_fac, Id, check_finite=False)
    Om_j = 0.5 * (Om_j + Om_j.T)

    Mj = 0.5 * ((Om_j + At_iv) + (Om_j + At_iv).T)
    m_fac = None
    for jit in (0.0, 1e-8, 1e-6, 1e-4, 1e-2):
        try:
            M_try = Mj if jit == 0.0 else (Mj + jit * Id)
            m_fac = cho_factor(M_try, lower=True, check_finite=False)
            break
        except np.linalg.LinAlgError:
            continue
    if m_fac is None:
        ev, Q = np.linalg.eigh(Mj)
        ev = np.maximum(ev, 1e-6)
        Mj = (Q * ev) @ Q.T
        m_fac = cho_factor(Mj, lower=True, check_finite=False)

    logdet_M = 2.0 * float(np.sum(np.log(np.diag(m_fac[0]))))
    v_j = cho_solve(m_fac, rj, check_finite=False)  # M_j^{-1} rj
    quad = max(0.0, float(Qj - rj @ v_j))
    nll = float((logdet_M + logdet_C) + quad)

    # Exact analytical gradient wrt diagonal of C_j:
    #   Om_j M_j^{-1} Om_j = Om_j @ cho_solve(m_fac, Om_j)
    Minv_Om = cho_solve(m_fac, Om_j, check_finite=False)
    # diag(Om_j @ Minv_Om) = sum_k Om_j[i,k] * Minv_Om[k,i] = sum(Om_j * Minv_Om.T, axis=1)
    diag_term = np.diag(Om_j) - np.sum(Om_j * Minv_Om.T, axis=1)
    w_j = Om_j @ v_j
    dL_dC_diag = diag_term - (w_j ** 2)

    grad = np.zeros(len(blocks), dtype=np.float64)
    for b_idx, cols in enumerate(blocks):
        if tau_blocks[b_idx] > 0.0:
            grad[b_idx] = tau_blocks[b_idx] * float(np.sum(dL_dC_diag[cols]))
    return nll, grad


def fit_iv_eb_blocks(At_iv, bt_iv, st_iv, Sig_j, th_j, blocks, p_diag):
    """
    Estimate block-anisotropic heterogeneity Delta_j = block-diag(tau_{j,b}^2 I_b)
    purely via Type-II ML (Empirical Bayes) on the EIV-free IV compressed system.
    """
    d = At_iv.shape[0]
    rj = bt_iv - At_iv @ th_j
    Qj = max(0.0, float(st_iv - 2.0 * bt_iv @ th_j + th_j @ (At_iv @ th_j)))

    # Step 1: Fast 1-D scalar grid initialization (guards against local minima)
    all_pen_cols = [i for b in blocks for i in b]
    grid = np.array([-25.0, -14.0, -10.0, -7.0, -5.0, -3.0, -1.0, 1.0])
    sc_vals = [
        iv_eb_nll_and_grad(np.array([g]), [all_pen_cols], At_iv, bt_iv, st_iv, Sig_j, th_j, rj, Qj, p_diag)[0]
        for g in grid
    ]
    best_idx = int(np.argmin(sc_vals))
    lv0 = grid[best_idx]

    if len(blocks) == 1:
        lo = grid[max(0, best_idx - 1)]
        hi = grid[min(len(grid) - 1, best_idx + 1)]
        res = minimize_scalar(
            lambda x: iv_eb_nll_and_grad(np.array([x]), blocks, At_iv, bt_iv, st_iv, Sig_j, th_j, rj, Qj, p_diag)[0],
            bounds=(lo, hi),
            method="bounded",
            options={"xatol": 2e-2, "maxiter": 16},
        )
        best_lv = res.x if res.fun <= sc_vals[best_idx] else lv0
        tau_val = 0.0 if best_lv < -20.0 else float(np.exp(best_lv))
        delta_diag = np.zeros(d, dtype=np.float64)
        delta_diag[blocks[0]] = tau_val
        return delta_diag, np.array([tau_val])

    # Step 2: Multi-block analytical-gradient L-BFGS-B from scalar optimum
    B = len(blocks)
    # Try initializing both at scalar opt and at near-zero (handles clean-block + mismatched-block)
    best_fun = np.inf
    best_x = np.full(B, lv0)
    for x0 in [np.full(B, max(lv0, -14.0)), np.full(B, -16.0)]:
        res = minimize(
            lambda x: iv_eb_nll_and_grad(x, blocks, At_iv, bt_iv, st_iv, Sig_j, th_j, rj, Qj, p_diag),
            x0=x0,
            jac=True,
            method="L-BFGS-B",
            bounds=[(-25.0, 6.0)] * B,
            options={"maxiter": 35, "ftol": 1e-6},
        )
        if res.fun < best_fun:
            best_fun = res.fun
            best_x = res.x

    delta_diag = np.zeros(d, dtype=np.float64)
    taus = np.zeros(B, dtype=np.float64)
    for b_idx, cols in enumerate(blocks):
        v = 0.0 if best_x[b_idx] < -20.0 else float(np.exp(best_x[b_idx]))
        taus[b_idx] = v
        delta_diag[cols] = v
    return delta_diag, taus


def donor_precision_rhs(Aj, bj, delta_diag):
    """
    Theorem 1 singularity-safe donor precision contribution:
      Omega_j     = (I + A_j Delta_j)^{-1} A_j
      Omega_j thj = (I + A_j Delta_j)^{-1} b_j
    Valid even when A_j is rank-deficient (e.g., no_yaw donor).
    """
    d = Aj.shape[0]
    M = np.eye(d, dtype=np.float64) + Aj * delta_diag[None, :]
    Om = np.linalg.solve(M, Aj)
    Om = 0.5 * (Om + Om.T)
    rhs = np.linalg.solve(M, bj)
    return Om, rhs


def robust_consensus_gate(donor_items, At_obs, lam0_t, cap_mult=1.35, z_thresh=2.2, obs_gain=20.0):
    """
    v0.3.1: Precision-Capped & Blind-Subspace Pigeonhole Weighted Harmonic Consensus Gate.
    Mitigates Theorem 3's 0%-excitation blind spot against Byzantine / poisoned / precision-inflated
    donors on the jointly observable blind subspace, without distorting excited axes.

    Key mathematical properties:
      1. Median-trace precision cap (50% breakdown) defeats rogue sample-count inflation.
      2. Blind-subspace weight W_b = (I + obs_gain * S At_obs S)^{-1} attenuates target-excited
         axes while retaining full scale on target-unexcited blind directions.
      3. Spectral-truncated PSD matrix parallel sum H(Ab_u, Ab_v) produces a non-negative
         blind-subspace weighted harmonic consensus score d_uv (NOT a standard Wald statistic
         on excited axes, because W_b intentionally downweights excited directions rather than
         cancelling via W_b^{-1/2} on theta).
      4. Pigeonhole order statistic s_u = (K//2)-th smallest neighbor distance achieves <50%
         Byzantine breakdown on jointly observable blind directions whenever the active set
         satisfies honest majority and donor blind-subspace info exceeds threshold (max_btr > 0.5).
    """
    M_cnt = len(donor_items)
    if M_cnt < 3:
        return donor_items, np.ones(M_cnt, dtype=np.float64)

    d = donor_items[0]["Aj"].shape[0]
    lam0_safe = np.maximum(lam0_t, 1e-10)

    # Step 1: Per-Donor Precision Cap (50%-breakdown median trace cap defeats sample-count inflation)
    traces = np.array([max(0.0, float(np.trace(it["Aj"]))) for it in donor_items], dtype=np.float64)
    med_tr = float(np.median(traces))
    alphas = np.ones(M_cnt, dtype=np.float64)
    if med_tr > 1e-12:
        cap = cap_mult * med_tr
        for j in range(M_cnt):
            if traces[j] > cap:
                alphas[j] = cap / traces[j]

    Aj_caps = [alphas[j] * donor_items[j]["Aj"] for j in range(M_cnt)]
    bj_caps = [alphas[j] * donor_items[j]["bj"] for j in range(M_cnt)]

    ths = []
    for j in range(M_cnt):
        if "th" in donor_items[j] and donor_items[j]["th"] is not None:
            ths.append(donor_items[j]["th"])
        else:
            ths.append(np.linalg.solve(Aj_caps[j] + np.diag(lam0_safe), bj_caps[j]))

    gates = np.ones(M_cnt, dtype=np.float64)
    if At_obs is not None:
        # Step 2: Target-Blind Subspace Projection in whitened fleet-precision coordinates
        A_bar = np.mean(Aj_caps, axis=0) + np.diag(lam0_safe)
        A_bar = 0.5 * (A_bar + A_bar.T)
        eb, Qb = np.linalg.eigh(A_bar)
        eb = np.maximum(eb, 1e-12)
        S = (Qb / np.sqrt(eb)) @ Qb.T          # A_bar^{-1/2}
        S_inv = (Qb * np.sqrt(eb)) @ Qb.T      # A_bar^{+1/2}

        E = S @ At_obs @ S
        E = 0.5 * (E + E.T)
        ee, Qe = np.linalg.eigh(E)
        ee = np.maximum(ee, 0.0)
        W_b_half = (Qe / np.sqrt(1.0 + obs_gain * ee)) @ Qe.T

        Ab_list = []
        th_w = [S_inv @ th for th in ths]
        for j in range(M_cnt):
            Aw = S @ Aj_caps[j] @ S
            Ab = W_b_half @ Aw @ W_b_half
            Ab_list.append(0.5 * (Ab + Ab.T))

        b_traces = np.array([max(0.0, float(np.trace(Ab))) for Ab in Ab_list], dtype=np.float64)
        max_btr = float(np.max(b_traces))
        # Exclude rank-deficient donors (e.g. no_yaw) carrying < 25% of peak blind-subspace info
        active = np.flatnonzero(b_traces >= 0.25 * max(max_btr, 1e-12))

        if len(active) >= 3 and max_btr > 0.5:
            K = len(active)
            Dmat = np.zeros((K, K), dtype=np.float64)
            for ia in range(K):
                ui = active[ia]
                for ib in range(ia + 1, K):
                    vi = active[ib]
                    # v0.3.1 spectral-truncated PSD matrix parallel sum H(Ab_u, Ab_v) = Ab_u (Ab_u + Ab_v)^+ Ab_v
                    H = matrix_parallel_sum_psd(Ab_list[ui], Ab_list[vi])
                    diff = th_w[ui] - th_w[vi]
                    val = float(np.sqrt(max(0.0, float(diff @ (H @ diff)))))
                    Dmat[ia, ib] = val
                    Dmat[ib, ia] = val

            # Pigeonhole (K // 2)-th closest non-self neighbor distance (optimal <50% breakdown!)
            k_ord = max(1, K // 2) - 1  # 0-based index into sorted (K-1) neighbor distances
            s_vec = np.array([np.sort(np.delete(Dmat[ia], ia))[k_ord] for ia in range(K)], dtype=np.float64)
            s_med = float(np.median(s_vec))
            # Ratio-based generalized Huber/Tukey gate (immune to symmetric-MAD inflation under 40% collusion!).
            # ratio_thresh=1.50 preserves clean K=3 heterogeneous fleets (max honest ratio ~1.33)
            # while crushing stealthy yaw-flip (~1.6+) and 3x-Cm Byzantine (~2.1-2.5) outliers.
            s_ref = max(s_med, 2.0)
            ratio_thresh = 1.50
            for ia in range(K):
                ratio = s_vec[ia] / s_ref
                if ratio > ratio_thresh:
                    gates[active[ia]] = float((ratio_thresh / ratio) ** 8)

    gated_items = []
    for j, it in enumerate(donor_items):
        new_it = dict(it)
        new_it["Aj"] = gates[j] * Aj_caps[j]
        new_it["bj"] = gates[j] * bj_caps[j]
        gated_items.append(new_it)
    return gated_items, gates


def anisotropic_federated_fusion(
    At, bt_vec, lam0_t, donor_items, aggregation="robust_sum", At_iv=None
):
    """
    Multi-donor anisotropic matrix-precision fusion + Precision-Weighted Fleet Uncertainty.
    donor_items: list of dicts with keys ('Aj', 'bj', 'delta_diag', optional 'th')
    aggregation: 'robust_sum' (v0.2 default: precision-capped, consensus-gated Bayesian sum)
                 'avg' (v0.1 1/M precision scaling)
                 'sum' (v0.1 unguarded Bayesian precision sum)
                 'top1' (Bayesian A-optimal single-donor selection).

    Returns:
      w_hat        : (d,) fused parameter vector
      Sigma_post   : (d, d) Bayesian posterior covariance P_post^{-1}
      Sigma_wfleet : (d, d) Precision-Weighted Epistemic + Fleet Disagreement covariance
                     for state-dependent low-FAR residual normalization!
    """
    if aggregation == "robust_sum":
        # Two-stage principled fusion:
        #   Stage 1: Cap raw donor precision against sample-count inflation, then apply IV-EB
        #            heterogeneity -> Omega_j = (I + Aj_cap Delta_j)^{-1} Aj_cap.
        #            (So at dose >= 5%, local IV-EB ALREADY eliminates poisoned donors BEFORE consensus!)
        #   Stage 2: Run blind-subspace Pigeonhole Weighted Harmonic Consensus Gate on the SURVIVING
        #            post-EB precisions Omega_j to protect Theorem 3's 0%-excitation blind subspace!
        M_cnt = len(donor_items)
        traces = np.array([max(0.0, float(np.trace(it["Aj"]))) for it in donor_items], dtype=np.float64)
        med_tr = float(np.median(traces)) if M_cnt >= 3 else 0.0
        post_eb_items = []
        for j, it in enumerate(donor_items):
            alpha = min(1.0, (1.35 * med_tr) / max(traces[j], 1e-12)) if (M_cnt >= 3 and med_tr > 1e-12) else 1.0
            Om, rhs = donor_precision_rhs(alpha * it["Aj"], alpha * it["bj"], it["delta_diag"])
            post_eb_items.append(dict(Aj=Om, bj=rhs, delta_diag=np.zeros(At.shape[0]), th=it.get("th", None)))
        gated_items, _ = robust_consensus_gate(post_eb_items, At, lam0_t, cap_mult=1e9)
        donor_items = gated_items
        agg_mode = "sum"
    else:
        agg_mode = aggregation

    d = At.shape[0]
    M_cnt = len(donor_items)
    lam0_safe = lam0_t.copy()
    lam0_safe[0] = max(lam0_safe[0], 1e-10)

    Oms, rhss = [], []
    for item in donor_items:
        Om, rhs = donor_precision_rhs(item["Aj"], item["bj"], item["delta_diag"])
        Oms.append(Om)
        rhss.append(rhs)

    if agg_mode == "top1":
        best_tr = np.inf
        best_idx = 0
        for j, Om in enumerate(Oms):
            P1 = At + np.diag(lam0_safe) + Om
            P1 = 0.5 * (P1 + P1.T)
            ev = np.maximum(np.linalg.eigvalsh(P1), 1e-12)
            tr = float(np.sum(1.0 / ev))
            if tr < best_tr:
                best_tr = tr
                best_idx = j
        P_post = At + np.diag(lam0_t) + Oms[best_idx]
        r_post = bt_vec + rhss[best_idx]
        w_hat = np.linalg.solve(P_post, r_post)
        P_safe = At + np.diag(lam0_safe) + Oms[best_idx]
        Sig_post = np.linalg.inv(0.5 * (P_safe + P_safe.T))
        return w_hat, Sig_post, Sig_post

    scale = (1.0 / M_cnt) if agg_mode == "avg" else 1.0
    P_post = At + np.diag(lam0_t)
    r_post = bt_vec.copy()
    for Om, rhs in zip(Oms, rhss):
        P_post = P_post + scale * Om
        r_post = r_post + scale * rhs

    w_hat = np.linalg.solve(P_post, r_post)
    P_safe = P_post.copy()
    P_safe[0, 0] += 1e-10
    P_safe = 0.5 * (P_safe + P_safe.T)
    Sig_post = np.linalg.inv(P_safe)
    Sig_post = 0.5 * (Sig_post + Sig_post.T)

    # Precision-Weighted Fleet Uncertainty (empirical uncertainty estimator, Module A2):
    #   For each donor j, its actual parameter-space pull on w_hat is:
    #     u_j = P_post^{-1} (tilde_rhs_j - tilde_Om_j w_hat)
    #   In precision space, an unexcited donor (tilde_Om_j v = 0) exerts zero pull along v;
    #   note that off-diagonal coupling in P_post^{-1} can propagate cross-axis variance.
    #   Under lambda_min(A_t) -> inf with bounded donor pulls, Sig_post -> 0 and u_j -> 0.
    #   Scaled by Kish effective active-donor count M_eff so inactive donors do not distort scale.
    tr_weights = np.array([max(0.0, float(np.trace(scale * Om))) for Om in Oms])
    sum_w = float(np.sum(tr_weights))
    sum_w2 = float(np.sum(tr_weights ** 2))
    m_eff = (sum_w * sum_w / sum_w2) if sum_w2 > 1e-18 else 1.0

    U = np.zeros((M_cnt, d), dtype=np.float64)
    for j, (Om, rhs) in enumerate(zip(Oms, rhss)):
        pull = scale * (rhs - Om @ w_hat)
        U[j] = Sig_post @ pull
    Sig_fleet = m_eff * (U.T @ U)
    Sig_wfleet = 0.5 * ((Sig_post + Sig_fleet) + (Sig_post + Sig_fleet).T)
    return w_hat, Sig_post, Sig_wfleet


def causal_ewma_residual_score(x, y, W, s2_tr, Sigma_list=None, beta=0.15, mode="yaw"):
    """
    v0.1 strictly causal online residual detector with optional Bayesian predictive-variance
    normalization:
      z_a^2(t) = r_a^2(t) / (s2_tr[a] + x(t)^T Sigma[a] x(t))
    """
    res = y - x @ W  # (T, n_out)
    if Sigma_list is None:
        denom = s2_tr[None, :]
    else:
        # Fast BLAS form: x @ Sigma[a] -> (n_out, T, d)
        epist = np.sum((x[None, :, :] @ Sigma_list) * x[None, :, :], axis=-1).T.clip(0.0)
        denom = s2_tr[None, :] + epist
    z2 = (res ** 2) / denom
    inst = z2[:, 2] if mode == "yaw" else np.mean(z2, axis=1)
    ewma = np.empty_like(inst)
    val = inst[0]
    for i in range(len(inst)):
        val = beta * inst[i] + (1.0 - beta) * val
        ewma[i] = val
    return ewma


def causal_robust_ewma_score(
    x, y, W, s2_tr, Sigma_list=None, beta=0.15, mode="3axis",
    adaptive_env=True, win_len=125, guard_len=25,
):
    """
    v0.3.1 Module A3: Causal Adaptive Multi-Axis EWMA Detector (empirical optional gust safeguard).
    Note: This is a strictly causal empirical anomaly-scoring algorithm (not a formally derived
    GLRT with analytical FAR guarantees; thresholds are calibrated empirically on healthy data).
      1. Predictive variance floor: v_model[t, a] = s2_tr[a] + x(t)^T Sigma_wfleet[a] x(t).
      2. Strictly causal delayed 90th-percentile ambient scale (guard_len protects baseline from
         immediate mid-flight fault contamination).
      3. Relative disturbance saturation kappa = v_tail / s2_tr triggers graceful axis variance
         adaptation and confidence attenuation under sustained extreme gusts (kappa > 6).
      4. Per-axis causal EWMA -> for '3axis', take max_a ewma_a(t) so a single fault-bearing axis
         is not diluted by 1/3.
    """
    import pandas as pd  # fast Cython causal rolling median

    res = y - x @ W  # (T, n_out)
    res2 = res ** 2
    if Sigma_list is None:
        v_model = np.broadcast_to(s2_tr[None, :], res2.shape).copy()
    else:
        epist = np.sum((x[None, :, :] @ Sigma_list) * x[None, :, :], axis=-1).T.clip(0.0)
        v_model = s2_tr[None, :] + epist

    if adaptive_env:
        df_r2 = pd.DataFrame(res2)
        # Strictly causal delayed 90th-percentile scale (exact Gaussian chi2_1 factor 1 / 2.7055).
        # Require min_periods=25 so switching from expanding -> rolling never collapses to a 1-sample window.
        mp = min(25, win_len)
        delayed_q90 = df_r2.rolling(win_len, min_periods=mp).quantile(0.90).shift(guard_len)
        init_q95 = df_r2.expanding(min_periods=1).quantile(0.95)
        v_tail = (delayed_q90.fillna(init_q95).to_numpy(dtype=np.float64) / 2.705543)
        # Measure sustained external disturbance relative to calm calibrated noise floor s2_tr!
        # (Using s2_tr rather than v_model ensures W-FleetUnc growth on high-rate windy axes
        # does not mask 100x+ external wind saturation!)
        kappa = v_tail / np.maximum(s2_tr[None, :], 1e-12)
        # Calm flight (kappa <= 6): v_eff = v_model identically, axis_conf = 1.0 (zero calm-flight distortion).
        # Sustained unmodeled turbulence (kappa >> 6, e.g. 6 m/s wind producing 100-400x quadratic drag):
        # gracefully adapt variance floor AND attenuate saturated axis in multi-axis max fusion
        # (empirical graceful degradation — preserves clean axes without 100% wind false alarms!).
        v_eff = np.where(kappa > 6.0, np.maximum(v_model, v_tail * 3.0), v_model)
        axis_conf = 1.0 / (1.0 + (np.maximum(0.0, kappa - 6.0) ** 2) / 16.0)
    else:
        v_eff = v_model
        axis_conf = np.ones_like(v_model)

    z2 = (res2 / np.maximum(v_eff, 1e-12)) * axis_conf
    T, n_out = z2.shape
    ewma = np.empty_like(z2)
    val = np.zeros(n_out, dtype=np.float64)
    for t in range(T):
        val = beta * z2[t] + (1.0 - beta) * val
        ewma[t] = val

    if mode == "yaw":
        return ewma[:, 2]
    elif mode == "3axis":
        return np.max(ewma, axis=1)
    else:
        raise ValueError(mode)
