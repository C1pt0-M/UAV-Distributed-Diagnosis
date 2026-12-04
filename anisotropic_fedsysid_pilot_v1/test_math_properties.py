"""
Mathematical Property & Monte Carlo Unit Tests for IV-A-FedSysID v0.3.3
=======================================================================
100% portable (zero hardcoded OS paths; runs natively in Linux GitHub Actions CI).
Directly verifies every P0/P1/P2 requirement across all review rounds (R1-R27, F1-F8):
   1. Lemma L3: Singularity-safe Woodbury precision identity (rank-deficient A & Delta)
   2. Lemma L4: Spectral-truncated PSD matrix parallel sum vs finite-eps asymmetry bug
   3. Theorem 4: 3D unobservable counterexample + non-zero honest diameter & non-diagonal observable rejection (R20)
   4. Theorem 5: Singularity-safe precision & parameter perturbation identities (T5.1-T5.2)
   5. Theorem 3: Monte Carlo chi^2_6 calibration — OLD scalar HAC vs NEW GMM Matrix HAC
   6. Analytical gradient verification of iv_eb_nll_and_grad
   7. (R1/R19) Lemma L4 high-cond commuting truncation + 2x2 NON-COMMUTING Loewner violation counterexample
   8. (R3/R23/F7) Theorem 3 Fixed vs Newey-West growing HAC bandwidth across moderate & strong AR(1) and large T
   9. (R7/R18/F6) Fixed vs Vanishing GMM ridge + intercept floor + pure scale-relative eigenvalue invariance
  10. (R5/R17/R26) Residual source sensitivity (Null vs 1st-stage IV vs EIV-biased OLS) + HAC matrix error decay
  11. (R9) Theorem 4 coordinate-matched phi_j (W_b cancellation) vs blind-subspace weighted score
  12. (R11) Theorem 4 skip-gate branch under low donor-pool blind info (target At=0)
  13. (R22/F8) Multi-flight HAC length regime test (1 long vs 8 medium vs 320 tiny short flights at equal n_iv)
  14. (R16/F1) 1st-stage IV residuals: valid vs invalid residual_iv_lag under MA(2) noise + rank-deficient stability
  15. (F4) Lemma L4 non-orthogonal congruence transformation sensitivity under rtol spectral truncation
  16. (F5) Theorem 4 active-set honest-majority necessity (raw pool 60% honest -> filtered active set 67% Byzantine).
"""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import chi2

PILOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PILOT_DIR))
import iv_afedsysid as iv  # noqa: E402


def test_lemma_l3_woodbury():
    rng = np.random.default_rng(101)
    max_err_om, max_err_rhs = 0.0, 0.0
    for _ in range(30):
        n, d, r = 40, 10, 6
        X = rng.normal(size=(n, r)) @ rng.normal(size=(r, d))
        y = rng.normal(size=n)
        s2 = float(rng.uniform(0.2, 2.5))
        delta_diag = np.where(rng.uniform(size=d) > 0.4, rng.uniform(0.0, 3.0, size=d), 0.0)
        A = (X.T @ X) / s2
        b = (X.T @ y) / s2
        Om, rhs = iv.donor_precision_rhs(A, b, delta_diag)

        S = s2 * np.eye(n) + X @ np.diag(delta_diag) @ X.T
        Om_ref = X.T @ np.linalg.solve(S, X)
        rhs_ref = X.T @ np.linalg.solve(S, y)
        max_err_om = max(max_err_om, float(np.max(np.abs(Om - Om_ref))))
        max_err_rhs = max(max_err_rhs, float(np.max(np.abs(rhs - rhs_ref))))
    assert max_err_om < 1e-10 and max_err_rhs < 1e-10
    print(f"[PASS] Test 1 (Lemma L3 Woodbury, rank-deficient A & Delta): max_err_Om={max_err_om:.2e}, max_err_rhs={max_err_rhs:.2e}")


def test_lemma_l4_parallel_sum():
    rng = np.random.default_rng(202)
    old_asym_max = 0.0
    sym_err, comm_err, min_ev_h, loew_err, null_err, inv_err, cong_err = 0.0, 0.0, 1e9, 0.0, 0.0, 0.0, 0.0
    for _ in range(50):
        d = 10
        Fa = rng.normal(size=(d, 6)); A = Fa @ Fa.T
        Fb = rng.normal(size=(d, 6)); B = Fb @ Fb.T
        H_old = A @ np.linalg.solve(A + B + 1e-2 * np.eye(d), B)
        old_asym_max = max(old_asym_max, float(np.max(np.abs(H_old - H_old.T))))

        H = iv.matrix_parallel_sum_psd(A, B)
        H_ba = iv.matrix_parallel_sum_psd(B, A)
        sym_err = max(sym_err, float(np.max(np.abs(H - H.T))))
        comm_err = max(comm_err, float(np.max(np.abs(H - H_ba))))
        min_ev_h = min(min_ev_h, float(np.min(np.linalg.eigvalsh(H))))
        loew_err = min(loew_err, float(np.min(np.linalg.eigvalsh(A - H))), float(np.min(np.linalg.eigvalsh(B - H))))

        _, Qa = np.linalg.eigh(A)
        v_null = Qa[:, 0]
        null_err = max(null_err, float(np.linalg.norm(H @ v_null)))

        S_inv = rng.normal(size=(d, d)) + 2.5 * np.eye(d)
        H_cong = iv.matrix_parallel_sum_psd(S_inv @ A @ S_inv.T, S_inv @ B @ S_inv.T)
        ref_cong = S_inv @ H @ S_inv.T
        cong_err = max(cong_err, float(np.max(np.abs(H_cong - ref_cong)) / max(float(np.max(np.abs(ref_cong))), 1.0)))

        Ap = A + 0.5 * np.eye(d); Bp = B + 0.5 * np.eye(d)
        Hp = iv.matrix_parallel_sum_psd(Ap, Bp)
        Hp_ref = np.linalg.inv(np.linalg.inv(Ap) + np.linalg.inv(Bp))
        inv_err = max(inv_err, float(np.max(np.abs(Hp - Hp_ref))))

    assert sym_err < 1e-12 and comm_err < 1e-12 and min_ev_h > -1e-12
    assert loew_err > -1e-11 and null_err < 1e-11 and inv_err < 1e-11 and cong_err < 1e-9
    print(f"[PASS] Test 2 (Lemma L4 PSD Parallel Sum): old_asym={old_asym_max:.2e} -> sym={sym_err:.1e}, comm={comm_err:.1e}, cong={cong_err:.1e}")


def test_theorem4_counterexample_and_non_diag_cluster():
    # Part A: Exact 3D unobservable-direction counterexample (Remark 4.1)
    Ah = np.diag([10.0, 10.0, 0.0])
    Ab = np.diag([10.0, 10.0, 10.0])
    th_h = np.array([1.0, 1.0, 0.0])
    th_b_unobs = np.array([1.0, 1.0, 1000.0])

    H_bh = iv.matrix_parallel_sum_psd(Ab, Ah)
    d_bh = float(np.sqrt(max(0.0, (th_b_unobs - th_h) @ H_bh @ (th_b_unobs - th_h))))
    assert np.allclose(H_bh, np.diag([5.0, 5.0, 0.0])) and d_bh < 1e-12

    At_zero = np.zeros((3, 3))
    lam0 = np.full(3, 1e-6)
    items_unobs = [
        dict(Aj=Ah, bj=Ah @ th_h, delta_diag=np.zeros(3), th=th_h),
        dict(Aj=Ah, bj=Ah @ th_h, delta_diag=np.zeros(3), th=th_h),
        dict(Aj=Ab, bj=Ab @ th_b_unobs, delta_diag=np.zeros(3), th=th_b_unobs),
    ]
    _, gates_unobs = iv.robust_consensus_gate(items_unobs, At_zero, lam0)
    assert np.allclose(gates_unobs, [1.0, 1.0, 1.0])

    # Part B (R20): Non-zero honest diameter + non-diagonal heterogeneous donor precisions + 2 colluding Byzantine
    rng = np.random.default_rng(2026)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    P_sub = Q[:, :2]  # 2D jointly observable subspace (rotated non-diagonal!)
    A_h1 = P_sub @ np.array([[12.0, 2.0], [2.0, 9.0]]) @ P_sub.T
    A_h2 = P_sub @ np.array([[10.0, -1.5], [-1.5, 11.0]]) @ P_sub.T
    A_h3 = P_sub @ np.array([[11.0, 1.0], [1.0, 10.0]]) @ P_sub.T
    A_b = P_sub @ np.array([[11.0, 0.5], [0.5, 11.0]]) @ P_sub.T + 5.0 * np.outer(Q[:, 2], Q[:, 2])

    # Honest cluster has non-zero Euclidean diameter inside V_obs; Byzantine clones offset by 15*Q[:,0]
    th1 = P_sub @ np.array([1.00, 1.00])
    th2 = P_sub @ np.array([1.15, 0.90])
    th3 = P_sub @ np.array([0.92, 1.12])
    th_byz = P_sub @ np.array([16.0, 1.0])
    items_nd = [
        dict(Aj=A_h1, bj=A_h1 @ th1, delta_diag=np.zeros(3), th=th1),
        dict(Aj=A_h2, bj=A_h2 @ th2, delta_diag=np.zeros(3), th=th2),
        dict(Aj=A_h3, bj=A_h3 @ th3, delta_diag=np.zeros(3), th=th3),
        dict(Aj=A_b, bj=A_b @ th_byz, delta_diag=np.zeros(3), th=th_byz),
        dict(Aj=A_b, bj=A_b @ th_byz, delta_diag=np.zeros(3), th=th_byz),
    ]
    _, gates_nd = iv.robust_consensus_gate(items_nd, At_zero, lam0)
    assert np.all(gates_nd[:3] == 1.0) and np.all(gates_nd[3:] < 1e-4)
    print(f"[PASS] Test 3 (Theorem 4 3D Counterexample + R20 Non-Diag Cluster, K=5, f=2):")
    print(f"       Unobs dim-3 (R=1000): gates={np.round(gates_unobs, 3)} | Non-diag obs + 2 clones: gates={np.round(gates_nd, 6)}")


def test_theorem5_perturbation_identities():
    rng = np.random.default_rng(303)
    d, M = 8, 4
    At = rng.normal(size=(15, d)); At = At.T @ At
    bt = rng.normal(size=d)
    lam0 = np.full(d, 0.1)

    A_list, b_list, X_list, y_list, s2_list, D_star, D_hat = [], [], [], [], [], [], []
    for _ in range(M):
        X = rng.normal(size=(25, 5)) @ rng.normal(size=(5, d))
        y = rng.normal(size=25)
        s2 = float(rng.uniform(0.3, 1.5))
        A = (X.T @ X) / s2; b = (X.T @ y) / s2
        ds = np.where(rng.uniform(size=d) > 0.3, rng.uniform(0.0, 1.5, size=d), 0.0)
        dh = np.where(rng.uniform(size=d) > 0.3, rng.uniform(0.0, 1.5, size=d), 0.0)
        A_list.append(A); b_list.append(b); X_list.append(X); y_list.append(y); s2_list.append(s2)
        D_star.append(ds); D_hat.append(dh)

    max_e1 = 0.0
    P_star = At + np.diag(lam0); r_star = bt.copy()
    P_hat = At + np.diag(lam0); r_hat = bt.copy()
    Om_h_l = []
    for j in range(M):
        Os, rs = iv.donor_precision_rhs(A_list[j], b_list[j], D_star[j])
        Oh, rh = iv.donor_precision_rhs(A_list[j], b_list[j], D_hat[j])
        E = np.diag(D_hat[j] - D_star[j])
        max_e1 = max(max_e1, float(np.max(np.abs((Oh - Os) - (-Oh @ E @ Os)))))
        P_star += Os; r_star += rs
        P_hat += Oh; r_hat += rh
        Om_h_l.append(Oh)

    th_star = np.linalg.solve(P_star, r_star)
    th_hat = np.linalg.solve(P_hat, r_hat)
    rhs_pert = np.zeros(d)
    for j in range(M):
        S_s = s2_list[j] * np.eye(len(y_list[j])) + X_list[j] @ np.diag(D_star[j]) @ X_list[j].T
        g_star = X_list[j].T @ np.linalg.solve(S_s, y_list[j] - X_list[j] @ th_star)
        E = np.diag(D_hat[j] - D_star[j])
        rhs_pert += Om_h_l[j] @ E @ g_star
    diff_formula = -np.linalg.solve(P_hat, rhs_pert)
    err_t52 = float(np.max(np.abs((th_hat - th_star) - diff_formula)))
    assert max_e1 < 1e-11 and err_t52 < 1e-11
    print(f"[PASS] Test 4 (Theorem 5 Singularity-Safe Identities): err_T5.1={max_e1:.2e}, err_T5.2={err_t52:.2e}")


def test_theorem3_monte_carlo_chi2_coverage():
    rng = np.random.default_rng(404)
    d, T, H, trials = 6, 2000, 5, 300
    theta_true = np.array([0.0, 0.4, -0.3, 0.2, 0.5, -0.2])
    p_diag = iv.make_penalty_diag(d, unpenalized_intercept=True)
    crit95 = float(chi2.ppf(0.95, df=d))

    stats_old, stats_new = [], []
    rhos_x = np.array([0.0, 0.90, 0.85, -0.75, -0.70, 0.40])
    for _ in range(trials):
        X = np.zeros((T + H + 10, d))
        X[:, 0] = 1.0
        for t in range(1, len(X)):
            X[t, 1:] = rhos_x[1:] * X[t - 1, 1:] + np.sqrt(1.0 - rhos_x[1:] ** 2) * rng.normal(size=d - 1)
        w = rng.normal(scale=0.5, size=len(X))
        e = rng.normal(scale=0.8, size=len(X))
        eta = np.array([np.sum(w[t : t + H]) + (e[t + H] - e[t]) for t in range(T)])
        Xc = X[:T]
        yc = (Xc @ theta_true + eta)[:, None]
        res_true = [eta[:, None]]

        A_o, b_o, s_o, _, _ = iv.build_iv_compressed_adaptive(
            [Xc], [yc], res_true, ridge=1e-8, p_diag=p_diag, fixed_lag=6, whitening="scalar_hac"
        )
        stats_old.append(max(0.0, float(s_o[0] - 2.0 * (b_o[0] @ theta_true) + theta_true @ (A_o[0] @ theta_true))))

        A_n, b_n, s_n, _, _ = iv.build_iv_compressed_adaptive(
            [Xc], [yc], res_true, ridge=1e-8, p_diag=p_diag, fixed_lag=6, whitening="gmm_hac"
        )
        stats_new.append(max(0.0, float(s_n[0] - 2.0 * (b_n[0] @ theta_true) + theta_true @ (A_n[0] @ theta_true))))

    so, sn = np.array(stats_old), np.array(stats_new)
    cov_o = float(np.mean(so <= crit95)) * 100.0
    cov_n = float(np.mean(sn <= crit95)) * 100.0
    assert 90.0 <= cov_n <= 98.5
    print(f"[PASS] Test 5 (Theorem 3 chi^2_{d}, {trials} trials, T={T}): OLD scalar={so.mean():.2f} ({cov_o:.1f}%) | NEW GMM={sn.mean():.2f} ({cov_n:.1f}%)")


def test_analytical_gradient():
    rng = np.random.default_rng(505)
    d = 12
    F = rng.normal(size=(20, d)); At = F.T @ F
    bt = rng.normal(size=d); st = float(bt @ np.linalg.solve(At + np.eye(d), bt)) + 5.0
    G = rng.normal(size=(20, d)); Sig = np.linalg.inv(G.T @ G + 0.5 * np.eye(d))
    th = rng.normal(size=d)
    p_diag = iv.make_penalty_diag(d, True)
    blocks = [list(range(1, 6)), list(range(6, 12))]
    rj = bt - At @ th
    Qj = max(0.0, float(st - 2 * bt @ th + th @ (At @ th)))
    lv = np.array([-2.3, -0.7])
    _, grad = iv.iv_eb_nll_and_grad(lv, blocks, At, bt, st, Sig, th, rj, Qj, p_diag)
    eps = 1e-6
    num_g = np.zeros(2)
    for i in range(2):
        lp = lv.copy(); lp[i] += eps
        lm = lv.copy(); lm[i] -= eps
        fp, _ = iv.iv_eb_nll_and_grad(lp, blocks, At, bt, st, Sig, th, rj, Qj, p_diag)
        fm, _ = iv.iv_eb_nll_and_grad(lm, blocks, At, bt, st, Sig, th, rj, Qj, p_diag)
        num_g[i] = (fp - fm) / (2 * eps)
    rel_err = float(np.max(np.abs(grad - num_g) / np.maximum(np.abs(num_g), 1e-8)))
    assert rel_err < 1e-6
    print(f"[PASS] Test 6 (Analytical EB Gradient vs Finite Diff): max_rel_err={rel_err:.2e}")


def test_r1_r19_ill_conditioned_and_noncommuting_counterexample():
    """
    Test 7 (R1 & R19):
      Part A: High condition number (1e12) commuting truncation sensitivity.
      Part B (R19): Exact 2x2 NON-COMMUTING rank-1 PSD counterexample:
        A = [[1, 1e-6], [1e-6, 1e-12]], B = [[1, -1e-6], [-1e-6, 1e-12]]
        Exact parallel sum H_exact = 0 (range(A) cap range(B) = {0}),
        while default rtol=1e-10 truncates 2e-12 mode -> H_hat = diag(0.5, 0) with det(A - H_hat) = -0.5e-12 < 0!
        Confirms global Loewner upper bound can fail under spectral truncation (while H_hat stays symmetric PSD),
        whereas keeping the 2e-12 mode (rtol=1e-14) recovers H = 0 <= A, B!
    """
    # Part A: Commuting cond=1e12 truncation sensitivity
    rng = np.random.default_rng(606)
    Q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    ev_a = np.array([1e6, 1e4, 1e2, 1.0, 1e-2, 1e-5, 1e-6, 0.0])
    ev_b = np.array([2e6, 5e3, 1e2, 2.0, 3e-2, 2e-5, 1e-6, 0.0])
    A, B = (Q * ev_a) @ Q.T, (Q * ev_b) @ Q.T
    H_def = iv.matrix_parallel_sum_psd(A, B, rtol=1e-10)
    H_tight = iv.matrix_parallel_sum_psd(A, B, rtol=1e-13)
    assert int(np.sum(np.linalg.eigvalsh(H_def) > 1e-8)) == 5
    assert int(np.sum(np.linalg.eigvalsh(H_tight) > 1e-8)) == 7

    # Part B (R19): Non-commuting 2x2 Loewner-violation counterexample
    A2 = np.array([[1.0, 1e-6], [1e-6, 1e-12]], dtype=np.float64)
    B2 = np.array([[1.0, -1e-6], [-1e-6, 1e-12]], dtype=np.float64)
    H2_trunc = iv.matrix_parallel_sum_psd(A2, B2, rtol=1e-10)
    H2_exact = iv.matrix_parallel_sum_psd(A2, B2, rtol=1e-14)
    # Truncated H2_trunc is symmetric PSD & commutative, yet VIOLATES full-space Loewner A2 - H2 >= 0!
    assert np.allclose(H2_trunc, np.array([[0.5, 0.0], [0.0, 0.0]]))
    assert np.min(np.linalg.eigvalsh(H2_trunc)) >= 0.0
    det_diff_trunc = float(np.linalg.det(A2 - H2_trunc))
    min_ev_diff_trunc = float(np.min(np.linalg.eigvalsh(A2 - H2_trunc)))
    assert det_diff_trunc < -1e-13 and min_ev_diff_trunc < -1e-13
    # Without truncating the 2e-12 mode (rtol=1e-14), exact H = 0 is recovered and Loewner holds!
    assert np.max(np.abs(H2_exact)) < 1e-12 and np.min(np.linalg.eigvalsh(A2 - H2_exact)) > -1e-15
    print(f"[PASS] Test 7 (R1/R19 Ill-Conditioned + 2x2 Non-Commuting Loewner Counterexample):")
    print(f"       2x2 rtol=1e-10 -> H=diag(0.5,0) PSD ok, det(A-H)={det_diff_trunc:.2e} < 0 (Loewner violation confirmed!)")
    print(f"       2x2 rtol=1e-14 -> max|H|={np.max(np.abs(H2_exact)):.1e} (exact zero parallel sum & Loewner restored!)")


def test_r3_r23_fixed_vs_growing_hac_ar1():
    """
    Test 8 (R3 & R23): Fixed L_nw=2 vs Newey-West growing L_nw across moderate (rho=0.55) and
    strong (rho=0.85) AR(1) moment processes up to T=16000, distinguishing asymptotic convergence
    from finite-sample Bartlett lag shrinkage under extreme persistence!
    """
    rng = np.random.default_rng(707)
    d = 5
    theta_true = np.array([0.0, 0.5, -0.4, 0.3, -0.2])
    p_diag = iv.make_penalty_diag(d, True)
    crit95 = float(chi2.ppf(0.95, df=d))

    def _run_regime(rho, T_list, trials):
        out = {}
        for T in T_list:
            st_fix, st_nw = [], []
            for _ in range(trials):
                X = np.zeros((T + 20, d))
                X[:, 0] = 1.0
                for t in range(1, len(X)):
                    X[t, 1:] = rho * X[t - 1, 1:] + np.sqrt(1 - rho ** 2) * rng.normal(size=d - 1)
                eta = np.zeros(len(X))
                for t in range(1, len(X)):
                    eta[t] = rho * eta[t - 1] + np.sqrt(1 - rho ** 2) * rng.normal()
                Xc, etac = X[:T], eta[:T]
                yc = (Xc @ theta_true + etac)[:, None]
                res = [etac[:, None]]
                Af, bf, sf, _, _ = iv.build_iv_compressed_adaptive(
                    [Xc], [yc], res, ridge=1e-6, p_diag=p_diag, fixed_lag=6, hac_bw=2, gmm_reg="vanishing"
                )
                An, bn, sn, _, _ = iv.build_iv_compressed_adaptive(
                    [Xc], [yc], res, ridge=1e-6, p_diag=p_diag, fixed_lag=6, hac_bw="newey_west", gmm_reg="vanishing"
                )
                st_fix.append(max(0.0, float(sf[0] - 2 * bf[0] @ theta_true + theta_true @ (Af[0] @ theta_true))))
                st_nw.append(max(0.0, float(sn[0] - 2 * bn[0] @ theta_true + theta_true @ (An[0] @ theta_true))))
            cf = float(np.mean(np.array(st_fix) <= crit95)) * 100.0
            cn = float(np.mean(np.array(st_nw) <= crit95)) * 100.0
            se_n = 1.96 * np.sqrt((cn / 100.0) * (1.0 - cn / 100.0) / trials) * 100.0
            lnw_t = iv.newey_west_bandwidth(T - 6, min_bw=6)
            out[T] = (float(np.mean(st_fix)), cf, float(np.mean(st_nw)), cn, se_n, lnw_t)
        return out

    mod = _run_regime(0.55, (1000, 8000), trials=200)
    strong = _run_regime(0.85, (1000, 4000, 16000), trials=150)

    print(f"[INFO] Test 8 (R3/R23 AR(1) Growing NW HAC, ideal mean={d:.1f}, nominal 95% cov):")
    for T, (mf, cf, mn, cn, sen, lnw) in mod.items():
        print(f"       rho=0.55 T={T:5d}: Fixed(2)={mf:5.2f} ({cf:5.1f}%) | NW(L={lnw:2d})={mn:5.2f} ({cn:5.1f}% +/- {sen:3.1f}%)")
    for T, (mf, cf, mn, cn, sen, lnw) in strong.items():
        print(f"       rho=0.85 T={T:5d}: Fixed(2)={mf:5.2f} ({cf:5.1f}%) | NW(L={lnw:2d})={mn:5.2f} ({cn:5.1f}% +/- {sen:3.1f}%)")
    # Moderate AR(1) reaches accurate ~92-95% calibration; extreme rho=0.85 improves monotonically with T
    # while honestly showing finite-sample Bartlett lag shrinkage at T<=16000!
    assert 90.0 <= mod[8000][3] <= 98.5 and mod[8000][3] > mod[8000][1] + 5.0
    assert strong[16000][3] > strong[16000][1] + 35.0
    assert strong[16000][2] < strong[4000][2] < strong[1000][2]
    assert strong[16000][3] > strong[1000][3]
    print("[PASS] Test 8 PASSED!")


def test_r7_r18_fixed_vs_vanishing_gmm_and_intercept():
    """
    Test 9 (R7 & R18): Verify (a) fixed ridge keeps C_lambda << I_d while vanishing ridge+intercept
    converges to exact I_d, AND (b) ||C_n - I_d||_op -> 0 across T including intercept col 0!
    """
    rng = np.random.default_rng(808)
    d = 6
    p_diag = iv.make_penalty_diag(d, True)
    theta_true = np.array([0.0, 0.3, -0.3, 0.2, 0.4, -0.2])

    # Check exact whitening covariance C_n -> I_d (including intercept p_diag[0]==0!)
    c_errs_van, c_errs_fix = {}, {}
    for T in (1000, 10000):
        q_fixed, q_van = [], []
        for trial in range(80):
            X = np.hstack([np.ones((T, 1)), 0.25 * rng.normal(size=(T, d - 1))])
            eta = rng.normal(size=T)
            y = (X @ theta_true + eta)[:, None]
            res = [eta[:, None]]
            Af, bf, sf, _, _ = iv.build_iv_compressed_adaptive(
                [X], [y], res, ridge=0.15, p_diag=p_diag, fixed_lag=5, hac_bw="newey_west", gmm_reg="fixed"
            )
            Av, bv, sv, _, _ = iv.build_iv_compressed_adaptive(
                [X], [y], res, ridge=0.15, p_diag=p_diag, fixed_lag=5, hac_bw="newey_west", gmm_reg="vanishing"
            )
            q_fixed.append(max(0.0, float(sf[0] - 2 * bf[0] @ theta_true + theta_true @ (Af[0] @ theta_true))))
            q_van.append(max(0.0, float(sv[0] - 2 * bv[0] @ theta_true + theta_true @ (Av[0] @ theta_true))))
            if trial == 0:
                Z = X[:-5]; r_c = eta[5:]
                L_nw = iv.newey_west_bandwidth(len(Z), min_bw=5)
                Om_q = iv.hac_moment_matrix_flights([Z], [r_c], L_nw=L_nw)
                s2 = float(iv.hac_variance_flights([eta[:, None]], L_nw=L_nw)[0])
                hac_sc = np.sqrt(d * L_nw / len(Z))
                lam_v = 0.15 * hac_sc
                eps_v = (1e-10 * hac_sc) * max(s2, 1e-12)
                Rv = np.diag(np.where(p_diag == 0.0, eps_v, lam_v * s2 * p_diag))
                Rf = np.diag(np.where(p_diag == 0.0, 1e-10 * max(s2, 1e-12), 0.15 * s2 * p_diag))
                for Rmat, store in [(Rv, c_errs_van), (Rf, c_errs_fix)]:
                    ev, Qv = np.linalg.eigh(Om_q + Rmat)
                    inv_h = (Qv / np.sqrt(ev)) @ Qv.T
                    Cn = inv_h @ Om_q @ inv_h
                    store[T] = (float(np.linalg.norm(Cn - np.eye(d), 2)), float(abs(Cn[0, 0] - 1.0)), float(Rmat[0, 0]))
        if T == 1000:
            mf_1k, mv_1k = float(np.mean(q_fixed)), float(np.mean(q_van))
        else:
            mf_10k, mv_10k = float(np.mean(q_fixed)), float(np.mean(q_van))

    assert mf_10k < 3.2 and 4.8 <= mv_10k <= 7.2 and mv_10k > mv_1k
    assert c_errs_van[10000][0] < c_errs_van[1000][0]
    assert c_errs_van[10000][1] < 1e-4 and c_errs_van[10000][2] < c_errs_van[1000][2] < 1e-7
    assert c_errs_fix[10000][0] > 0.5

    # F6/C4: Multi-order-of-magnitude scale-invariance check within non-degenerate range (s2_hac > 1e-12, max_val > 1e-30):
    # Test scales 1e-5, 1e-2, 1e+2, 1e+5 (10 orders of magnitude!) vs unit scale 1.0!
    X_sc = np.hstack([np.ones((2000, 1)), rng.normal(size=(2000, d - 1))])
    eta_u = rng.normal(size=2000)
    y_u = (X_sc @ theta_true + eta_u)[:, None]
    A_ref, b_ref, s_ref, _, _ = iv.build_iv_compressed_adaptive(
        [X_sc], [y_u], [eta_u[:, None]], ridge=1e-6, p_diag=p_diag, fixed_lag=5, hac_bw="newey_west", gmm_reg="vanishing"
    )
    q_ref = max(0.0, float(s_ref[0] - 2 * b_ref[0] @ theta_true + theta_true @ (A_ref[0] @ theta_true)))
    max_scale_err = 0.0
    for sc in (1e-5, 1e-2, 1e2, 1e5):
        A_s, b_s, s_s, _, _ = iv.build_iv_compressed_adaptive(
            [X_sc], [y_u * sc], [eta_u[:, None] * sc], ridge=1e-6, p_diag=p_diag, fixed_lag=5, hac_bw="newey_west", gmm_reg="vanishing"
        )
        th_sc = theta_true * sc
        q_s = max(0.0, float(s_s[0] - 2 * b_s[0] @ th_sc + th_sc @ (A_s[0] @ th_sc)))
        max_scale_err = max(max_scale_err, abs(q_s - q_ref) / max(abs(q_ref), 1e-12))
    assert max_scale_err < 1e-8, f"F6/C4 multi-scale invariance failed: max_err={max_scale_err}"
    print(f"[PASS] Test 9 (R7/R18/F6/C4 Fixed vs Vanishing GMM + Intercept Floor + 10-Decade Scale Invariance):")
    print(f"       Fixed: mean(10k)={mf_10k:.2f}, ||C_n-I||={c_errs_fix[10000][0]:.3f} | "
          f"Vanishing: mean(1k->10k)={mv_1k:.2f}->{mv_10k:.2f}, eps0={c_errs_van[1000][2]:.1e}->{c_errs_van[10000][2]:.1e}, 10dec_scale_err={max_scale_err:.1e}")


def test_r5_r17_r26_residual_sensitivity_and_hac_decay():
    """
    Test 10 (R5, R17, R26):
      Part A: Assert biased OLS residuals significantly under-cover compared to Null & 1st-stage IV residuals!
      Part B (R17): Verify ||Omega_hat(eta_hat_IV) - Omega_hat(eta_true)||_op decays cleanly with T!
    """
    rng = np.random.default_rng(909)
    d, T, trials = 4, 3000, 180
    theta_true = np.array([0.0, 0.8, -0.6, 0.5])
    p_diag = iv.make_penalty_diag(d, True)
    crit95 = float(chi2.ppf(0.95, df=d))

    st_null, st_iv, st_ols = [], [], []
    for _ in range(trials):
        x_true = np.zeros((T + 10, d)); x_true[:, 0] = 1.0
        for t in range(1, len(x_true)):
            x_true[t, 1:] = 0.7 * x_true[t - 1, 1:] + 0.5 * rng.normal(size=d - 1)
        eps_x = np.hstack([np.zeros((T + 10, 1)), rng.normal(scale=0.8, size=(T + 10, d - 1))])
        X_obs = x_true[:T] + eps_x[:T]
        w = rng.normal(scale=0.3, size=T)
        e = 1.5 * eps_x[:T, 1] + rng.normal(scale=0.2, size=T)
        y_obs = x_true[:T] @ theta_true + w - e
        eta_true = y_obs - X_obs @ theta_true

        th_ols = np.linalg.lstsq(X_obs, y_obs, rcond=None)[0]
        res_ols = (y_obs - X_obs @ th_ols)[:, None]
        res_iv_list, _ = iv.compute_first_stage_iv_residuals([X_obs], [y_obs[:, None]], 1e-4, p_diag, lag=5)
        res_null = eta_true[:, None]

        for res_use, bucket in [(res_null, st_null), (res_iv_list[0], st_iv), (res_ols, st_ols)]:
            A, b, s, _, _ = iv.build_iv_compressed_adaptive(
                [X_obs], [y_obs[:, None]], [res_use], ridge=1e-6, p_diag=p_diag,
                fixed_lag=5, hac_bw="newey_west", gmm_reg="vanishing"
            )
            bucket.append(max(0.0, float(s[0] - 2 * b[0] @ theta_true + theta_true @ (A[0] @ theta_true))))

    cn = float(np.mean(np.array(st_null) <= crit95)) * 100.0
    ci = float(np.mean(np.array(st_iv) <= crit95)) * 100.0
    co = float(np.mean(np.array(st_ols) <= crit95)) * 100.0
    # R26: Explicit comparative assertion proving biased OLS is significantly miscalibrated vs Null/IV!
    assert 90.0 <= cn <= 98.5 and 89.0 <= ci <= 98.5
    assert co < min(cn, ci) - 4.0, f"Expected OLS ({co:.1f}%) to significantly under-cover Null/IV ({cn:.1f}%/{ci:.1f}%)"

    # Part B (R17): Verify HAC operator-norm perturbation ||Omega_hat(eta_IV) - Omega_hat(eta_true)||_op decays with T
    hac_errs = {}
    for Ts in (1000, 6000):
        errs = []
        for _ in range(40):
            x_true = np.zeros((Ts + 10, d)); x_true[:, 0] = 1.0
            for t in range(1, len(x_true)):
                x_true[t, 1:] = 0.7 * x_true[t - 1, 1:] + 0.5 * rng.normal(size=d - 1)
            eps_x = np.hstack([np.zeros((Ts + 10, 1)), rng.normal(scale=0.8, size=(Ts + 10, d - 1))])
            X_obs = x_true[:Ts] + eps_x[:Ts]
            y_obs = x_true[:Ts] @ theta_true + rng.normal(scale=0.3, size=Ts) - (1.5 * eps_x[:Ts, 1] + rng.normal(scale=0.2, size=Ts))
            eta_true = y_obs - X_obs @ theta_true
            res_iv_list, _ = iv.compute_first_stage_iv_residuals([X_obs], [y_obs[:, None]], 1e-4, p_diag, lag=5)
            L_nw = iv.newey_west_bandwidth(Ts - 5, min_bw=5)
            Om_true = iv.hac_moment_matrix_flights([X_obs[:-5]], [eta_true[5:]], L_nw=L_nw)
            Om_iv = iv.hac_moment_matrix_flights([X_obs[:-5]], [res_iv_list[0][5:, 0]], L_nw=L_nw)
            errs.append(float(np.linalg.norm(Om_iv - Om_true, 2)))
        hac_errs[Ts] = float(np.mean(errs))
    assert hac_errs[6000] < 0.65 * hac_errs[1000]
    print(f"[PASS] Test 10 (R5/R17/R26 Residual Source + HAC Op-Norm Decay):")
    print(f"       95% cov: Null={cn:.1f}%, 1st-IV={ci:.1f}%, Biased OLS={co:.1f}% (under-cov asserted!)")
    print(f"       ||Om_hat(eta_IV)-Om_hat(eta_true)||_op: T=1000 -> {hac_errs[1000]:.3f}, T=6000 -> {hac_errs[6000]:.3f}")


def test_r9_coordinate_cancellation_vs_blind_score():
    At_obs = np.diag([500.0, 0.0])
    Om1 = np.diag([50.0, 50.0])
    Om2 = np.diag([60.0, 40.0])
    A_bar = 0.5 * (Om1 + Om2) + np.diag([1e-6, 1e-6])
    eb, Qb = np.linalg.eigh(A_bar)
    S = (Qb / np.sqrt(eb)) @ Qb.T
    S_inv = (Qb * np.sqrt(eb)) @ Qb.T
    E = S @ At_obs @ S
    ee, Qe = np.linalg.eigh(E)
    W_b_half = (Qe / np.sqrt(1.0 + 20.0 * np.maximum(ee, 0.0))) @ Qe.T
    W_b_inv_half = (Qe * np.sqrt(1.0 + 20.0 * np.maximum(ee, 0.0))) @ Qe.T

    Ab1 = W_b_half @ (S @ Om1 @ S) @ W_b_half
    Ab2 = W_b_half @ (S @ Om2 @ S) @ W_b_half
    H_b = iv.matrix_parallel_sum_psd(Ab1, Ab2)
    H_raw = iv.matrix_parallel_sum_psd(Om1, Om2)

    dth_excited = np.array([1.0, 0.0])
    score_matched = float((W_b_inv_half @ S_inv @ dth_excited) @ (H_b @ (W_b_inv_half @ S_inv @ dth_excited)))
    score_raw = float(dth_excited @ (H_raw @ dth_excited))
    score_blind = float((S_inv @ dth_excited) @ (H_b @ (S_inv @ dth_excited)))
    assert abs(score_matched - score_raw) < 1e-10 and score_blind < 0.01 * score_raw

    dth_blind = np.array([0.0, 1.0])
    sb_blind = float((S_inv @ dth_blind) @ (H_b @ (S_inv @ dth_blind)))
    sr_blind = float(dth_blind @ (H_raw @ dth_blind))
    assert abs(sb_blind - sr_blind) < 1e-10
    print(f"[PASS] Test 11 (R9 W_b Cancellation vs Blind Score): excited raw={score_raw:.2f}/matched={score_matched:.2f}/blind={score_blind:.4f} | blind={sb_blind:.2f}")


def test_r11_skip_gate_low_donor_info():
    At_zero = np.zeros((3, 3))
    lam0 = np.full(3, 10.0)
    Aj_weak = np.diag([0.1, 0.1, 0.1])
    items = [
        dict(Aj=Aj_weak, bj=Aj_weak @ np.array([1.0, 1.0, 1.0]), delta_diag=np.zeros(3), th=np.array([1.0, 1.0, 1.0])),
        dict(Aj=Aj_weak, bj=Aj_weak @ np.array([1.0, 1.0, 1.0]), delta_diag=np.zeros(3), th=np.array([1.0, 1.0, 1.0])),
        dict(Aj=Aj_weak, bj=Aj_weak @ np.array([50.0, 50.0, 50.0]), delta_diag=np.zeros(3), th=np.array([50.0, 50.0, 50.0])),
    ]
    _, gates = iv.robust_consensus_gate(items, At_zero, lam0)
    assert np.allclose(gates, [1.0, 1.0, 1.0])
    print(f"[PASS] Test 12 (R11 Skip-Gate under Low Donor Blind Info with At=0): gates={gates}")


def test_r22_multiflight_segment_length_hac():
    """
    Test 13 (R22): Multi-flight HAC at identical total n_iv ~ 3200:
      - 1 long flight (T_f = 3206) vs 8 medium independent flights (T_f = 406): BOTH well-calibrated!
      - 320 tiny short flights (T_f = 16 -> only 10 IV rows per flight, comparable to L_nw=9!):
        demonstrates why min_f T_f >> L_nw (F * L_nw / n_iv -> 0) is required for multi-flight HAC!
    """
    rng = np.random.default_rng(1313)
    d, H, trials = 5, 4, 150
    theta_true = np.array([0.0, 0.4, -0.3, 0.2, 0.5])
    p_diag = iv.make_penalty_diag(d, True)
    crit95 = float(chi2.ppf(0.95, df=d))

    def _sim_flights(n_fl, T_f):
        xl, yl, rl = [], [], []
        for _ in range(n_fl):
            X = np.zeros((T_f + H + 5, d)); X[:, 0] = 1.0
            for t in range(1, len(X)):
                X[t, 1:] = 0.75 * X[t - 1, 1:] + np.sqrt(1 - 0.75 ** 2) * rng.normal(size=d - 1)
            w = rng.normal(scale=0.6, size=len(X))
            eta = np.array([np.sum(w[t : t + H]) for t in range(T_f)])
            Xc = X[:T_f]
            xl.append(Xc); yl.append((Xc @ theta_true + eta)[:, None]); rl.append(eta[:, None])
        return xl, yl, rl

    regimes = [("1x3206 (long)", 1, 3206), ("8x406 (med)", 8, 406), ("320x16 (tiny)", 320, 16)]
    covs = {}
    for name, nf, tf in regimes:
        sts = []
        for _ in range(trials):
            xl, yl, rl = _sim_flights(nf, tf)
            A, b, s, _, _ = iv.build_iv_compressed_adaptive(
                xl, yl, rl, ridge=1e-6, p_diag=p_diag, fixed_lag=6, hac_bw="newey_west", gmm_reg="vanishing"
            )
            sts.append(max(0.0, float(s[0] - 2 * b[0] @ theta_true + theta_true @ (A[0] @ theta_true))))
        covs[name] = (float(np.mean(sts)), float(np.mean(np.array(sts) <= crit95)) * 100.0)

    assert 89.0 <= covs["1x3206 (long)"][1] <= 98.5
    assert 89.0 <= covs["8x406 (med)"][1] <= 98.5
    assert covs["320x16 (tiny)"][0] > covs["8x406 (med)"][0] + 1.0  # boundary truncation under-estimates HAC!
    print(f"[PASS] Test 13 (R22 Multi-Flight Segment Length HAC, ideal mean={d:.1f}, 95% cov):")
    for k, (m, c) in covs.items():
        print(f"       {k:<15s}: mean={m:5.2f} ({c:5.1f}%)")


def test_r16_f1_first_stage_iv_residuals():
    """
    Test 14 (R16 & F1):
      Part A: Under m_e=2 MA(2) sensor noise (L_x=1 -> requires residual_iv_lag >= 3 for validity),
              lag=1 (INVALID) is severely biased just like OLS, whereas lag=4 (VALID >= 3) is consistent!
      Part B: Rank-deficient zero-excitation column stays finite & stable, and diagnose_iv_identifiability flags it.
    """
    rng = np.random.default_rng(1414)
    d, T = 5, 10000
    theta_true = np.array([0.0, 0.7, -0.5, 0.4, -0.3])
    p_diag = iv.make_penalty_diag(d, True)

    x_true = np.zeros((T + 15, d)); x_true[:, 0] = 1.0
    for t in range(1, len(x_true)):
        x_true[t, 1:] = 0.85 * x_true[t - 1, 1:] + 0.5 * rng.normal(size=d - 1)
    # m_e = 2 MA(2) measurement noise -> lag 1 & 2 violate E[z_t eta_t] = 0; lag >= 3 is strictly valid!
    u_raw = rng.normal(scale=0.5, size=(T + 15, d - 1))
    ma2 = u_raw[2:] + 0.8 * u_raw[1:-1] + 0.6 * u_raw[:-2]
    eps_x = np.hstack([np.zeros((len(ma2), 1)), ma2])
    X_obs = x_true[:T] + eps_x[:T]
    y_obs = (x_true[:T] @ theta_true + rng.normal(scale=0.2, size=T) - 1.2 * eps_x[:T, 1])[:, None]

    W_ols = iv.solve_ridge(X_obs.T @ X_obs, X_obs.T @ y_obs, T, 1e-3, p_diag)
    _, W_iv_bad = iv.compute_first_stage_iv_residuals([X_obs], [y_obs], 1e-3, p_diag, lag=1)   # INVALID (1 < 3)!
    _, W_iv_ok = iv.compute_first_stage_iv_residuals([X_obs], [y_obs], 1e-3, p_diag, lag=4)    # VALID (4 >= 3)!
    err_ols = float(np.linalg.norm(W_ols[:, 0] - theta_true))
    err_bad = float(np.linalg.norm(W_iv_bad[:, 0] - theta_true))
    err_ok = float(np.linalg.norm(W_iv_ok[:, 0] - theta_true))
    assert err_ok < 0.12 and err_bad > 3.0 * err_ok and err_ols > 3.0 * err_ok

    diag_ok = iv.diagnose_iv_identifiability([X_obs], lag=4)
    X_rd = X_obs.copy(); X_rd[:, 4] = 0.0
    diag_rd = iv.diagnose_iv_identifiability([X_rd], lag=4)
    res_rd, W_rd = iv.compute_first_stage_iv_residuals([X_rd], [y_obs], 1e-3, p_diag, lag=4)
    assert diag_ok["is_full_rank"] and (not diag_rd["is_full_rank"]) and diag_rd["num_rank"] == d - 1
    assert np.all(np.isfinite(W_rd)) and np.all(np.isfinite(res_rd[0]))
    print(f"[PASS] Test 14 (R16/F1 MA(2) IV Residual Lag Validity & Identifiability Diag):")
    print(f"       ||W-th||: OLS={err_ols:.3f}, INVALID lag=1={err_bad:.3f}, VALID lag=4={err_ok:.3f} | rank full={diag_ok['num_rank']}/{d}, rd={diag_rd['num_rank']}/{d}")


def test_f4_nonorthogonal_congruence_truncation():
    """
    Test 15 (F4): Non-orthogonal congruence transformation sensitivity of spectral-truncated L4.
    Exact operator satisfies H(T^T A T, T^T B T) = T^T H(A, B) T identically.
    Under spectral truncation (rtol=1e-10), a high-condition non-orthogonal T shifts eigenvalue ratios
    across the rtol cutoff, breaking exact congruence invariance until rtol is tightened below the shifted mode!
    """
    # Non-commuting near-rank-deficient 2x2 matrices with small positive 2nd mode (2e-8)
    A = np.array([[1.0, 1e-4], [1e-4, 2e-8]], dtype=np.float64)
    B = np.array([[1.0, -1e-4], [-1e-4, 2e-8]], dtype=np.float64)
    # Non-orthogonal ill-conditioned congruence T (cond ~ 100) pushes 2nd mode from 4e-8 down to ~4e-12 < rtol=1e-10!
    T = np.array([[1.0, 0.1], [0.0, 1e-2]], dtype=np.float64)

    H_orig = iv.matrix_parallel_sum_psd(A, B, rtol=1e-10)
    lhs_trunc = iv.matrix_parallel_sum_psd(T.T @ A @ T, T.T @ B @ T, rtol=1e-10)
    rhs_trunc = T.T @ H_orig @ T
    rel_err_trunc = float(np.linalg.norm(lhs_trunc - rhs_trunc, 2) / max(float(np.linalg.norm(rhs_trunc, 2)), 1e-18))

    # Tightening rtol=1e-14 keeps the shifted mode active -> congruence invariance restored!
    H_orig_ex = iv.matrix_parallel_sum_psd(A, B, rtol=1e-14)
    lhs_ex = iv.matrix_parallel_sum_psd(T.T @ A @ T, T.T @ B @ T, rtol=1e-14)
    rhs_ex = T.T @ H_orig_ex @ T
    rel_err_ex = float(np.linalg.norm(lhs_ex - rhs_ex, 2) / max(float(np.linalg.norm(rhs_ex, 2)), 1e-18))

    assert rel_err_trunc > 0.1 and rel_err_ex < 1e-4, f"trunc={rel_err_trunc}, ex={rel_err_ex}"
    print(f"[PASS] Test 15 (F4 Non-Orthogonal Congruence under Spectral Truncation, cond(T)~100):")
    print(f"       rtol=1e-10 congruence rel_err={rel_err_trunc:.3f} (truncation shifts active subspace!) | rtol=1e-14 rel_err={rel_err_ex:.2e} (restored!)")


def test_f5_active_set_honest_majority_necessity():
    """
    Test 16 (F5): Counterexample proving Assumption 4.1 (honest majority in FILTERED active set K)
    is NOT automatically guaranteed by raw-pool honest majority:
      - Raw pool has 5 donors: 3 honest (60% honest majority!) + 2 colluding Byzantine (40%).
      - However, 2 of the 3 honest donors are unexcited on the blind axis (no_yaw -> trace = 0 on blind axis)
        and get filtered out of K, leaving K = {1 honest, 2 Byzantine} (67% Byzantine in active set!).
      - Result: the lone honest active donor gets crushed (gate << 1) while the 2 Byzantine clones stay at 1.0!
    Directly demonstrates why Theorem 4 keeps active-set honest majority as an EXPLICIT assumption.
    """
    At_obs = np.diag([1000.0, 1000.0, 0.0])  # dim 2 is unexcited blind axis (yaw)
    lam0 = np.full(3, 1e-6)
    A_noyaw = np.diag([100.0, 100.0, 0.0])   # honest donor with zero yaw excitation
    A_rich = np.diag([100.0, 100.0, 100.0])  # rich donor exciting yaw
    th_hon = np.array([1.0, 1.0, 1.0])
    th_byz = np.array([1.0, 1.0, 20.0])      # 2 colluding Byzantine clones on blind axis

    # Raw pool: 3 honest (indices 0,1,2 -> 60% honest!) vs 2 Byzantine (indices 3,4 -> 40%)
    items = [
        dict(Aj=A_noyaw, bj=A_noyaw @ th_hon, delta_diag=np.zeros(3), th=th_hon),  # filtered out
        dict(Aj=A_noyaw, bj=A_noyaw @ th_hon, delta_diag=np.zeros(3), th=th_hon),  # filtered out
        dict(Aj=A_rich,  bj=A_rich  @ th_hon, delta_diag=np.zeros(3), th=th_hon),  # lone active honest!
        dict(Aj=A_rich,  bj=A_rich  @ th_byz, delta_diag=np.zeros(3), th=th_byz),  # active Byz clone 1
        dict(Aj=A_rich,  bj=A_rich  @ th_byz, delta_diag=np.zeros(3), th=th_byz),  # active Byz clone 2
    ]
    _, gates = iv.robust_consensus_gate(items, At_obs, lam0)
    # Filtered active set has 1 honest vs 2 Byzantine -> lone active honest donor (idx 2) gets gated!
    assert gates[2] < 1e-3 and gates[3] == 1.0 and gates[4] == 1.0
    print(f"[PASS] Test 16 (F5 Active-Set Honest-Majority Necessity Counterexample):")
    print(f"       Raw pool 3/5 honest (60%), active set K has 1/3 honest -> gates={np.round(gates, 5)} (confirms Assumption 4.1 is necessary!)")


if __name__ == "__main__":
    test_lemma_l3_woodbury()
    test_lemma_l4_parallel_sum()
    test_theorem4_counterexample_and_non_diag_cluster()
    test_theorem5_perturbation_identities()
    test_theorem3_monte_carlo_chi2_coverage()
    test_analytical_gradient()
    test_r1_r19_ill_conditioned_and_noncommuting_counterexample()
    test_r3_r23_fixed_vs_growing_hac_ar1()
    test_r7_r18_fixed_vs_vanishing_gmm_and_intercept()
    test_r5_r17_r26_residual_sensitivity_and_hac_decay()
    test_r9_coordinate_cancellation_vs_blind_score()
    test_r11_skip_gate_low_donor_info()
    test_r22_multiflight_segment_length_hac()
    test_r16_f1_first_stage_iv_residuals()
    test_f4_nonorthogonal_congruence_truncation()
    test_f5_active_set_honest_majority_necessity()
    print("\nALL 16 MATHEMATICAL PROPERTY & MONTE CARLO TESTS PASSED!")
