"""
Quick test: Does Bayesian Predictive Variance normalization
  z_a^2(t) = r_a^2(t) / (s2_train_a + x(t)^T Sigma_post_a x(t))
eliminate unseen-maneuver false alarms at dose=0% / 5% while preserving fault sensitivity?
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(r"D:\UAV-Distributed-Diagnosis")
V7_DIR = ROOT / "federated_sysid_pilot_v7"
V7_RES = V7_DIR / "results"
PILOT_DIR = ROOT / "anisotropic_fedsysid_pilot_v1"
sys.path.insert(0, str(V7_DIR))
sys.path.insert(0, str(PILOT_DIR))
from arx import design, P, RIDGE, OFFSET  # noqa: E402
from config import BASE  # noqa: E402
import exp3_iv_afedsysid_v7 as e3  # noqa: E402
import exp4a_rflysim_fault_loop as e4a  # noqa: E402


def causal_ewma_predvar(x, y, W, s2_tr, Sigma_post=None, mode="yaw"):
    """
    Causal EWMA of standardized squared residual.
    If Sigma_post (3, 36, 36) is provided, divides r_a^2(t) by s2_tr[a] + x(t)^T Sigma_post[a] x(t).
    """
    res = y - x @ W  # (T, 3)
    if Sigma_post is None:
        denom = s2_tr[None, :]
    else:
        # Fast BLAS form: x @ Sigma_post[a] -> (3, T, 36), dot with x -> (T, 3)
        epist = np.sum((x[None, :, :] @ Sigma_post) * x[None, :, :], axis=-1).T.clip(0.0)
        denom = s2_tr[None, :] + epist
    z2 = (res ** 2) / denom
    inst = z2[:, 2] if mode == "yaw" else np.mean(z2, axis=1)
    ewma = np.empty_like(inst)
    val = inst[0]
    for i in range(len(inst)):
        val = e4a.EWMA_BETA * inst[i] + (1.0 - e4a.EWMA_BETA) * val
        ewma[i] = val
    return ewma


def main():
    dll = e4a.compile_fault_dll()
    eval_data = e4a.simulate_eval_suite(dll)
    f = pd.read_csv(V7_RES / "flights.csv")
    tr = np.load(V7_RES / "train.npy", mmap_mode="r")
    cases = pd.read_csv(V7_RES / "cases.csv").query("split=='test'").copy()

    DOSES = [0, 5, 10, 25]
    REPS = [0, 1]  # quick 2 reps x 4 devices = 8 runs per dose
    blocks = {}
    for key, g in f.query("split=='train' and device in @BASE and rep in @REPS").groupby(
        ["device", "role", "rep", "dose"]
    ):
        x, y = design(tr[g.row.to_numpy()])
        xf, yf = x.reshape(-1, 36), y.reshape(-1, 3)
        n = len(xf)
        G, h = xf.T @ xf, xf.T @ yf
        W_loc = e3.solve_local_ridge(G, h, n)
        res = y - np.einsum("fti,ia->fta", x, W_loc)
        s2_hac = e3.hac_variance(res, L_nw=5)
        Aj_l, bj_l, Sig_l, th_l = [], [], [], []
        for a in range(3):
            Aj = G / s2_hac[a]
            bj = h[:, a] / s2_hac[a]
            lam0_j = (n * RIDGE / s2_hac[a]) * np.diag(P)
            lam0_j[0] = 1e-10
            Sj = np.linalg.inv(Aj + np.diag(lam0_j))
            Sj = 0.5 * (Sj + Sj.T)
            Aj_l.append(Aj); bj_l.append(bj); Sig_l.append(Sj); th_l.append(Sj @ bj)
        iv = e3.build_iv_compressed(x, y, s2_hac, lag=5) if key[1] == "local" else None
        blocks[key] = dict(n=n, G=G, h=h, x=x, y=y, W=W_loc, s2_hac=s2_hac, Aj=Aj_l, bj=bj_l, Sig=Sig_l, th=th_l, iv=iv)

    onset = e4a.FAULT_FRAME - 59
    rows = []
    for dose in DOSES:
        for dev in BASE:
            for rep in REPS:
                bt = blocks[(dev, "local", rep, dose)]
                nt, Gt, ht, W_loc, s2t = bt["n"], bt["G"], bt["h"], bt["W"], bt["s2_hac"]
                sub_c = cases.query("target==@dev and rep==@rep and dose==@dose")
                donor_blks = [blocks[(r.donor, r.relation, rep, 100 if r.relation == "rich" else 0)] for r in sub_c.itertuples()]

                W_iv = np.zeros((36, 3))
                Sig_iv = np.zeros((3, 36, 36))
                Sig_loc = np.zeros((3, 36, 36))
                # Also compute Fleet Variance across donors (inter-donor heterogeneity floor!)
                Sig_iv_fleet = np.zeros((3, 36, 36))
                M_cnt = len(donor_blks)
                At_iv, bt_iv, st_iv = bt["iv"]
                for a in range(3):
                    At, bt_vec = bt["Aj"][a], bt["bj"][a]
                    lam0_t = (nt * RIDGE / s2t[a]) * np.diag(P)
                    lam0_safe = lam0_t.copy(); lam0_safe[0] = 1e-10
                    Sig_loc[a] = np.linalg.inv(At + np.diag(lam0_safe))
                    P_avg = At + np.diag(lam0_t)
                    r_avg = bt_vec.copy()
                    donor_ws = []
                    for b in donor_blks:
                        tau2 = e3.fit_tau2_iv_eb(At_iv[a], bt_iv[a], st_iv[a], b["Sig"][a], b["th"][a])
                        Om, rhs = e3.donor_omega_rhs(b["Aj"][a], b["bj"][a], tau2)
                        P_avg += Om / M_cnt
                        r_avg += rhs / M_cnt
                        if b["n"] > 0:
                            donor_ws.append(b["W"][:, a])
                    W_iv[:, a] = np.linalg.solve(P_avg, r_avg)
                    P_safe = P_avg.copy(); P_safe[0, 0] += 1e-10
                    Sig_iv[a] = np.linalg.inv(P_safe)
                    # Inter-donor empirical parameter spread projected onto target's null space!
                    D_mat = np.array(donor_ws) - W_iv[:, a][None, :]
                    Cov_fleet = (D_mat.T @ D_mat) / max(len(donor_ws), 1)
                    # Effective epistemic cov = posterior cov + null-space projection of fleet spread
                    # Weight of donor in each direction is P_safe^{-1} (P_avg - At)
                    W_don_proj = np.linalg.solve(P_safe, P_avg - At)
                    Sig_iv_fleet[a] = Sig_iv[a] + W_don_proj @ Cov_fleet @ W_don_proj.T

                for mname, Wm, Sm in [
                    ("Local (ConstVar)", W_loc, None),
                    ("Local (PredVar)", W_loc, Sig_loc),
                    ("IV-AFed (ConstVar)", W_iv, None),
                    ("IV-AFed (PostVar)", W_iv, Sig_iv),
                    ("IV-AFed (FleetUnc)", W_iv, Sig_iv_fleet),
                ]:
                    tr_res = bt["y"] - np.einsum("fti,ia->fta", bt["x"], Wm)
                    s2_tr = np.mean(tr_res ** 2, axis=(0, 1)).clip(1e-10)
                    tr_ewmas = np.concatenate([
                        causal_ewma_predvar(bt["x"][fi], bt["y"][fi], Wm, s2_tr, Sm, mode="yaw")
                        for fi in range(len(bt["x"]))
                    ])
                    th_tr = float(np.quantile(tr_ewmas, 0.995) * 1.5)

                    norm_scs = [causal_ewma_predvar(x, y, Wm, s2_tr, Sm, mode="yaw") for (x, y, _) in eval_data[dev]["normal"]]
                    fa_tr = sum(e4a.first_confirmed_idx(sc, th_tr, 0) is not None for sc in norm_scs)
                    norm_pks = np.array([float(np.max(np.minimum.reduce([sc[:-2], sc[1:-1], sc[2:]]))) for sc in norm_scs])
                    th5 = float(np.quantile(norm_pks, 0.95))

                    t2s_list, auc_list = [], []
                    for fs in ["motor1_loe15", "yawpair_loe10", "yaw_bias006"]:
                        fpks, t2s = [], 0
                        for (x, y, _) in eval_data[dev][fs]:
                            sc = causal_ewma_predvar(x, y, Wm, s2_tr, Sm, mode="yaw")
                            fpks.append(float(np.max(np.minimum.reduce([sc[onset:-2], sc[onset+1:-1], sc[onset+2:]]))))
                            pre = e4a.first_confirmed_idx(sc[:onset], th5, 0)
                            post = e4a.first_confirmed_idx(sc, th5, onset)
                            if pre is None and post is not None and (post - onset) * 0.02 <= 2.0 + 1e-9:
                                t2s += 1
                        t2s_list.append(100.0 * t2s / len(fpks))
                        auc_list.append(roc_auc_score(np.r_[np.zeros(len(norm_pks)), np.ones(len(fpks))], np.r_[norm_pks, fpks]))
                    rows.append((dose, mname, 100.0 * fa_tr / len(norm_scs), np.mean(t2s_list), np.mean(auc_list)))

    df = pd.DataFrame(rows, columns=["dose", "method", "far_tr", "t2s_far5", "auroc"])
    print("\n=== YAW RESIDUAL: Predictive-Variance Normalization Check ===")
    print(df.groupby(["method", "dose"]).mean().unstack("dose").round(2).to_string())


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
