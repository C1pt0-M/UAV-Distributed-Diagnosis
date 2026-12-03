"""
Exp 5B: Quick completion test of IV-2Group-EB (State A vs Input B) + W-FleetUnc
on the RflySim fault loop, PLUS an honest Stress Test:
  What happens at dose=0% when 1 of the rich donors is an EXTREME OUTLIER (wrong sign / 3x Cm)?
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
SCRATCH = Path(r"C:\Users\23119\.gemini\antigravity-cli\brain\401003b5-9a26-4e88-9bc2-c084d0d3bdfe\scratch")

sys.path.insert(0, str(V7_DIR))
sys.path.insert(0, str(PILOT_DIR))
from arx import design, P, RIDGE, OFFSET  # noqa: E402
from config import BASE  # noqa: E402
import iv_afedsysid as iv  # noqa: E402
import exp4a_rflysim_fault_loop as e4a  # noqa: E402

UAV_BLOCKS_SCALAR = [list(range(1, 36))]
UAV_BLOCKS_2GRP = [list(range(1, 16)), list(range(16, 36))]  # State A (gyro) vs Input B (ctrl)


def main():
    dll = e4a.compile_fault_dll()
    eval_data = e4a.simulate_eval_suite(dll)

    f = pd.read_csv(V7_RES / "flights.csv")
    tr = np.load(V7_RES / "train.npy", mmap_mode="r")
    cases = pd.read_csv(V7_RES / "cases.csv").query("split=='test'").copy()
    p_diag = iv.make_penalty_diag(36, unpenalized_intercept=True)

    DOSES = [0, 5, 10, 25]
    REPS = [0, 1, 2, 3]
    blocks = {}
    tr_xy = {}
    for key, g in f.query("split=='train' and device in @BASE and rep in @REPS").groupby(
        ["device", "role", "rep", "dose"]
    ):
        x, y = design(tr[g.row.to_numpy()])
        if key[1] == "local":
            tr_xy[(key[0], key[2], key[3])] = (x, y)
        xf, yf = x.reshape(-1, 36), y.reshape(-1, 3)
        n = len(xf)
        G, h = xf.T @ xf, xf.T @ yf
        W_loc = iv.solve_ridge(G, h, n, RIDGE, p_diag)
        s2_hac = iv.hac_variance_flights([y[fi] - x[fi] @ W_loc for fi in range(len(x))], L_nw=5)
        Aj_l, bj_l, Sig_l, th_l = [], [], [], []
        for a in range(3):
            Aj, bj = G / s2_hac[a], h[:, a] / s2_hac[a]
            l0 = (n * RIDGE / s2_hac[a]) * p_diag; l0[0] = 1e-10
            Sj = np.linalg.inv(Aj + np.diag(l0)); Sj = 0.5 * (Sj + Sj.T)
            Aj_l.append(Aj); bj_l.append(bj); Sig_l.append(Sj); th_l.append(Sj @ bj)
        iv_sys = iv.build_iv_compressed([x[i] for i in range(len(x))], [y[i] for i in range(len(y))], s2_hac, RIDGE, p_diag, lag=5) if key[1] == "local" else None
        blocks[key] = dict(n=n, G=G, h=h, W=W_loc, s2=s2_hac, Aj=Aj_l, bj=bj_l, Sig=Sig_l, th=th_l, iv=iv_sys)

    onset = e4a.FAULT_FRAME - 59
    rows = []
    for dose in DOSES:
        for dev in BASE:
            for rep in REPS:
                bt = blocks[(dev, "local", rep, dose)]
                x_tr, y_tr = tr_xy[(dev, rep, dose)]
                nt, s2t = bt["n"], bt["s2"]
                At_iv, bt_iv, st_iv = bt["iv"]
                sub_c = cases.query("target==@dev and rep==@rep and dose==@dose")
                dblks = [blocks[(r.donor, r.relation, rep, 100 if r.relation == "rich" else 0)] for r in sub_c.itertuples()]

                W_sc, Sig_sc_wf = np.zeros((36, 3)), np.zeros((3, 36, 36))
                W_2g, Sig_2g_wf = np.zeros((36, 3)), np.zeros((3, 36, 36))
                W_2g_sum, Sig_2g_sum_wf = np.zeros((36, 3)), np.zeros((3, 36, 36))
                for a in range(3):
                    At, bt_v = bt["Aj"][a], bt["bj"][a]
                    l0_t = (nt * RIDGE / s2t[a]) * p_diag
                    it_sc, it_2g = [], []
                    for b in dblks:
                        d_sc, _ = iv.fit_iv_eb_blocks(At_iv[a], bt_iv[a], st_iv[a], b["Sig"][a], b["th"][a], UAV_BLOCKS_SCALAR, p_diag)
                        d_2g, _ = iv.fit_iv_eb_blocks(At_iv[a], bt_iv[a], st_iv[a], b["Sig"][a], b["th"][a], UAV_BLOCKS_2GRP, p_diag)
                        it_sc.append(dict(Aj=b["Aj"][a], bj=b["bj"][a], delta_diag=d_sc))
                        it_2g.append(dict(Aj=b["Aj"][a], bj=b["bj"][a], delta_diag=d_2g))
                    W_sc[:, a], _, Sig_sc_wf[a] = iv.anisotropic_federated_fusion(At, bt_v, l0_t, it_sc, "avg")
                    W_2g[:, a], _, Sig_2g_wf[a] = iv.anisotropic_federated_fusion(At, bt_v, l0_t, it_2g, "avg")
                    W_2g_sum[:, a], _, Sig_2g_sum_wf[a] = iv.anisotropic_federated_fusion(At, bt_v, l0_t, it_2g, "sum")

                for mname, Wm, Sm in [
                    ("IV-Scalar + W-FleetUnc", W_sc, Sig_sc_wf),
                    ("IV-2Group (ConstVar)", W_2g, None),
                    ("IV-2Group + W-FleetUnc", W_2g, Sig_2g_wf),
                    ("IV-2GrpSum + W-FleetUnc", W_2g_sum, Sig_2g_sum_wf),
                ]:
                    tr_res = y_tr - np.einsum("fti,ia->fta", x_tr, Wm)
                    s2_tr = np.mean(tr_res ** 2, axis=(0, 1)).clip(1e-10)
                    for mode in ["yaw", "3axis"]:
                        tr_ew = np.concatenate([
                            iv.causal_ewma_residual_score(x_tr[fi], y_tr[fi], Wm, s2_tr, Sm, mode=mode)
                            for fi in range(len(x_tr))
                        ])
                        th_tr = float(np.quantile(tr_ew, 0.995) * 1.5)
                        norm_scs = [iv.causal_ewma_residual_score(x, y, Wm, s2_tr, Sm, mode=mode) for (x, y, _) in eval_data[dev]["normal"]]
                        fa_tr = sum(e4a.first_confirmed_idx(sc, th_tr, 0) is not None for sc in norm_scs)
                        norm_pks = np.array([float(np.max(np.minimum.reduce([sc[:-2], sc[1:-1], sc[2:]]))) for sc in norm_scs])
                        th5 = float(np.quantile(norm_pks, 0.95))

                        for fs in ["motor1_loe15", "yawpair_loe10", "yaw_bias006"]:
                            fpks, t2s_5, dels = [], 0, []
                            for (x, y, _) in eval_data[dev][fs]:
                                sc = iv.causal_ewma_residual_score(x, y, Wm, s2_tr, Sm, mode=mode)
                                fpks.append(float(np.max(np.minimum.reduce([sc[onset:-2], sc[onset + 1:-1], sc[onset + 2:]]))))
                                pre5 = e4a.first_confirmed_idx(sc[:onset], th5, 0)
                                post5 = e4a.first_confirmed_idx(sc, th5, onset)
                                if pre5 is None and post5 is not None:
                                    dl = (post5 - onset) * 0.02
                                    dels.append(dl)
                                    if dl <= 2.0 + 1e-9:
                                        t2s_5 += 1
                            auc = roc_auc_score(np.r_[np.zeros(len(norm_pks)), np.ones(len(fpks))], np.r_[norm_pks, fpks])
                            rows.append(dict(
                                dose=dose, mode=mode, method=mname, fault=fs,
                                far_tr=100.0 * fa_tr / len(norm_scs),
                                t2s_far5=100.0 * t2s_5 / len(fpks),
                                auroc=auc,
                                med_delay=float(np.median(dels)) if dels else np.nan,
                            ))

    df = pd.DataFrame(rows)
    for mode, title in [("yaw", "YAW RESIDUAL"), ("3axis", "3-AXIS RESIDUAL")]:
        print(f"\n--- {title}: IV-2Group-EB + W-FleetUnc Completion Check ---")
        sub = df[df["mode"] == mode]
        print(f"{'Method':<25} | {'d0 FAR':>6} {'d5 FAR':>6} {'d10 FAR':>7} {'d25 FAR':>7} | {'d0 T2s5':>7} {'d10 T2s5':>8} {'d25 T2s5':>8} | {'ALL T2s5':>8} {'AUC':>5} {'Delay':>5}")
        print("-" * 114)
        for m in ["IV-Scalar + W-FleetUnc", "IV-2Group (ConstVar)", "IV-2Group + W-FleetUnc", "IV-2GrpSum + W-FleetUnc"]:
            sm = sub[sub["method"] == m]
            print(
                f"{m:<25} | {sm[sm.dose==0].far_tr.mean():5.1f}% {sm[sm.dose==5].far_tr.mean():5.1f}% "
                f"{sm[sm.dose==10].far_tr.mean():6.1f}% {sm[sm.dose==25].far_tr.mean():6.1f}% | "
                f"{sm[sm.dose==0].t2s_far5.mean():6.1f}% {sm[sm.dose==10].t2s_far5.mean():7.1f}% "
                f"{sm[sm.dose==25].t2s_far5.mean():7.1f}% | {sm.t2s_far5.mean():7.1f}% {sm.auroc.mean():.3f} {sm.med_delay.mean():5.2f}s"
            )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
