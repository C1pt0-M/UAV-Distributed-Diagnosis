"""
Read-only Verification for Audit P1 (d0 noise-floor vs donor precision dominance
with exact pre-gating E & W_b matching `robust_consensus_gate()`)
and P4 (host 1-thread microbenchmark using ACTUAL fused W_fused + Sigma_wfleet
+ th_tr comparison + 3-frame confirmation state machine on real v7 data).

Does NOT modify frozen `iv_afedsysid.py` (v0.3.4-core-freeze).

Usage:
  python anisotropic_fedsysid_pilot_v1/diag_p1_p4_verify.py
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

PILOT_DIR = Path(__file__).resolve().parent
ROOT = PILOT_DIR.parent
V7_DIR = ROOT / "federated_sysid_pilot_v7"
V7_RES = V7_DIR / "results"
OUT_PATH = PILOT_DIR / "phase2_results" / "p1_p4_diag.json"

sys.path.insert(0, str(V7_DIR))
sys.path.insert(0, str(PILOT_DIR))

from arx import design, RIDGE  # noqa: E402
from config import BASE  # noqa: E402
import iv_afedsysid as iv  # noqa: E402
import exp10_phase2_unified_ablation_and_overhead as e10  # noqa: E402


def main():
    f = pd.read_csv(V7_RES / "flights.csv")
    tr = np.load(V7_RES / "train.npy", mmap_mode="r")
    cases = pd.read_csv(V7_RES / "cases.csv").query("split=='test' and target in @BASE and rep==0 and dose==0")

    blks = {}
    for k, g in f.query("split=='train' and device in @BASE and rep==0 and dose in [0, 100]").groupby(
        ["device", "role", "rep", "dose"]
    ):
        x, y = design(tr[g.row.to_numpy()])
        blks[k] = e10.build_v034_block(
            [x[i] for i in range(len(x))], [y[i] for i in range(len(y))],
            e10.P_DIAG_36, need_iv=(k[1] == "local"),
        )

    ratios_sum, wb_yaw_list, wb_roll_list, e_subspace_list, min_gates = [], [], [], [], []
    W_fus = np.zeros((36, 3))
    S_wf = np.zeros((3, 36, 36))
    X_ref, Y_ref, s2_tr = None, None, None

    with threadpool_limits(1):
        for (tgt, rep, dose), g in cases.groupby(["target", "rep", "dose"]):
            bt = blks[(tgt, "local", rep, dose)]
            dblks = [blks[(r.donor, r.relation, rep, 100 if r.relation == "rich" else 0)] for r in g.itertuples()]
            At_f, bt_f, st_f = bt["iv_full"]

            a = 2  # Yaw axis
            At = bt["Aj_h"][a]
            bt_v = bt["bj_h"][a]
            l0 = (bt["n"] * RIDGE / bt["s2_hac"][a]) * e10.P_DIAG_36
            items = [
                dict(
                    Aj=b["Aj_h"][a], bj=b["bj_h"][a],
                    delta_diag=iv.fit_iv_eb_blocks(At_f[a], bt_f[a], st_f[a], b["Sig_h"][a], b["th_h"][a],
                                                   e10.UAV_BLOCKS_2GRP, e10.P_DIAG_36)[0],
                    th=b["th_h"][a],
                )
                for b in dblks
            ]

            # Exact Stage-1 capping + IV-EB post-EB precisions (matches iv_afedsysid.py L724-L732)
            M_cnt = len(items)
            traces = np.array([max(0.0, float(np.trace(it["Aj"]))) for it in items], dtype=np.float64)
            med_tr = float(np.median(traces)) if M_cnt >= 3 else 0.0
            post_eb_items = []
            for j, it in enumerate(items):
                alpha = min(1.0, (1.35 * med_tr) / max(traces[j], 1e-12)) if (M_cnt >= 3 and med_tr > 1e-12) else 1.0
                Om, rhs = iv.donor_precision_rhs(alpha * it["Aj"], alpha * it["bj"], it["delta_diag"])
                post_eb_items.append(dict(Aj=Om, bj=rhs, delta_diag=np.zeros(At.shape[0]), th=it.get("th", None)))

            # Exact PRE-GATING A_bar, S, E, W_b matching robust_consensus_gate() (iv_afedsysid.py L638-L650)
            lam0_safe = np.maximum(l0, 1e-10)
            A_bar_pre = np.mean([it["Aj"] for it in post_eb_items], axis=0) + np.diag(lam0_safe)
            A_bar_pre = 0.5 * (A_bar_pre + A_bar_pre.T)
            eb, Qb = np.linalg.eigh(A_bar_pre)
            eb = np.maximum(eb, 1e-12)
            S = (Qb / np.sqrt(eb)) @ Qb.T
            E = 0.5 * (S @ At @ S + (S @ At @ S).T)
            ee, Qe = np.linalg.eigh(E)
            ee = np.maximum(ee, 0.0)
            W_b = (Qe / (1.0 + 20.0 * ee)) @ Qe.T
            W_b = 0.5 * (W_b + W_b.T)

            # Actual Stage-2 gates and post-gating total fused donor precision
            _, gates = iv.robust_consensus_gate(post_eb_items, At, l0, cap_mult=1e9)
            min_gates.append(float(np.min(gates)))
            Om_sum_post = sum(gates[j] * post_eb_items[j]["Aj"] for j in range(M_cnt))
            Om_sum_post = 0.5 * (Om_sum_post + Om_sum_post.T)

            # Cross-check against anisotropic_federated_fusion output
            _, Sig_p, _ = iv.anisotropic_federated_fusion(At, bt_v, l0, items, "robust_sum")
            P_tot = np.linalg.inv(Sig_p)
            Om_check = 0.5 * ((P_tot - At - np.diag(l0)) + (P_tot - At - np.diag(l0)).T)
            assert np.allclose(Om_sum_post[1:, 1:], Om_check[1:, 1:], rtol=1e-6, atol=1e-6)

            # Inspect yaw-state (positive gyro noise floor under Thm. 2) vs excited roll-state dominance
            yaw_state = [3, 6, 9, 12, 15]
            roll_state = [1, 4, 7, 10, 13]
            at_yaw_tr = float(np.trace(At[np.ix_(yaw_state, yaw_state)]))
            om_yaw_tr = float(np.trace(Om_sum_post[np.ix_(yaw_state, yaw_state)]))
            at_roll_tr = float(np.trace(At[np.ix_(roll_state, roll_state)]))
            om_roll_tr = float(np.trace(Om_sum_post[np.ix_(roll_state, roll_state)]))
            ratios_sum.append((at_yaw_tr, om_yaw_tr, om_yaw_tr / max(at_yaw_tr, 1e-12),
                               at_roll_tr, om_roll_tr, om_roll_tr / max(at_roll_tr, 1e-12)))

            e_yaw = float(np.mean(np.diag(E)[yaw_state]))
            e_roll = float(np.mean(np.diag(E)[roll_state]))
            e_peak = float(np.max(ee))
            e_subspace_list.append((e_yaw, e_roll, e_peak))
            wb_yaw_list.append(float(np.mean(np.diag(W_b)[yaw_state])))
            wb_roll_list.append(float(np.mean(np.diag(W_b)[roll_state])))

            if tgt == "T1":
                for ax in range(3):
                    it_a = [
                        dict(
                            Aj=b["Aj_h"][ax], bj=b["bj_h"][ax],
                            delta_diag=iv.fit_iv_eb_blocks(At_f[ax], bt_f[ax], st_f[ax], b["Sig_h"][ax], b["th_h"][ax],
                                                           e10.UAV_BLOCKS_2GRP, e10.P_DIAG_36)[0],
                            th=b["th_h"][ax],
                        )
                        for b in dblks
                    ]
                    W_fus[:, ax], _, S_wf[ax] = iv.anisotropic_federated_fusion(
                        bt["Aj_h"][ax], bt["bj_h"][ax], (bt["n"] * RIDGE / bt["s2_hac"][ax]) * e10.P_DIAG_36,
                        it_a, "robust_sum",
                    )
                X_ref = np.vstack(bt["x_list"])
                Y_ref = np.vstack(bt["y_list"])
                s2_tr = np.mean((Y_ref - X_ref @ W_fus) ** 2, axis=0).clip(1e-10)

        # P4 host single-frame microbenchmark using ACTUAL fused W_fus + Sigma_wfleet + th_tr + 3-frame confirmation
        tr_ew = iv.causal_ewma_residual_score(X_ref, Y_ref, W_fus, s2_tr, S_wf, beta=0.20, mode="3axis")
        th_tr = float(np.quantile(tr_ew, 0.995) * 1.5)
        beta = 0.20
        ew = 0.0
        consec = 0
        alarms = 0
        step_us = []
        for i in range(2000):
            xi = X_ref[i % len(X_ref)]
            yi = Y_ref[i % len(Y_ref)]
            t0 = time.perf_counter()
            r = yi - xi @ W_fus
            epist = np.einsum("i,aij,j->a", xi, S_wf, xi)
            z2 = (r * r) / (s2_tr + np.maximum(epist, 0.0))
            ew = beta * float(np.mean(z2)) + (1.0 - beta) * ew
            consec = (consec + 1) if (ew > th_tr) else 0
            if consec >= 3:
                alarms += 1
            step_us.append((time.perf_counter() - t0) * 1e6)

    out = dict(
        env=dict(
            os=f"{platform.system()} {platform.release()}",
            arch=platform.machine(),
            python=platform.python_version(),
            numpy=np.__version__,
            threads=1,
            note="Single-thread host microbenchmark; not embedded flight-controller hardware timing.",
        ),
        p1_d0_yaw_state_vs_donor=dict(
            E_definition="Exact pre-gating E = S A_t S matching robust_consensus_gate() on post_eb_items (before Stage-2 gating g_j)",
            min_stage2_gate_across_targets=round(float(np.min(min_gates)), 6),
            at_yaw_tr_med=round(float(np.median([x[0] for x in ratios_sum])), 1),
            om_sum_post_yaw_tr_med=round(float(np.median([x[1] for x in ratios_sum])), 1),
            om_over_at_yaw_med=round(float(np.median([x[2] for x in ratios_sum])), 1),
            om_over_at_roll_med=round(float(np.median([x[5] for x in ratios_sum])), 2),
            E_pre_gate_yaw_diag_med=round(float(np.median([x[0] for x in e_subspace_list])), 4),
            E_pre_gate_roll_diag_med=round(float(np.median([x[1] for x in e_subspace_list])), 4),
            E_pre_gate_max_eig_med=round(float(np.median([x[2] for x in e_subspace_list])), 4),
            Wb_pre_gate_yaw_diag_med=round(float(np.median(wb_yaw_list)), 4),
            Wb_pre_gate_roll_diag_med=round(float(np.median(wb_roll_list)), 4),
        ),
        p4_fused_wfleet_host_kernel_us=dict(
            med=round(float(np.median(step_us)), 2),
            p95=round(float(np.quantile(step_us, 0.95)), 2),
            th_tr=round(th_tr, 4),
            n_steps=2000,
        ),
    )
    with open(OUT_PATH, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)
    print(json.dumps(out, indent=2))
    print(f"\n[P1/P4 Diagnostic saved to {OUT_PATH}]")


if __name__ == "__main__":
    main()
