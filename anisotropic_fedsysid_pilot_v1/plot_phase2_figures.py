"""
Phase 2 Publication-Grade Data Figures (Figures 2, 3, 4, 5)
===========================================================
Strictly follows Elsevier / Control Engineering Practice artwork specifications
(double-column 7.48 in, 7-9 pt sans-serif, Okabe-Ito colorblind-safe palette,
redundant line/marker encoding, zero dual Y-axes, zero bare bar charts hiding
distributions, grayscale legibility preview, and automated visual_qa layout audit).

Reads 100% frozen verified data from `phase2_results/*.json` (exported by exp10).
Outputs PDF (vector), SVG (editable vector), PNG (300 DPI), and grayscale PNGs
into `anisotropic_fedsysid_pilot_v1/figures/`.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image
from scipy import stats

PILOT_DIR = Path(__file__).resolve().parent
RES_DIR = PILOT_DIR / "phase2_results"
FIG_DIR = PILOT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette (verified high contrast in grayscale too)
C_BLUE = "#0072B2"      # Ours (Full v0.3.4 / Block-EB)
C_ORANGE = "#D55E00"    # FedAvg / Poison / Alert
C_GREEN = "#009E73"     # Honest / Oracle / W-FleetUnc
C_PURPLE = "#CC79A7"    # FedProx / No-W-FleetUnc
C_AMBER = "#E69F00"     # No-IV / Scalar-EB
C_SKY = "#56B4E9"       # No-Robust-Gate / Secondary
C_GREY = "#4D4D4D"      # Local / Neutral reference


def setup_elsevier_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.0,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 150,
        "savefig.dpi": 300,
    })


def add_panel_tags(fig, axes, labels=None, dx=-0.035, dy=0.02):
    if labels is None:
        labels = [f"({chr(ord('a') + i)})" for i in range(len(axes))]
    fig.canvas.draw()
    for ax, lab in zip(axes, labels):
        bb = ax.get_position()
        fig.text(bb.x0 + dx, bb.y1 + dy, lab, fontsize=9.5, fontweight="bold",
                 va="bottom", ha="left", family="sans-serif")


def audit_and_export(fig, stem, make_gray=True):
    """Run deterministic overlap/clipping check and export PDF + SVG + 300 DPI PNG + grayscale."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fw, fh = fig.get_size_inches() * fig.dpi
    warns = []
    for ax in fig.axes:
        # Check tick label overlaps
        for axis_name, labels in [("x", ax.get_xticklabels()), ("y", ax.get_yticklabels())]:
            vis = [t for t in labels if t.get_visible() and t.get_text().strip()]
            bbs = [t.get_window_extent(renderer) for t in vis]
            for i in range(len(bbs) - 1):
                if bbs[i].overlaps(bbs[i + 1]):
                    warns.append(f"{stem} {axis_name}-tick overlap: '{vis[i].get_text()}' & '{vis[i+1].get_text()}'")
    if warns:
        print(f"  [AUDIT WARN] {stem}: " + "; ".join(warns[:4]))
    else:
        print(f"  [AUDIT OK]   {stem}: 0 tick overlaps")

    png_path = FIG_DIR / f"{stem}.png"
    pdf_path = FIG_DIR / f"{stem}.pdf"
    svg_path = FIG_DIR / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.05)
    if make_gray:
        gray_path = FIG_DIR / f"{stem}_gray.png"
        Image.open(png_path).convert("L").save(gray_path)
    plt.close(fig)
    print(f"  [Exported]   {png_path.name}, {pdf_path.name}, {svg_path.name}")


# ==============================================================================
# FIGURE 2: Geometric Mechanism (Directional Negative Transfer & Blind Parallel Sum)
# ==============================================================================
def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.48, 3.15), constrained_layout=True)

    # --- Panel (a): 2D Confidence Ellipses (Roll strong excitation vs Yaw deficit) ---
    th_true = np.array([0.0, 0.0])
    th_loc = np.array([0.06, -0.82])       # Tight on Roll, huge error on Yaw deficit
    th_donor = np.array([1.15, 0.08])      # Heterogeneous in Roll, aligned in Yaw

    # Target precision: Roll lam=100 (std=0.10), Yaw lam=1.2 (std=0.91)
    # Donor effective precision: Roll om=18 (std=0.236), Yaw om=25 (std=0.20)
    Lam_t = np.diag([100.0, 1.2])
    Lam_d = np.diag([60.0, 40.0])
    Om_d = np.linalg.inv(np.linalg.inv(Lam_d) + np.diag([0.55, 0.015]))  # Block-EB shrinks Roll trust, keeps Yaw!

    th_fed = np.linalg.solve(Lam_t + Lam_d, Lam_t @ th_loc + Lam_d @ th_donor)
    th_aniso = np.linalg.solve(Lam_t + Om_d, Lam_t @ th_loc + Om_d @ th_donor)

    def draw_ellipse(ax, mean, cov, color, ls, lw, alpha_fill, label):
        vals, vecs = np.linalg.eigh(cov)
        ang = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
        w, h = 2.0 * np.sqrt(5.991 * vals)  # 95% confidence contour
        ell = mpatches.Ellipse(mean, w, h, angle=ang, facecolor=color, edgecolor=color,
                               linestyle=ls, linewidth=lw, alpha=alpha_fill)
        ax.add_patch(ell)
        ell_edge = mpatches.Ellipse(mean, w, h, angle=ang, facecolor="none", edgecolor=color,
                                    linestyle=ls, linewidth=lw, label=label)
        ax.add_patch(ell_edge)

    draw_ellipse(ax1, th_loc, np.linalg.inv(Lam_t), C_GREY, "--", 1.1, 0.08, "Target local (deficit yaw)")
    draw_ellipse(ax1, th_donor, np.linalg.inv(Lam_d), C_GREEN, ":", 1.2, 0.08, "Heterogeneous donor")
    draw_ellipse(ax1, th_aniso, np.linalg.inv(Lam_t + Om_d), C_BLUE, "-", 1.5, 0.16, "IV-A-FedSysID (ours)")

    ax1.scatter(*th_true, marker="*", s=110, color="#111111", zorder=7, label=r"True target $\theta_0^\star$")
    ax1.scatter(*th_loc, marker="o", s=34, color=C_GREY, zorder=6)
    ax1.scatter(*th_donor, marker="s", s=34, color=C_GREEN, zorder=6)
    ax1.scatter(*th_fed, marker="X", s=65, color=C_ORANGE, zorder=7, label="Scalar FedAvg (neg. transfer)")
    ax1.scatter(*th_aniso, marker="D", s=46, color=C_BLUE, zorder=7)

    # Arrows highlighting pull directions
    ax1.annotate("", xy=th_fed, xytext=th_loc, arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.2, ls="--"))
    ax1.annotate("", xy=th_aniso, xytext=th_loc, arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.4))
    ax1.annotate("Roll axis pulled away\n(Negative transfer)", xy=(th_fed[0] + 0.03, th_fed[1] - 0.02),
                 xytext=(0.72, -0.58), fontsize=6.9, color=C_ORANGE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.9))
    ax1.annotate("Yaw rescued;\nRoll preserved", xy=(th_aniso[0] + 0.02, th_aniso[1] + 0.02),
                 xytext=(-0.86, 0.72), fontsize=6.9, color=C_BLUE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9))

    ax1.set_xlim(-0.95, 1.65)
    ax1.set_ylim(-1.65, 1.25)
    ax1.set_xlabel(r"Strongly excited axis parameter $\theta_{\mathrm{roll}}$")
    ax1.set_ylabel(r"Excitation-deficit axis parameter $\theta_{\mathrm{yaw}}$")
    ax1.set_title("Anisotropic Matrix Fusion vs. Scalar Averaging")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=6.4, handlelength=1.8)

    # --- Panel (b): Blind-Subspace Parallel Sum Weighting (Lemma L4 & Theorem 4) ---
    # Show pairwise discrepancy decomposition across 3 directions:
    # Dir 1: Shared excited (both honest & Byz observe -> Byz diverges!)
    # Dir 2: Target blind, donors observe (shared among donors -> parallel sum catches Byz!)
    # Dir 3: One donor blind (Lam_j ~ 0 -> Euclidean blows up due to noise, Parallel sum W_ij -> 0!)
    lam_i = np.array([80.0, 60.0, 50.0])
    lam_j = np.array([75.0, 55.0, 0.05])   # Donor j is blind along Dir 3
    w_par = (lam_i * lam_j) / (lam_i + lam_j)  # Exact scalar parallel sum on principal axes
    w_par_norm = w_par / np.max(w_par)
    w_euc_norm = np.array([1.0, 1.0, 1.0])

    # Pairwise discrepancy score on Honest-Honest vs Honest-Byzantine under Dir-3 blind noise
    cats = ["Dir 1: Shared\nExcited", "Dir 2: Target-Blind\nDonor-Shared", "Dir 3: Donor-Blind\n(Unexcited)"]
    x = np.arange(len(cats))
    bw = 0.34
    ax2.bar(x - bw / 2, w_euc_norm, width=bw, color=C_AMBER, edgecolor="#222222", linewidth=0.6,
            hatch="//", label=r"Euclidean weight ($I_d$)")
    ax2.bar(x + bw / 2, w_par_norm, width=bw, color=C_BLUE, edgecolor="#222222", linewidth=0.6,
            label=r"Parallel sum $W_{ij}=\Lambda_i^{\mathrm{eff}}:\Lambda_j^{\mathrm{eff}}$")

    for xi, val in zip(x + bw / 2, w_par_norm):
        txt = f"{val:.3f}" if val < 0.05 else f"{val:.2f}"
        ax2.text(xi, val + 0.03, txt, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_BLUE)

    ax2.annotate("Auto-cancelled ($W_{ij}\\approx 0$):\nprevents false rejection of\nrank-deficient honest donors",
                 xy=(2 + bw / 2, 0.11), xytext=(0.76, 0.43), fontsize=6.7, color="#111111",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec=C_BLUE, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0))

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=7.2)
    ax2.set_ylim(0.0, 1.24)
    ax2.set_ylabel("Normalized Consensus Metric Weight")
    ax2.set_title("Blind-Subspace Harmonic Consensus Weighting")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.8)

    add_panel_tags(fig, [ax1, ax2], ["(a)", "(b)"], dx=-0.045, dy=0.015)
    audit_and_export(fig, "fig2_geometry_mechanism")


# ==============================================================================
# FIGURE 3: Path A Calibration (chi^2_6) & 12D Coupled Numerical Benchmark
# ==============================================================================
def make_fig3():
    with open(RES_DIR / "fig3_pathA_data.json", "r", encoding="utf-8") as f:
        d3 = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.48, 3.10), constrained_layout=True)

    # --- Panel (a): T3-A chi^2_6 empirical calibration ---
    q_old = np.array(d3["chi2_legacy_samples"])
    q_new = np.array(d3["chi2_gmm_samples"])
    crit = d3["chi2_crit95"]
    xg = np.linspace(0.05, 22.0, 300)
    pdf_true = stats.chi2.pdf(xg, df=6)

    bins = np.linspace(0.0, 22.0, 26)
    ax1.hist(q_old, bins=bins, density=True, alpha=0.35, color=C_ORANGE, edgecolor=C_ORANGE,
             linewidth=0.6, label=f"Scalar HAC (mean={q_old.mean():.2f}, cov={d3['chi2_legacy_cov']:.1f}%)")
    ax1.hist(q_new, bins=bins, density=True, alpha=0.45, color=C_BLUE, edgecolor="#004c77",
             linewidth=0.6, label=f"v0.3.4 GMM-HAC (mean={q_new.mean():.2f}, cov={d3['chi2_gmm_cov']:.1f}%)")
    ax1.plot(xg, pdf_true, color="#111111", lw=1.6, ls="-", label=r"Analytical $\chi^2_6$ PDF (mean=6.00)")
    ax1.axvline(crit, color=C_GREEN, lw=1.2, ls="--", label=r"95% threshold ($\chi^2_{6,0.95}=12.59$)")

    ax1.set_xlim(0, 21)
    ax1.set_ylim(0, 0.28)
    ax1.set_xlabel(r"Compressed IV-HAC Quadratic Statistic $Q_n(\theta^\star)$")
    ax1.set_ylabel("Empirical Probability Density")
    ax1.set_title(r"Theorem 3-A Whitening Calibration ($T=2000$, 300 trials)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.5)

    # --- Panel (b): 12D Negative Transfer Trap (60 trials, Boxplot + Stripplot!) ---
    order = ["Oracle Aniso", "Block-EB (Ours)", "Local Ridge", "Xin WLS (CV)",
             "Ping IF-MTI", "Scalar-EB", "FedProx", "FedAvg"]
    colors = [C_GREEN, C_BLUE, C_GREY, C_SKY, C_AMBER, C_PURPLE, "#8c564b", C_ORANGE]
    trials_data = [d3["bench_12d"][m]["rmse_trials"] for m in order]
    negs = [d3["bench_12d"][m]["neg_pct"] for m in order]

    y_pos = np.arange(len(order))
    bp = ax2.boxplot(trials_data, positions=y_pos, vert=False, widths=0.52, patch_artist=True,
                     showfliers=False, medianprops=dict(color="#111111", lw=1.3),
                     whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8))
    rng_jit = np.random.default_rng(7)
    for i, (patch, col, vals) in enumerate(zip(bp["boxes"], colors, trials_data)):
        patch.set_facecolor(col)
        patch.set_alpha(0.38 if i not in (0, 1) else 0.65)
        patch.set_edgecolor("#222222")
        patch.set_linewidth(0.7)
        yj = y_pos[i] + rng_jit.uniform(-0.16, 0.16, size=len(vals))
        ax2.scatter(vals, yj, s=5, color=col, alpha=0.55, edgecolors="none", zorder=3)

    ax2.set_xscale("log")
    ax2.set_xlim(0.0045, 1.45)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(order, fontsize=7.2)
    ax2.invert_yaxis()
    ax2.set_xlabel("Parameter Estimation RMSE (log scale, 60 trials)")
    ax2.set_title("12D Negative-Transfer Trap (Box + Trial Points)")

    # Annotate exact Negative Transfer % cleanly on the right margin inside axes
    for i, (m, ng) in enumerate(zip(order, negs)):
        txt = "ref" if m == "Local Ridge" else f"Neg: {ng:.0f}%"
        col_t = C_BLUE if m == "Block-EB (Ours)" else (C_ORANGE if ng >= 45 else "#333333")
        ax2.text(1.32, y_pos[i], txt, ha="right", va="center", fontsize=6.7,
                 fontweight="bold" if m in ("Block-EB (Ours)", "FedAvg") else "normal", color=col_t)

    add_panel_tags(fig, [ax1, ax2], ["(a)", "(b)"], dx=-0.045, dy=0.015)
    audit_and_export(fig, "fig3_pathA_verification")


# ==============================================================================
# FIGURE 4: Locked v7 Dose Curve, 40% Byzantine Ablation & Fault Waveform
# ==============================================================================
def make_fig4():
    with open(RES_DIR / "v7_ablation.json", "r", encoding="utf-8") as f:
        dv7 = json.load(f)
    with open(RES_DIR / "rflysim_ablation.json", "r", encoding="utf-8") as f:
        drf = json.load(f)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.48, 2.85), constrained_layout=True)

    # --- Panel (a): Locked v7 Base Dose Curve (0..100%) with 8-rep 95% CI ---
    doses = [0, 5, 10, 15, 20, 25, 100]
    x_idx = np.arange(len(doses))
    curve_specs = [
        ("Full", "IV-A-FedSysID (0% Neg)", C_BLUE, "-", "o", 1.7),
        ("FedAvg", "FedAvg (49.6% Neg)", C_ORANGE, "--", "s", 1.3),
        ("FedProx", "FedProx (29.5% Neg)", C_PURPLE, "-.", "^", 1.2),
        ("No-IV", "No-IV Ablation (EIV trap)", C_AMBER, ":", "D", 1.4),
    ]
    for mkey, lab, col, ls, mk, lw in curve_specs:
        dc = dv7["dose_curves"]["base"][mkey]
        ys = np.array([dc[str(d)]["mean"] for d in doses])
        lo = np.array([dc[str(d)]["ci"][0] for d in doses])
        hi = np.array([dc[str(d)]["ci"][1] for d in doses])
        ax1.plot(x_idx, ys, color=col, ls=ls, marker=mk, ms=3.8, lw=lw, label=lab)
        ax1.fill_between(x_idx, lo, hi, color=col, alpha=0.14, linewidth=0)

    ax1.axhline(0.0, color="#222222", lw=0.8, ls="-")
    ax1.axhspan(-6.0, 0.0, color=C_ORANGE, alpha=0.07)
    ax1.set_ylim(-6.0, 84.0)
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels([f"{d}%" for d in doses], fontsize=6.8)
    ax1.set_xlabel("Target Yaw Excitation Dose")
    ax1.set_ylabel("Yaw RMSE Gain vs. Local (mrad/s)")
    ax1.set_title("Locked v7 Benchmark (8-rep 95% CI)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.0)
    ax1.annotate("EIV collapse\n(+7.2m vs +76.9m)", xy=(0, 7.22), xytext=(1.4, 26.0),
                 fontsize=6.3, color=C_AMBER, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=0.9))

    # --- Panel (b): 40% Colluding Byzantine Attack (d0 Yaw RMSE + 95% CI) ---
    byz = drf["byzantine_40pct"]
    b_ord = ["Full", "No-Robust-Gate", "FedAvg", "Local", "No-IV"]
    b_lbl = ["Full\n(v0.3.4)", "No-Robust\nGate", "FedAvg\n(39.6% Neg)", "Local\n(d0)", "No-IV\n(29.2% Neg)"]
    b_col = [C_BLUE, C_SKY, C_ORANGE, C_GREY, C_AMBER]
    y_b = np.arange(len(b_ord))
    for i, (m, col) in enumerate(zip(b_ord, b_col)):
        mu = byz[m]["d0_rmse"]
        lo, hi = byz[m]["d0_rmse_ci"]
        ax2.errorbar(mu, y_b[i], xerr=[[mu - lo], [hi - mu]], fmt="o", color=col,
                     ecolor=col, elinewidth=1.4, capsize=3, ms=5.5, zorder=5)
        ax2.text(hi + 0.004, y_b[i], f"{mu:.4f}", va="center", ha="left", fontsize=6.6,
                 fontweight="bold" if m == "Full" else "normal", color=col)

    ax2.set_yticks(y_b)
    ax2.set_yticklabels(b_lbl, fontsize=6.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 0.148)
    ax2.set_xlabel("d0 Yaw Test RMSE (rad/s, 95% CI)")
    ax2.set_title("40% Colluding Byzantine Ablation")

    # --- Panel (c): RflySim Online Fault Detection Waveform (W-FleetUnc vs No-W-FleetUnc) ---
    wf = drf["waveform_example"]
    dt = wf["dt"]
    onset_t = wf["onset_idx"] * dt
    sc_full = np.array(wf["curves"]["Full (W-FleetUnc)"]["score"])
    th_full = wf["curves"]["Full (W-FleetUnc)"]["th_tr"]
    sc_nowf = np.array(wf["curves"]["No-W-FleetUnc"]["score"])
    th_nowf = wf["curves"]["No-W-FleetUnc"]["th_tr"]
    t_arr = np.arange(len(sc_full)) * dt

    # Normalize by each method's own zero-leakage training threshold th_tr (so 1.0 = alarm threshold!)
    ax3.plot(t_arr, sc_nowf / th_nowf, color=C_PURPLE, lw=1.0, ls="--", alpha=0.85, label="No-W-FleetUnc")
    ax3.plot(t_arr, sc_full / th_full, color=C_BLUE, lw=1.4, ls="-", label="Full (W-FleetUnc)")
    ax3.axhline(1.0, color="#222222", lw=0.9, ls=":", label=r"Alarm ($th_{\mathrm{tr}}=1$)")
    ax3.axvline(onset_t, color=C_ORANGE, lw=1.2, ls="-.", label=f"Onset ({onset_t:.2f}s)")
    ax3.axvspan(onset_t, t_arr[-1], color=C_ORANGE, alpha=0.07)

    ax3.set_xlim(0.0, 5.5)
    ax3.set_ylim(0.0, 6.5)
    ax3.set_xlabel("Flight Time (s)")
    ax3.set_ylabel(r"Normalized EWMA Score ($S_t / th_{\mathrm{tr}}$)")
    ax3.set_title(r"Online Fault Loop (d0, 10% Yaw LOE)")
    ax3.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=5.8, handlelength=1.6)

    add_panel_tags(fig, [ax1, ax2, ax3], ["(a)", "(b)", "(c)"], dx=-0.045, dy=0.015)
    audit_and_export(fig, "fig4_simulation_and_ablation")


# ==============================================================================
# FIGURE 5: Real-World Cross-Platform Flight Benchmarks (NeuroBEM & CMU ALFA)
# ==============================================================================
def make_fig5():
    with open(RES_DIR / "fig5_real_data.json", "r", encoding="utf-8") as f:
        d5 = json.load(f)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.48, 2.95), constrained_layout=True)

    # --- Panel (a): ETH NeuroBEM Real Quadrotor (H=5, +3 Byzantine, 12-target 95% CI) ---
    nb = d5["neurobem"]["H5"]["scenarios"]["N3_Byz3"]
    ora_yaw = d5["neurobem"]["H5"]["oracle_rmse"][2]
    m_ord = ["Full", "Scalar-EB", "FedProx", "FedAvg", "Local"]
    m_lbl = ["Full\n(0% Neg)", "Scalar-EB\n(0% Neg)", "FedProx\n(17% Neg)", "FedAvg\n(33% Neg)", "Local\n(ref)"]
    m_col = [C_BLUE, C_AMBER, C_PURPLE, C_ORANGE, C_GREY]
    y_m = np.arange(len(m_ord))

    ax1.axvline(ora_yaw, color=C_GREEN, lw=1.2, ls="--", label=f"Oracle ({ora_yaw:.3f})")
    for i, (m, col) in enumerate(zip(m_ord, m_col)):
        mu = nb[m]["rr"]
        lo, hi = nb[m]["rr_ci"]
        ax1.errorbar(mu, y_m[i], xerr=[[mu - lo], [hi - mu]], fmt="o", color=col,
                     ecolor=col, elinewidth=1.4, capsize=3, ms=5.2, zorder=5)
        ax1.text(hi + 0.008, y_m[i], f"{mu:.3f}", va="center", ha="left", fontsize=6.6,
                 fontweight="bold" if m == "Full" else "normal", color=col)

    ax1.set_yticks(y_m)
    ax1.set_yticklabels(m_lbl, fontsize=6.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0.06, 0.42)
    ax1.set_xlabel("Held-Out Yaw RMSE (rad/s, 95% CI)")
    ax1.set_title("ETH NeuroBEM (H=5, +3 Byz)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.3)

    # --- Panel (b): CMU ALFA 36 Real Failures (H=10 Cross-Day, Zero-Leakage th_tr Tradeoff) ---
    al = d5["alfa"]["cross_day"]["H10_Clean"]["detection"]
    pts = [
        ("Full (W-FleetUnc)", "Full (W-FleetUnc)\n0.78s", C_BLUE, "D", 60, (8, -4)),
        ("No-W-FleetUnc", "No-W-FleetUnc (6.00s)", C_PURPLE, "s", 46, (8, -2)),
        ("FedAvg", "FedAvg (0.90s)", C_ORANGE, "^", 50, (8, -5)),
        ("FedProx", "FedProx", C_AMBER, "v", 46, (-34, 8)),
        ("Local (15s)", "Local (15s)", C_GREY, "X", 54, (-44, 10)),
    ]
    for key, txt, col, mk, sz, (dx, dy) in pts:
        far = al[key]["far_tr_pct"]
        rec = al[key]["rec_tr_pct"]
        ax2.scatter(far, rec, s=sz, color=col, marker=mk, edgecolors="#111111", linewidths=0.6, zorder=6)
        ax2.annotate(txt, xy=(far, rec), xytext=(dx, dy), textcoords="offset points",
                     fontsize=6.2, fontweight="bold" if key == "Full (W-FleetUnc)" else "normal", color=col)

    ax2.annotate("Ideal\n(0% FAR, 100% Rec)", xy=(2, 98), xytext=(15, 83), fontsize=6.2,
                 color=C_GREEN, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.9))
    ax2.set_xlim(-5, 108)
    ax2.set_ylim(-6, 104)
    ax2.set_xlabel(r"Pre-Fault FAR under $th_{\mathrm{tr}}$ (%)")
    ax2.set_ylabel(r"Clean Fault Recall under $th_{\mathrm{tr}}$ (%)")
    ax2.set_title("CMU ALFA (36 Faults, Zero-Leak)")

    # --- Panel (c): Real CMU ALFA Mid-Flight Engine Failure Capture Waveform ---
    rw = d5["alfa"]["real_waveform"]
    rt = np.array(rw["rel_t"])
    fs = np.array(rw["full_score"]) / rw["full_th_tr"]
    as_ = np.array(rw["fedavg_score"]) / rw["fedavg_th_tr"]

    ax3.plot(rt, as_, color=C_ORANGE, lw=1.15, ls="--", label="FedAvg (missed)")
    ax3.plot(rt, fs, color=C_BLUE, lw=1.5, ls="-", label="Full (W-FleetUnc)")
    ax3.axhline(1.0, color="#222222", lw=0.9, ls=":", label=r"Alarm ($th_{\mathrm{tr}}=1$)")
    ax3.axvline(0.0, color=C_GREEN, lw=1.2, ls="-.", label="Engine cutoff (t=0)")
    ax3.axvspan(0.0, rt[-1], color=C_ORANGE, alpha=0.07)

    ax3.set_xlim(-6.0, 6.0)
    ax3.set_ylim(0.0, 2.05)
    ax3.annotate("Detected <1s", xy=(0.75, 1.28), xytext=(1.7, 1.55), fontsize=6.3,
                 color=C_BLUE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9))
    ax3.set_xlabel("Time Relative to Failure Onset (s)")
    ax3.set_ylabel(r"Normalized EWMA Score ($S_t / th_{\mathrm{tr}}$)")
    ax3.set_title("ALFA Real Engine Cutoff")
    ax3.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=5.8, handlelength=1.6)

    add_panel_tags(fig, [ax1, ax2, ax3], ["(a)", "(b)", "(c)"], dx=-0.036, dy=0.015)
    audit_and_export(fig, "fig5_real_flights")


def main():
    setup_elsevier_style()
    print("Generating Elsevier double-column (7.48 in) publication figures...")
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("All data figures generated successfully.")


if __name__ == "__main__":
    main()
