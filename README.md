# IV-A-FedSysID: Anisotropic Federated System Identification & Unsupervised UAV Fault Diagnosis

[![Math Property & Monte Carlo Tests](https://github.com/C1pt0-M/UAV-Distributed-Diagnosis/actions/workflows/math-tests.yml/badge.svg)](https://github.com/C1pt0-M/UAV-Distributed-Diagnosis/actions/workflows/math-tests.yml)

**Frozen Core Baseline**: `IV-A-FedSysID v0.3.4` (Git tag `v0.3.4-core-freeze`)  
A statistically grounded **Instrumental-Variable Anisotropic Federated System Identification** and **Causal Online Fault Diagnosis** framework for heterogeneous UAV fleets operating under directional excitation deficits, closed-loop measurement noise, and Byzantine/faulty donors — **without fault-labeled training samples**.

---

## Repository Structure

```text
UAV-Distributed-Diagnosis/
├── anisotropic_fedsysid_pilot_v1/     # Frozen v0.3.4 core library, proofs, benchmarks & figures
│   ├── iv_afedsysid.py                #   Frozen core algorithm library (v0.3.4)
│   ├── test_math_properties.py        #   16/16 automated math & Monte Carlo CI tests
│   ├── exp10_phase2_unified_ablation_and_overhead.py  # Unified Phase 2 ablation + overhead + exports
│   ├── plot_phase2_figures.py         #   Generates Elsevier double-column Figs. 2–5
│   ├── exp1_numerical.py / exp6c / exp8_neurobem / exp9_alfa / ...  # Verified benchmarks
│   ├── figures/                       #   Publication Figs. 1–5 (editable .drawio + PDF/SVG/PNG)
│   ├── phase2_results/                #   Frozen Phase 2 JSON logs (ablations, 95% CIs, overhead)
│   ├── 核心定理严格证明_v3.md          #   Complete rigorous proofs (L1–L4, Theorems 1–5)
│   ├── 论文写作总纲与投稿选刊方案.md   #   Paper outline & target journal strategy (CEP / ISA / JFI / MST / JINT)
│   ├── Phase1_版本冻结与数据防泄漏审计报告.md  # Leakage audit & real-data split verification
│   └── Phase2_统一消融与开销报告.md    #   Unified ablation tables & measured latency/payload report
├── federated_sysid_pilot_v7/          # Locked synthetic multi-UAV factorial benchmark (448 groups)
├── datasets/                          # Real-flight dataset downloader (ETH NeuroBEM & CMU ALFA)
├── paper/                             # Manuscript workspace & official journal LaTeX templates
│   ├── templates/                     #   Elsevier (elsarticle / CAS), IOP (iopart), Springer (sn-jnl)
│   └── draft_cep/                     #   Control Engineering Practice LaTeX starter (main.tex)
├── 参考论文/                          # Reference literature
└── .github/workflows/math-tests.yml   # GitHub Actions CI (16/16 math tests on every push)
```

---

## Quick Reproduction

```bash
# 1. Run all 16 automated math & Monte Carlo unit tests (same as GitHub Actions CI)
python anisotropic_fedsysid_pilot_v1/test_math_properties.py

# 2. Run frozen v0.3.4 zero-regression check on locked v7 (448 groups, 0/448 negative transfer)
python anisotropic_fedsysid_pilot_v1/exp6c_v02_v7_check.py

# 3. Run Phase 2 unified ablation, 95% CIs, measured overhead & figure data export
python anisotropic_fedsysid_pilot_v1/exp10_phase2_unified_ablation_and_overhead.py --part all

# 4. Regenerate Elsevier publication Figs. 2–5 from frozen phase2_results/*.json
python anisotropic_fedsysid_pilot_v1/plot_phase2_figures.py
```

For full experimental tables, real-flight dataset setup (`ETH NeuroBEM` & `CMU ALFA`), and theoretical evidence boundaries, see [`anisotropic_fedsysid_pilot_v1/README.md`](anisotropic_fedsysid_pilot_v1/README.md).
