# IV-A-FedSysID (`v0.2`): 各向异性联邦动力学辨识与无监督残差故障诊断

本目录包含面向异构多无人机（及跨构型固定翼）机队的 **工具变量消偏 · 块各向异性经验贝叶斯联邦系统辨识与在线因果残差故障诊断**（`IV-A-FedSysID v0.2`）的完整理论证明、核心算法库与 9 组阶梯式验证实验。

---

## 核心文档与数学理论

1. **[核心定理严格证明_v2.md](核心定理严格证明_v2.md)**（⭐ 主理论文档，含人话线代笔记）
   - **引理 L1–L4**：Loewner 偏序反转、广义同时对角化（GEVD）、奇异安全 Woodbury 精度恒等式、矩阵并联和（调和精度矩阵）
   - **定理 1**：方向性负迁移精确充要条件 + 统一各向异性矩阵精度融合 $\Omega_j = (I_d + A_j\Delta_j)^{-1}A_j$（一式统一 FedAvg / Xin 2023 WLS / Ping 2025 MTI / FedProx）与严格支配标量加权证明
   - **定理 2**：闭环测量噪声下的 EIV 幻影偏差定理（严格解释 0% 激励下同机型也会被常规方法误判异构）
   - **定理 3**：自适应滞后-$L$ 工具变量（IV）白化压缩系统的全激励消偏与一致性
   - **定理 4**：盲区抽屉原理调和 Wald 共识的 `<50%` 抗合谋拜占庭证明（堵死定理 3 在 0% 激励下的毒供体盲区）
   - **定理 5**：插件估计器的有限样本二阶超额风险界 $\mathcal{O}(\|E_j\|^2)$
   - **命题 6**：精度加权机队不确定度（`W-FleetUnc`）与低误报状态相关残差归一化
2. **[核心定理严格证明_v1.md](核心定理严格证明_v1.md)**（初版定理 1–3 草稿存档）
3. **[研究立项方案与定理蓝图.md](研究立项方案与定理蓝图.md)**（研究总纲、文献对照与实验规划）

---

## 核心代码库与仿真环境

- **[iv_afedsysid.py](iv_afedsysid.py)**：统一核心库（`v0.1` 与 `v0.2` 全量实现）
  - `select_adaptive_iv_lag` / `build_iv_compressed_adaptive`：Bartlett-ACF 自适应滞后 IV + 匹配 Newey-West HAC
  - `iv_eb_nll_and_grad` / `fit_iv_eb_blocks`：解析梯度 2-Group（状态 $A$ vs 输入 $B$）经验贝叶斯
  - `robust_consensus_gate` / `anisotropic_federated_fusion`：两阶段迹封顶 + 盲区抽屉原理调和 Wald 共识门控 + 精度求和 + `W-FleetUnc`
  - `causal_ewma_residual_score` / `causal_robust_ewma_score`：严格因果在线预测方差归一化残差检测器
- **[plant_fault.cpp](plant_fault.cpp)** / **[plant_stress.cpp](plant_stress.cpp)**：基于 RflySim `Exp1_MinModelTemp` 的物理故障注入与全参数异构 / 闭环有色噪声 / 阵风湍流仿真接口

---

## 实验台账与已验证关键数字

| 实验脚本 | 验证场景 | 核心发现 / 关键指标 |
| :--- | :--- | :--- |
| [exp1_numerical.py](exp1_numerical.py) | 12 维耦合 3 块数值基准（60 trials，严格对照 FedAvg / FedProx / Xin WLS / Ping IF-MTI） | 方向性负迁移陷阱中 `Block-EB` RMSE `0.00217`（3.3% 负迁移），比 Local / Ping / Xin 好 **4 倍**、比 FedAvg 好 **28 倍** |
| [exp2_uav_v7.py](exp2_uav_v7.py) / [exp3_iv_afedsysid_v7.py](exp3_iv_afedsysid_v7.py) | 锁定 `v7` 基准（`T1–T4` Base/Alt，448 组，0%–100% 激励） | 零标签 `IV-A-Fed` 实现 Base `+15.48m (0.0% Neg)` / Alt `+16.18m (0.4% Neg)`，全面反超有监督 `v4` (`19.6%/25.9% Neg`) |
| [exp4a_rflysim_fault_loop.py](exp4a_rflysim_fault_loop.py) / [exp4a_predvar_check.py](exp4a_predvar_check.py) / [exp5_unified_validation.py](exp5_unified_validation.py) / [exp5b_2group_fault_check.py](exp5b_2group_fault_check.py) | RflySim 物理故障闭环（0 故障训练样本，600 条未见 10s 轨迹，3 类物理故障） | `IV-2Group + W-FleetUnc` 偏航 `92.0% T2s / 0.996 AUC / 0.22s`（`d0` 误报 `31.6% → 8.8%`）；`2GrpSum` 三轴 `75.7% T2s / 0.960 AUC` 反超单机 Oracle (`70.8%`) |
| [exp6_stress_tests.py](exp6_stress_tests.py) / [exp6b_v02_stress_retest.py](exp6b_v02_stress_retest.py) / [exp6c_v02_v7_check.py](exp6c_v02_v7_check.py) | 4 项极限压测（16 机全参异构 + 双轴零激励、40% 拜占庭虚报攻击、闭环有色噪声 $\rho \in [0, 0.95]$、6±3m/s 强阵风 + 2.5x 非线性）+ `v7` 448 组零回退 | `v0.2` 全面修复 `v0.1` 软肋：16 机双轴缺激励全场第一 (`+55.27m`, 故障检出 `76.7% / 0.949 AUC`)；0% 激励 40% 拜占庭 RMSE 从 `0.0326` 救回 `0.0208`（192 组 `0.0%` 负迁移）；有色噪声 $\rho=0.85$ 从 `-0.41m` 救回 `+50.56m (0% Neg)`；强阵风 3 轴误报 `100% → 21.7%`（AUC `0.466 → 0.810`）；`v7` 448 组 `0/448` 负迁移 |
| [exp4b_rflymad_fault_check.py](exp4b_rflymad_fault_check.py) / [exp7_rflymad_real_probe.py](exp7_rflymad_real_probe.py) | RflyMAD `SIL→HIL` 与 `Real` 465 条日志诚实摸底 | 查明 RflyMAD Real 正常飞行中段自带 `5.8–10.4 rad/s`（高达 `594°/s`）俯仰振动毛刺，连全量真机 Oracle 故障检测也仅 `0.465–0.609` AUC，决定不为其打特供补丁 |
| [exp8_neurobem_real_v02.py](exp8_neurobem_real_v02.py) | **ETH `NeuroBEM` 真实四旋翼**（95 实飞批次、74.9 分钟，原装 `v0.2` 一行未改） | `H=5 (100ms)` 自动探测真机有色自相关（`L=7~11`）；+3 拜占庭供体下原装 `v0.2` 偏航 `0.1364 (0% Neg)` 碾压 `FedAvg` (`0.1884, 42% Neg`) 与 `FedProx` (`0.1593, 25% Neg`) |
| [exp9_alfa_real_v02.py](exp9_alfa_real_v02.py) | **CMU `ALFA` 真实户外固定翼故障**（46 条实飞、5 个飞行日、36 次真实空中故障，原装 `v0.2` 跨构型零修改迁移） | 跨日辨识含拜占庭供体全场第一 (`0.6578`)；零故障样本 36 次真实故障检测达 **`0.877–0.892` AUROC**（方向舵 `1.00`、升降舵 `1.00`、发动机熄火 `0.90–0.92`），中位延迟 **`0.75s`**（比 `FedAvg 6.70s` 快 **9 倍**） |

---

## 复现外部真实数据集

见根目录脚本 [../datasets/download_real_datasets.py](../datasets/download_real_datasets.py)（大型实飞压缩包已加入 `.gitignore`，不入仓库）：
- **ETH `NeuroBEM`**：`python datasets/download_real_datasets.py neurobem`（657 MB）
- **CMU `ALFA`**：浏览器访问 [CMU KiltHub (DOI: 10.1184/R1/12707963)](https://kilthub.cmu.edu/articles/dataset/ALFA_A_Dataset_for_UAV_Fault_and_Anomaly_Detection/12707963) 下载 `processed.zip`（259 MB）解压至 `datasets/alfa/processed/`。
