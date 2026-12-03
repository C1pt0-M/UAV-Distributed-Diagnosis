# IV-A-FedSysID (`v0.3`): 各向异性联邦动力学辨识与无监督残差故障诊断

本目录包含面向异构多无人机（及跨构型固定翼）机队的 **工具变量消偏 · 块各向异性经验贝叶斯联邦系统辨识与在线因果残差故障诊断**（`IV-A-FedSysID v0.3`）的完整理论证明、核心算法库、数学属性自动化测试与 9 组阶梯式验证实验。

---

## 核心文档与数学理论

1. **[核心定理严格证明_v3.md](核心定理严格证明_v3.md)**（⭐ 主理论文档 · 审稿级严谨版 · 与 `v0.3` 代码 100% 严格对齐）
   - **预备引理 L1–L4**：Loewner 偏序反转、广义同时对角化（GEVD）、奇异安全 Woodbury 精度恒等式、基于 `eigh(A+B)` 的**精确对称半正定矩阵并联和** $H(A,B) = Q_+\Lambda_+^{1/2}M(I_r-M)\Lambda_+^{1/2}Q_+^\top$
   - **第一层（核心严格数学定理）**：
     - **定理 1**：方向性负迁移充要条件 + 层次高斯 / LMMSE 下统一各向异性矩阵精度融合 $\Omega_j = (I_d + A_j\Delta_j)^{-1}A_j$ 的最优性、同先验无负迁移与严格支配标量 WLS 充要条件
     - **定理 2**：闭环测量噪声下的 EIV 幻影偏差定理（拆解 OLS 噪声抵消极限与对朴素 EB 的影响）
     - **定理 3（`v0.3` 重建）**：**IV 矩过程 $d\times d$ 矩阵 Newey-West HAC（GMM Sandwich）** 白化压缩系统的 $H_0$ 精确 $\chi^2_d$ / 随机受控标定、$H_1$ 一致识别与 AR(1) 无限记忆噪声显式指数衰减偏差界 $\mathcal{O}(|\rho|^{L_{\text{iv}}-L_x+1})$
     - **定理 5**：奇异安全插件扰动恒等式与条件二阶超额风险界 $\mathcal{O}(\|E_j\|^2)$（不宣称未证的无条件 $\mathcal{O}_p(n_t^{-1})$ 速率）
   - **第二层（条件式拜占庭定理与反例边界）**：
     - **定理 4 & Remark 4.1**：活跃集诚实多数前提下**共同可观测子空间**上的 `<50%` 抗合谋拜占庭抑制定理 + **3 维必要性反例**（刻画不可观测子空间的信息论极限）
   - **第三层（算法构造与独立实证校准模块）**：
     - **模块 A1–A3**：Bartlett-ACF 自适应滞后选择器、精度加权机队分歧不确定度 `W-FleetUnc`（诚实定位为经验不确定度估计器）、高阵风优雅降级可选 GLRT 开关
2. **[test_math_properties.py](test_math_properties.py)**（6 项数学属性自动化单测，6/6 全通过）：秩亏 Woodbury、精确对称 PSD 矩阵并联和（消除旧有限 $\epsilon$ 的 `5.43e-2` 非对称）、定理 4 三维反例与可观测剔除、定理 5 扰动恒等式、定理 3 蒙特卡洛 300 次 $\chi^2_6$ 标定（旧标量 HAC `4.33 / 97.7%` → 新 GMM 矩阵 HAC **`6.36 / 95.3%`**）、解析 EB 梯度核验（`1.33e-07`）
3. **[核心定理严格证明_v2.md](核心定理严格证明_v2.md)** / **[核心定理严格证明_v1.md](核心定理严格证明_v1.md)**（历史演进草稿存档，含人话线代导读笔记）
4. **[研究立项方案与定理蓝图.md](研究立项方案与定理蓝图.md)**（研究总纲、文献对照与实验规划）

---

## 核心代码库与仿真环境

- **[iv_afedsysid.py](iv_afedsysid.py)**：统一核心库（`v0.1` / `v0.2` / `v0.3` 全量实现）
  - `hac_moment_matrix_flights` / `select_adaptive_iv_lag` / `build_iv_compressed_adaptive(..., whitening="gmm_hac")`：Bartlett-ACF 自适应滞后 IV + 精确 $d\times d$ 矩过程 Newey-West 矩阵 HAC（GMM Sandwich）白化
  - `iv_eb_nll_and_grad` / `fit_iv_eb_blocks`：解析梯度 2-Group（状态 $A$ vs 输入 $B$）经验贝叶斯
  - `matrix_parallel_sum_psd` / `robust_consensus_gate` / `anisotropic_federated_fusion`：精确对称 PSD 矩阵并联和 + 两阶段迹封顶与盲区抽屉原理调和 Wald 共识门控 + 精度求和 + `W-FleetUnc`
  - `causal_ewma_residual_score` / `causal_robust_ewma_score`：严格因果在线预测方差归一化残差检测器
- **[plant_fault.cpp](plant_fault.cpp)** / **[plant_stress.cpp](plant_stress.cpp)**：基于 RflySim `Exp1_MinModelTemp` 的物理故障注入与全参数异构 / 闭环有色噪声 / 阵风湍流仿真接口

---

## 实验台账与已验证关键数字（均已在 `v0.3` 复测通过）

| 实验脚本 | 验证场景 | 核心发现 / 关键指标 |
| :--- | :--- | :--- |
| [test_math_properties.py](test_math_properties.py) | 6 项核心数学性质与蒙特卡洛 $\chi^2_6$ 标定单测 | **6/6 全通过**：精确 PSD 并联和对称误差 `0.00`；定理 3 GMM 矩阵 HAC 300 次蒙特卡洛 95% 覆盖率 **`95.3%`**（修复旧标量 HAC `97.7%` 失准）；3 维反例精确复现 |
| [exp1_numerical.py](exp1_numerical.py) | 12 维耦合 3 块数值基准（60 trials，严格对照 FedAvg / FedProx / Xin WLS / Ping IF-MTI） | 方向性负迁移陷阱中 `Block-EB` RMSE `0.00217`（3.3% 负迁移），比 Local / Ping / Xin 好 **4 倍**、比 FedAvg 好 **28 倍** |
| [exp2_uav_v7.py](exp2_uav_v7.py) / [exp3_iv_afedsysid_v7.py](exp3_iv_afedsysid_v7.py) | 锁定 `v7` 基准（`T1–T4` Base/Alt，448 组，0%–100% 激励） | 零标签 `IV-A-Fed` 全面反超有监督 `v4` (`19.6%/25.9% Neg`)；`v0.3` 复测 `2GrpSum` 达 Base **`+15.66m`** / Alt **`+16.34m`**，`AdaptRobSum` Base `+15.35m` / Alt `+16.14m`，**`0/448` 负迁移** |
| [exp4a_rflysim_fault_loop.py](exp4a_rflysim_fault_loop.py) / [exp4a_predvar_check.py](exp4a_predvar_check.py) / [exp5_unified_validation.py](exp5_unified_validation.py) / [exp5b_2group_fault_check.py](exp5b_2group_fault_check.py) | RflySim 物理故障闭环（0 故障训练样本，600 条未见 10s 轨迹，3 类物理故障） | `IV-2Group + W-FleetUnc` 偏航 `92.0% T2s / 0.996 AUC / 0.22s`（`d0` 误报 `31.6% → 8.8%`）；`2GrpSum` 三轴 `75.7% T2s / 0.960 AUC` 反超单机 Oracle (`70.8%`) |
| [exp6_stress_tests.py](exp6_stress_tests.py) / [exp6b_v02_stress_retest.py](exp6b_v02_stress_retest.py) / [exp6c_v02_v7_check.py](exp6c_v02_v7_check.py) | 4 项极限压测（16 机全参异构 + 双轴零激励、40% 拜占庭虚报攻击、闭环有色噪声 $\rho \in [0, 0.95]$、6±3m/s 强阵风 + 2.5x 非线性）+ `v7` 448 组零回退 | `v0.3` 全面通过且进一步提升：16 机双轴缺激励全场第一 (`+55.27m`, `76.7% / 0.949 AUC`)；0% 激励 40% 合谋拜占庭 RMSE 从 `0.0326` 救回 **`0.0207`**（192 组 `0.0%` 负迁移）；有色噪声 $\rho=0.85$ 从 `-0.41m` 救回 **`+51.62m`**、$\rho=0.95$ **`+30.07m`**（全 `0% Neg`）；强阵风 3 轴误报 `100% → 21.7%`（AUC `0.466 → 0.810`） |
| [exp4b_rflymad_fault_check.py](exp4b_rflymad_fault_check.py) / [exp7_rflymad_real_probe.py](exp7_rflymad_real_probe.py) | RflyMAD `SIL→HIL` 与 `Real` 465 条日志诚实摸底 | 查明 RflyMAD Real 正常飞行中段自带 `5.8–10.4 rad/s`（高达 `594°/s`）俯仰振动毛刺，连全量真机 Oracle 故障检测也仅 `0.465–0.609` AUC，决定不为其打特供补丁 |
| [exp8_neurobem_real_v02.py](exp8_neurobem_real_v02.py) | **ETH `NeuroBEM` 真实四旋翼**（95 实飞批次、74.9 分钟，原装 `v0.3` 一行未改） | `H=1` +3 拜占庭偏航 **`0.0366`**（`0% Neg`，优于 `v0.2 0.0402`）；`H=5 (100ms)` 自动探测真机有色自相关（`L=7~11`），+3 拜占庭偏航 **`0.1354 (0% Neg)`** 碾压 `FedAvg` (`0.1884, 42% Neg`) 与 `FedProx` (`0.1593, 25% Neg`) |
| [exp9_alfa_real_v02.py](exp9_alfa_real_v02.py) | **CMU `ALFA` 真实户外固定翼故障**（46 条实飞、5 个飞行日、36 次真实空中故障，原装 `v0.3` 跨构型零修改迁移） | `H=4` 含拜占庭辨识全场第一 (`0.6645`)、无毒检测全场第一 (`0.827` AUROC)；`H=10` 零故障样本 36 次真实故障检测跃升至 **`0.900` AUROC**（方向舵 `1.00`、升降舵 `1.00`、发动机熄火 `0.92`、副翼 `0.75`），中位延迟 **`0.88s`**（比 `FedAvg 6.70s` 快近 **8 倍**） |

---

## 复现外部真实数据集

见根目录脚本 [../datasets/download_real_datasets.py](../datasets/download_real_datasets.py)（大型实飞压缩包已加入 `.gitignore`，不入仓库）：
- **ETH `NeuroBEM`**：`python datasets/download_real_datasets.py neurobem`（657 MB）
- **CMU `ALFA`**：浏览器访问 [CMU KiltHub (DOI: 10.1184/R1/12707963)](https://kilthub.cmu.edu/articles/dataset/ALFA_A_Dataset_for_UAV_Fault_and_Anomaly_Detection/12707963) 下载 `processed.zip`（259 MB）解压至 `datasets/alfa/processed/`。
