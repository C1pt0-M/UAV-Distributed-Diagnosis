# IV-A-FedSysID (`v0.3.1`): 各向异性联邦动力学辨识与无监督残差故障诊断

本目录包含面向异构多无人机（及跨构型固定翼）机队的 **工具变量消偏 · 块各向异性经验贝叶斯联邦系统辨识与在线因果残差故障诊断**（`IV-A-FedSysID v0.3.1` 审稿冻结版）的完整理论证明、核心算法库、12 项数学属性自动化单测与 9 组阶梯式验证实验。

---

## 核心文档与数学理论

1. **[核心定理严格证明_v3.md](核心定理严格证明_v3.md)**（⭐ 主理论文档 · `v3.1` 审稿冻结版 · 理论边界与 `v0.3.1` 代码逐项精确对应）
   - **预备引理 L1–L4**：Loewner 偏序反转、广义同时对角化（GEVD）、奇异安全 Woodbury 精度恒等式、对称半正定矩阵并联和 $H(A,B) = Q_+\Lambda_+^{1/2}M(I_r-M)\Lambda_+^{1/2}Q_+^\top$（代码 `matrix_parallel_sum_psd()` 诚实标注为 `rtol=1e-10` 谱截断数值实现）
   - **第一层（核心严格数学结果）**：
     - **定理 1**：方向性负迁移充要条件 + 层次高斯 / LMMSE 下统一各向异性矩阵精度融合 $\Omega_j = (I_d + A_j\Delta_j)^{-1}A_j$ 的最优性、同先验无负迁移与严格支配标量 WLS 充要条件
     - **定理 2**：闭环测量噪声下的 EIV 幻影偏差定理（严格证明 OLS 噪声抵消极限与残差间隙，诚实限定 Remark 2.1 对朴素 EB 的机制说明）
     - **定理 5**：奇异安全插件扰动恒等式与条件二阶超额风险界 $\mathcal{O}(\|E_j\|^2)$（不宣称未证的 $\mathcal{O}_p(n_t^{-1})$ 速率，明确 L-BFGS-B 局部优化器边界）
   - **第二层（条件式统计与鲁棒保证）**：
     - **定理 3（`v0.3.1` 重构）**：**解耦 $L_{\text{iv}}$ 与 Newey-West 增长带宽 $L_{\text{nw}}(n_{\text{iv}})=\max(L_{\text{iv}},\lfloor 4(n_{\text{iv}}/100)^{2/9}\rfloor)$**、**HAC 误差阶消失正则** $\lambda_n = \lambda_0\sqrt{d L_{\text{nw}}/n_{\text{iv}}} \to 0$ 的 GMM 矩阵 HAC 白化极限（分层为消失正则精确 $\chi^2_d$ 与渐近单位噪声 EB 对齐 **T3-A**、固定正则保守准似然 **T3-B**、闭环 BIBO 稳定下 AR(1) 偏差界 **T3-C**）
     - **定理 4 & Remark 4.1**：活跃集诚实多数前提下**共同可观测子空间**上的**盲区加权调和共识评分**抑制定理（无跳步顺序统计计数证明 + $W_{\text{b}}$ 抵消几何解释 + **3 维必要性反例**）
   - **第三层（算法构造与独立实证校准模块）**：
     - **模块 A1–A3**：Bartlett-ACF 自适应滞后启发式、精度加权机队分歧经验不确定度 `W-FleetUnc`、因果自适应多轴 EWMA 检测器（不宣称 GLRT 或解析虚警控制）
2. **[test_math_properties.py](test_math_properties.py)**（12 项数学属性与蒙特卡洛自动化单测，**12/12 全通过**）：覆盖 L3/L4、$\kappa=10^{12}$ 病态谱截断、AR(1) 固定 vs Newey-West 增长带宽、固定 vs 消失 GMM 正则、EIV 残差来源敏感性、T4 盲区加权评分 vs $W_{\text{b}}$ 坐标抵消、T4 三维反例与低信息跳过分支、T5 扰动恒等式与解析 EB 梯度
3. **[核心定理严格证明_v2.md](核心定理严格证明_v2.md)** / **[核心定理严格证明_v1.md](核心定理严格证明_v1.md)**（历史演进草稿存档，含人话线代导读笔记）
4. **[研究立项方案与定理蓝图.md](研究立项方案与定理蓝图.md)**（研究总纲、文献对照与实验规划）

---

## 核心代码库与仿真环境

- **[iv_afedsysid.py](iv_afedsysid.py)**：统一核心库（`v0.1` / `v0.2` / `v0.3.1` 全量实现）
  - `newey_west_bandwidth` / `hac_moment_matrix_flights` / `select_adaptive_iv_lag` / `build_iv_compressed_adaptive`：解耦 IV 滞后与 Newey-West 增长带宽的 $d\times d$ 矩过程矩阵 HAC（GMM Sandwich）白化与 HAC 误差阶消失正则
  - `iv_eb_nll_and_grad` / `fit_iv_eb_blocks`：解析梯度 2-Group（状态 $A$ vs 输入 $B$）经验贝叶斯
  - `matrix_parallel_sum_psd` / `robust_consensus_gate` / `anisotropic_federated_fusion`：谱截断对称 PSD 矩阵并联和 + 两阶段迹封顶与盲区加权调和共识门控 + 精度求和 + `W-FleetUnc`
  - `causal_ewma_residual_score` / `causal_robust_ewma_score`：严格因果在线预测方差归一化残差检测器与可选极端阵风因果自适应多轴 EWMA 保护开关
- **[plant_fault.cpp](plant_fault.cpp)** / **[plant_stress.cpp](plant_stress.cpp)**：基于 RflySim `Exp1_MinModelTemp` 的物理故障注入与全参数异构 / 闭环有色噪声 / 阵风湍流仿真接口

---

## 实验台账与已验证关键数字（均已在 `v0.3.1` 复测通过）

| 实验脚本 | 验证场景 | 核心发现 / 关键指标 |
| :--- | :--- | :--- |
| [test_math_properties.py](test_math_properties.py) | 12 项核心数学性质、病态谱截断与蒙特卡洛标定单测 | **12/12 全通过**：L4 对称 `0.00`（$\kappa=10^{12}$ 稳定）；T3 300 次 $\chi^2_6$ 95% 覆盖 **`96.0%`**；AR(1) 增长 NW 带宽比固定带宽高 `+46pp`；一致 IV 残差 `94.7%` vs 有偏 OLS `86.0%`；T4 三维反例与 $W_{\text{b}}$ 抵消精确验证 |
| [exp1_numerical.py](exp1_numerical.py) | 12 维耦合 3 块数值基准（60 trials，严格对照 FedAvg / FedProx / Xin WLS / Ping IF-MTI） | 方向性负迁移陷阱中 `Block-EB` RMSE `0.00217`（3.3% 负迁移），比 Local / Ping / Xin 好 **4 倍**、比 FedAvg 好 **28 倍** |
| [exp2_uav_v7.py](exp2_uav_v7.py) / [exp3_iv_afedsysid_v7.py](exp3_iv_afedsysid_v7.py) | 锁定 `v7` 基准（`T1–T4` Base/Alt，448 组，0%–100% 激励） | 零标签 `IV-A-Fed` 全面反超有监督 `v4` (`19.6%/25.9% Neg`)；`v0.3.1` 复测 `2GrpSum` 达 Base **`+15.67m`** / Alt **`+16.35m`**，`AdaptRobSum` Base `+15.37m` / Alt `+16.16m`，**`0/448` 负迁移** |
| [exp4a_rflysim_fault_loop.py](exp4a_rflysim_fault_loop.py) / [exp4a_predvar_check.py](exp4a_predvar_check.py) / [exp5_unified_validation.py](exp5_unified_validation.py) / [exp5b_2group_fault_check.py](exp5b_2group_fault_check.py) | RflySim 物理故障闭环（0 故障训练样本，600 条未见 10s 轨迹，3 类物理故障） | `IV-2Group + W-FleetUnc` 偏航 `92.0% T2s / 0.996 AUC / 0.22s`（`d0` 误报 `31.6% → 8.8%`）；`2GrpSum` 三轴 `75.7% T2s / 0.960 AUC` 反超单机 Oracle (`70.8%`) |
| [exp6_stress_tests.py](exp6_stress_tests.py) / [exp6b_v02_stress_retest.py](exp6b_v02_stress_retest.py) / [exp6c_v02_v7_check.py](exp6c_v02_v7_check.py) | 4 项极限压测（16 机全参异构 + 双轴零激励、40% 拜占庭虚报攻击、闭环有色噪声 $\rho \in [0, 0.95]$、6±3m/s 强阵风 + 2.5x 非线性）+ `v7` 448 组零回退 | `v0.3.1` 全面通过：16 机双轴缺激励全场第一 (`+55.27m`, `76.7% / 0.949 AUC`)；0% 激励 40% 合谋拜占庭 RMSE 从 `0.0326` 救回 **`0.0207`**（192 组 `0.0%` 负迁移）；有色噪声 $\rho=0.85$ 从 `-0.41m` 救回 **`+51.65m`**、$\rho=0.95$ `+20.99m`（全 `0% Neg`）；强阵风 3 轴误报 `100% → 21.7%`（AUC `0.466 → 0.810`） |
| [exp4b_rflymad_fault_check.py](exp4b_rflymad_fault_check.py) / [exp7_rflymad_real_probe.py](exp7_rflymad_real_probe.py) | RflyMAD `SIL→HIL` 与 `Real` 465 条日志诚实摸底 | 查明 RflyMAD Real 正常飞行中段自带 `5.8–10.4 rad/s`（高达 `594°/s`）俯仰振动毛刺，连全量真机 Oracle 故障检测也仅 `0.465–0.609` AUC，决定不为其打特供补丁 |
| [exp8_neurobem_real_v02.py](exp8_neurobem_real_v02.py) | **ETH `NeuroBEM` 真实四旋翼**（95 实飞批次、74.9 分钟，原装 `v0.3.1` 一行未改） | `H=1` +3 拜占庭偏航 **`0.0368`**（`0% Neg`，3Ax `+121.8m`）；`H=5 (100ms)` 自动探测真机有色自相关（`L=7~11`），+3 拜占庭偏航 **`0.1463 (0% Neg)`**、3Ax **`+310.1m`**，碾压 `FedAvg` (`0.1884, 42% Neg`) 与 `FedProx` (`0.1593, 25% Neg`) |
| [exp9_alfa_real_v02.py](exp9_alfa_real_v02.py) | **CMU `ALFA` 真实户外固定翼故障**（46 条实飞、5 个飞行日、36 次真实空中故障，原装 `v0.3.1` 跨构型零修改迁移） | `H=4` 含拜占庭辨识全场第一 (`0.6652`)、无毒检测全场第一 (**`0.829`** AUROC)；`H=10` 零故障样本 36 次真实故障检测达 **`0.896` AUROC**（方向舵 `1.00`、升降舵 `1.00`、发动机熄火 `0.91`、副翼 `0.76`，T2s `36.1%`），中位延迟 **`0.85s`**（比 `FedAvg 6.70s` 快近 **8 倍**） |

---

## 复现外部真实数据集

见根目录脚本 [../datasets/download_real_datasets.py](../datasets/download_real_datasets.py)（大型实飞压缩包已加入 `.gitignore`，不入仓库）：
- **ETH `NeuroBEM`**：`python datasets/download_real_datasets.py neurobem`（657 MB）
- **CMU `ALFA`**：浏览器访问 [CMU KiltHub (DOI: 10.1184/R1/12707963)](https://kilthub.cmu.edu/articles/dataset/ALFA_A_Dataset_for_UAV_Fault_and_Anomaly_Detection/12707963) 下载 `processed.zip`（259 MB）解压至 `datasets/alfa/processed/`。
