# IV-A-FedSysID (`v0.3.4` · 最终冻结基线): 各向异性联邦动力学辨识与无监督残差故障诊断

本目录包含面向异构多无人机（及跨构型固定翼）机队的 **工具变量消偏 · 块各向异性经验贝叶斯联邦系统辨识与在线因果残差故障诊断**（`IV-A-FedSysID v0.3.4` 最终论文理论基线）的完整理论证明、核心算法库、16 项跨平台数学/合成数据自动化单测（已接入 GitHub Actions CI）与 9 组阶梯式仿真/真机验证实验。

> **证据边界声明（C1 / C2 / CI 范围）**：
> - **路径 A（T3-A 固定滞后条件理论验证）**：由 [test_math_properties.py](test_math_properties.py)（16 项数学性质与合成数据蒙特卡洛单测）在 GitHub Actions Linux CI 中每次提交自动独立执行；
> - **路径 B（A1 自适应滞后真实数据实证）**：ETH `NeuroBEM` 与 CMU `ALFA` 属于独立本地实飞基准（不在云端 CI 中下载运行），默认采用 A1 自适应滞后启发式并由 `diagnose_iv_identifiability()` 自动诊断目标与**全部参与融合的正常供体**（经验满秩诊断不替代总体 $\mathbb{E}[z_t\eta_t]=0$ 假设，低激励/冷启动真机结果明确定位为 A1 有限样本实证分支）。

---

## 核心文档与数学理论

1. **[核心定理严格证明_v3.md](核心定理严格证明_v3.md)**（⭐ 主理论文档 · `v3.4` 最终冻结基线 · 完整收口全部五轮复核 `R1–R27` + `F1–F8` + `C1–C4`）
   - **预备引理 L1–L4**：Loewner 偏序反转、广义同时对角化（GEVD）、奇异安全 Woodbury 精度恒等式、对称半正定矩阵并联和（诚实标注 `matrix_parallel_sum_psd()` 的谱截断数值边界，含 `R19` 2×2 非交换 Loewner 反例与 `F4` 非正交合同变换敏感性）
   - **第一层（核心严格数学结果）**：定理 1（方向性负迁移充要条件 + 层次高斯/LMMSE 各向异性矩阵精度融合最优性与标量支配）、定理 2（闭环 EIV 幻影偏差）、定理 5（奇异安全插件扰动与条件二阶超额风险界）
   - **第二层（条件式统计与鲁棒保证）**：
     - **定理 3（`v0.3.3` 封板）**：解耦 $L_{\text{iv}}$、独立一阶 IV 残差滞后 $L_{\text{res}}$（`F1`）与 Newey-West 增长带宽 $L_{\text{nw}}(n_{\text{iv}})$、纯尺度相对浮点保护（`F6`）、HAC 误差阶全消失正则（**T3-A**）与固定正则保守准似然（**T3-B**）、残差 HAC 算子范数一致条件（A3.2）、多 flight 片段长度条件（`R22`）及闭环 AR(1) 逐项交叉噪声界（**T3-C**，明确区分偏差界与精确卡方极限 `F3`）
     - **定理 4 & Remark 4.1**：活跃集诚实多数前提（显式假设 + `F5` 必要性反例）下共同可观测子空间上的**盲区加权调和共识评分**抑制定理（无跳步计数证明 + $W_{\text{b}}$ 抵消解释 + 诚实欧氏直径闭合充分条件 + 3 维必要性反例）
   - **第三层（算法构造与独立实证校准模块）**：Bartlett-ACF 自适应滞后启发式（A1）、`W-FleetUnc` 经验不确定度估计器（A2）、因果自适应多轴 EWMA 检测器（A3，不宣称 GLRT 或解析虚警控制）
2. **[论文写作总纲与投稿选刊方案.md](论文写作总纲与投稿选刊方案.md)**（⭐ `v2.0` 二区投稿定稿总纲：3 项核心贡献、5 图 4 表、*CEP*/*ISA* 主投策略与 2026.12–2027.07 五阶段执行计划）
3. **[Phase1_版本冻结与数据防泄漏审计报告.md](Phase1_版本冻结与数据防泄漏审计报告.md)**（⭐ Phase 1 全量代码/数据防泄漏审计、46/47 ALFA 与 95-session NeuroBEM 口径核验、双阈值实测与 `v0.3.4` 核心冻结依据）
4. **[Phase2_统一消融与开销报告.md](Phase2_统一消融与开销报告.md)**（⭐ Phase 2 冻结 `v0.3.4` 统一 6 项核心消融表、实测通信字节数/单步 `27.8 μs` 耗时、及 5 张 Elsevier 出版级主图交付清单）
5. **[test_math_properties.py](test_math_properties.py)** & **[../.github/workflows/math-tests.yml](../.github/workflows/math-tests.yml)**（16 项跨平台自动化数学单测，**16/16 全通过**，GitHub Actions 每次 push 自动运行验证）
6. **[核心定理严格证明_v2.md](核心定理严格证明_v2.md)** / **[核心定理严格证明_v1.md](核心定理严格证明_v1.md)**（历史演进草稿存档，含人话线代导读笔记）
7. **[研究立项方案与定理蓝图.md](研究立项方案与定理蓝图.md)**（研究总纲、文献对照与实验规划）

---

## 核心代码库与仿真环境

- **[iv_afedsysid.py](iv_afedsysid.py)**：统一核心库（`v0.1` / `v0.2` / `v0.3.3` 全量实现）
  - `diagnose_iv_identifiability` / `compute_first_stage_iv_residuals` / `newey_west_bandwidth` / `hac_moment_matrix_flights` / `select_adaptive_iv_lag` / `build_iv_compressed_adaptive`：$\hat\Gamma_{ZX}$ 满秩诊断 + 独立滞后一阶 2SLS/IV 残差构造 + 解耦 Newey-West 增长带宽 $d\times d$ 矩过程矩阵 HAC 白化 + 全消失正则与纯尺度相对下限
  - `iv_eb_nll_and_grad` / `fit_iv_eb_blocks`：解析梯度 2-Group（状态 $A$ vs 输入 $B$）经验贝叶斯
  - `matrix_parallel_sum_psd` / `robust_consensus_gate` / `anisotropic_federated_fusion`：谱截断对称 PSD 矩阵并联和 + 两阶段迹封顶与盲区加权调和共识门控 + 精度求和 + `W-FleetUnc`
  - `causal_ewma_residual_score` / `causal_robust_ewma_score`：严格因果在线预测方差归一化残差检测器与可选极端阵风因果自适应多轴 EWMA 保护开关
- **[plant_fault.cpp](plant_fault.cpp)** / **[plant_stress.cpp](plant_stress.cpp)**：基于 RflySim `Exp1_MinModelTemp` 的物理故障注入与全参数异构 / 闭环有色噪声 / 阵风湍流仿真接口

---

## 实验台账与已验证关键数字（`v0.3.4` 最终基线）

| 实验脚本 | 验证场景 | 核心发现 / 关键指标 |
| :--- | :--- | :--- |
| [test_math_properties.py](test_math_properties.py) | 16 项核心数学性质、反例边界与蒙特卡洛标定单测（*路径 A：CI 自动执行*） | **16/16 全通过**：L4 2×2 非交换 Loewner 反例与非正交合同截断检验；T3 $\chi^2_6$ 覆盖 **`96.0%`**；C4 非退化区间跨 10 数量级（$10^{-5}\sim 10^{+5}$）尺度不变误差 **`3.0e-15`**；F1 MA(2) 有效/无效滞后对比；F5 活跃集诚实多数反例；多 flight 长度边界全验证 |
| [exp1_numerical.py](exp1_numerical.py) | 12 维耦合 3 块数值基准（60 trials，严格对照 FedAvg / FedProx / Xin WLS / Ping IF-MTI） | 方向性负迁移陷阱中 `Block-EB` RMSE `0.00217`（3.3% 负迁移），比 Local / Ping / Xin 好 **4 倍**、比 FedAvg 好 **28 倍** |
| [exp2_uav_v7.py](exp2_uav_v7.py) / [exp3_iv_afedsysid_v7.py](exp3_iv_afedsysid_v7.py) / [exp6c_v02_v7_check.py](exp6c_v02_v7_check.py) | 锁定合成多机基准 `v7`（4 留出机体 × 2 控制器 × 8 独立复现 × 7 激励 = 448 组，0 调参） | 零标签 `IV-A-Fed` 全面反超有监督 `v4` (`19.6%/25.9% Neg`)；冻结 `v0.3.4` (`res=iv`) `2GrpSum` Base **`+15.62m [+15.04,+16.34]`** / Alt **`+16.33m [+15.71,+17.03]`**，`AdaptRobSum` Base `+15.33m` / Alt `+16.17m`，**`0/448` 负迁移** |
| [exp4a_rflysim_fault_loop.py](exp4a_rflysim_fault_loop.py) / [exp5_unified_validation.py](exp5_unified_validation.py) / [exp5b_2group_fault_check.py](exp5b_2group_fault_check.py) | RflySim 物理故障闭环（无故障标签训练样本，600 条未见 10s 轨迹，3 类物理故障） | `IV-2Group + W-FleetUnc` 偏航 `92.0% T2s / 0.996 AUC / 0.22s`（`d0` 误报 `31.6% → 8.8%`）；`2GrpSum` 三轴 `75.7% T2s / 0.960 AUC` 反超单机 Oracle (`70.8%`) |
| [exp6_stress_tests.py](exp6_stress_tests.py) / [exp6b_v02_stress_retest.py](exp6b_v02_stress_retest.py) | 4 项极限压测（16 机双轴零激励、40% 合谋拜占庭、有色噪声 $\rho \in [0, 0.95]$、6±3m/s 强阵风） | 16 机双轴缺激励全场第一 (`+55.27m`, `76.7% / 0.949 AUC`)；0% 激励 40% 拜占庭救回 **`0.0207`**（192 组 `0.0%` 负迁移）；有色噪声 $\rho=0.85$ **`+51.65m`**（全 `0% Neg`）；强阵风 3 轴误报 `100% → 21.7%`（AUC `0.466 → 0.810`） |
| [exp4b_rflymad_fault_check.py](exp4b_rflymad_fault_check.py) / [exp7_rflymad_real_probe.py](exp7_rflymad_real_probe.py) | RflyMAD `SIL→HIL` 与 `Real` 465 条日志诚实摸底 | 查明 RflyMAD Real 正常飞行中段自带 `5.8–10.4 rad/s`（高达 `594°/s`）俯仰振动毛刺，连全量真机 Oracle 也仅 `0.465–0.609` AUC，决定不打特供补丁 |
| [exp8_neurobem_real_v02.py](exp8_neurobem_real_v02.py) | **ETH `NeuroBEM` 真实四旋翼**（跨 4 天 95 独立 flight sessions，74.9 分钟，严格 `session-disjoint`；*路径 B 模拟联邦客户端划分*） | 一阶 IV 残差分支：`H=1` +3 拜占庭偏航 **`0.0346`**（`+59.3m, 0% Neg`，逼近 Oracle `0.0307`）；`H=5` +3 拜占庭偏航 **`0.1279`**（**`+89.3m`**, 3Ax `+308.7m`, `0% Neg`），碾压 `FedAvg` (`0.1884, 42% Neg`) 与 `FedProx` (`0.1593, 25% Neg`)；Ridge 近似对照 `H=5` 为 `0.1463 (0% Neg)` |
| [exp9_alfa_real_v02.py](exp9_alfa_real_v02.py) | **CMU `ALFA` 真实户外固定翼故障**（46 条有标签实飞 = 10 正常 + 36 单故障，严格跨日 `Leave-One-Flight-Day-Out`；*路径 B 模拟联邦客户端划分*） | 一阶 IV 残差分支：`H=4` 含拜占庭辨识 **`0.6517`（全场第一）**，`H=10` 辨识 **`0.6576`**；36 次真故障检测 AUROC **`0.880 [0.797, 0.949]`**、ROC@5%FPR **`63.9%`（全场最高）** / `0.90s`；纯 15s 训练零泄漏阈值 `th_tr` 下净召回 **`61.1%` / `44.4% T2s` / `0.70s`**（`Local`/`FedProx` 误报 `100%` 不可部署，`v0.1` 误报 `58.3% → 27.8%`） |

---

## 跨平台一键复现命令（从仓库根目录执行，零绝对路径依赖）

```bash
# 1. 运行全部 16 项数学性质、反例与蒙特卡洛单测（路径 A，与 GitHub Actions CI 一致）
python anisotropic_fedsysid_pilot_v1/test_math_properties.py

# 2. 锁定 v7 基准零回退复测（448 组）
python anisotropic_fedsysid_pilot_v1/exp6c_v02_v7_check.py

# 3. 外部真实数据集准备（大型压缩包已加入 .gitignore，不入仓库）
python datasets/download_real_datasets.py neurobem   # ETH NeuroBEM (657 MB)
# CMU ALFA: 访问 https://kilthub.cmu.edu/articles/dataset/ALFA_A_Dataset_for_UAV_Fault_and_Anomaly_Detection/12707963
# 下载 processed.zip (259 MB) 解压至 datasets/alfa/processed/

# 4. 运行 ETH NeuroBEM 与 CMU ALFA（默认路径 B A1 自适应；传 --fixed-lag 6 可切固定滞后对照，--res-source both 对照 IV vs Ridge）
python anisotropic_fedsysid_pilot_v1/exp8_neurobem_real_v02.py --res-source iv --res-iv-lag 5
python anisotropic_fedsysid_pilot_v1/exp9_alfa_real_v02.py --res-source iv --res-iv-lag 5
```
