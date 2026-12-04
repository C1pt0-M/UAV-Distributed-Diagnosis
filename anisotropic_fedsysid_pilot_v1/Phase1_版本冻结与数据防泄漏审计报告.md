# Phase 1：版本冻结与数据防泄漏全量审计报告

> **审计日期**：2026-12-04  
> **审计对象**：`D:\UAV-Distributed-Diagnosis\anisotropic_fedsysid_pilot_v1`（冻结基线 **`IV-A-FedSysID v0.3.4`**）  
> **审计目标**：逐项核验算法版本唯一性、跨平台路径独立性、四级数据集划分口径与阈值零泄漏边界，为 Phase 2 统一消融与英文论文撰写提供可溯源的事实底座。

---

## 一、版本唯一性与 `v8` 关系核查（通过 ✅）

| 审计项 | 源码核查事实 | 冻结决策 |
| :--- | :--- | :--- |
| **主线核心库** | [iv_afedsysid.py](iv_afedsysid.py) 完整承载五轮复核收口后的 `v0.3.4`（一阶 2SLS/IV 残差、独立滞后 `residual_iv_lag`、增长带宽 `newey_west_bandwidth`、纯尺度相对下限、谱截断 PSD 矩阵并联和、盲区加权调和共识门控、`W-FleetUnc`、因果自适应 EWMA）。 | **锁定为唯一投稿主算法**（核心冻结 Tag：`v0.3.4-core-freeze`），Phase 2–4 严禁再往主算法塞新模块。 |
| **`federated_sysid_pilot_v8/` 定位** | 核查 `federated_sysid_pilot_v8/实验报告.md`：`v8` 属于早期探索性的**有监督 7 特征供体选择分类器消融线**（`log_cv_ratio` / `log_disagreement_local` 等，沿用 `v4` 框架），与无监督矩阵融合 `IV-A-FedSysID` 完全独立。 | **归档为历史先导实验，绝不并入主论文算法**；仅可在 Related Work / 对比讨论中提及旧有监督选源思路已被无监督各向异性融合全面超越。 |
| **硬编码路径清理** | 全目录扫描曾检出 5 处旧脚本残留 `D:\` 路径（`exp2_uav_v7.py:17`、`exp3_iv_afedsysid_v7.py:23`、`exp4a_predvar_check.py:13`、`exp7_rflymad_real_probe.py:29-30`）。本次已全部改为相对 `Path(__file__).resolve().parent` 及环境变量回退，复扫 **`0` 命中**。 | **跨平台完全便携（Windows / Linux CI 零绝对路径依赖）**。 |
| **自动化单测验证** | 运行 [test_math_properties.py](test_math_properties.py)：**16/16 全通过**（含 L3/L4/T3/T4/T5、2×2 非交换 Loewner 反例、10 数量级尺度不变误差 `3.0e-15`、MA(2) 滞后有效性、活跃集诚实多数反例等）。 | 作为可复现辅助验证证据，不替代论文独立数学证明。 |

---

## 二、锁定合成多机基准（`v7` · 448 组）审计与 `v0.3.4` 对齐复测（通过 ✅）

1. **精确生成规则与独立性**（核查 `federated_sysid_pilot_v7/protocol.md` 与 `config.py`）：
   - 留出目标机为 `T1, T2, T3, T4`（完全独立于开发机 `J–N` 与校准机 `C1–C4`），每台含两种偏航反馈增益控制器（`base=0.15`、`alt=0.12`）；
   - 因子网格：`4 target airframes × 2 controllers × 8 independent training-seed replicates (rep 0..7) × 7 excitation doses (0, 5, 10, 15, 20, 25, 100%)` = **`448` evaluation groups**（`224` Base + `224` Alt）；
   - 每次评估在对应目标机的 60 条留出测试飞行（6 任务 × 10 条）上计算测试 RMSE；
   - **零调参**：`IV-A-FedSysID` 100% 无监督，未在 `J–N` / `C1–C4` / `T1–T4` 上做任何标签拟合或超参调优；
   - **负迁移率精确定义**：$\text{NegTrans} = \mathbb{I}[\text{RMSE}_{\text{method}} > \text{RMSE}_{\text{local}}]$；
   - **诚实统计口径**：448 组共享 4 台物理机体测试集，**不**等同于 448 个独立真实样本，论文定位为 ***Locked synthetic multi-UAV factorial benchmark***，置信区间按 **8 个独立训练 replicate 聚类 Bootstrap** 计算。

2. **修复原 `exp6c` 版本漂移后的冻结 `v0.3.4` 实测结果**（[exp6c_v02_v7_check.py](exp6c_v02_v7_check.py) 已补齐一阶 IV 残差分支与 `newey_west_bandwidth` 增长带宽）：

| 残差来源 | 控制器（224 组） | 方法 | 平均偏航收益 [8-Rep 95% CI] | 负迁移率 | `d0` 收益 | `d25` 收益 | `d100` 收益 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`res=iv`（主线）** | BASE | `v0.3.4 2GrpSum` | **`+15.62m [+15.04, +16.34]`** | **`0.00%` (`0/224`)** | `+77.93m` | `+0.44m` | `+0.23m` |
| **`res=iv`（主线）** | BASE | `v0.3.4 AdaptRobSum` | **`+15.33m [+14.74, +16.12]`** | **`0.00%` (`0/224`)** | `+76.92m` | `+0.44m` | `+0.23m` |
| **`res=iv`（主线）** | ALT | `v0.3.4 2GrpSum` | **`+16.33m [+15.71, +17.03]`** | **`0.00%` (`0/224`)** | `+79.84m` | `+0.47m` | `+0.18m` |
| **`res=iv`（主线）** | ALT | `v0.3.4 AdaptRobSum` | **`+16.17m [+15.57, +16.90]`** | **`0.00%` (`0/224`)** | `+79.38m` | `+0.47m` | `+0.18m` |
| `res=ridge`（对照） | BASE / ALT | `v0.3.4 2GrpSum` | `+15.68m` / `+16.35m` | **`0.00%` (`0/448`)** | `+77.95m` / `+79.86m` | `+0.45m` / `+0.48m` | `+0.24m` / `+0.19m` |
| `res=ridge`（对照） | BASE / ALT | `v0.3.4 AdaptRobSum` | `+15.37m` / `+16.14m` | **`0.00%` (`0/448`)** | `+76.66m` / `+79.04m` | `+0.45m` / `+0.48m` | `+0.24m` / `+0.19m` |

---

## 三、真实飞行数据集口径与防泄漏审计（通过 ✅）

### 3.1 ETH Zurich `NeuroBEM`（[exp8_neurobem_real_v02.py](exp8_neurobem_real_v02.py)）
- **精确数据单位**：**95 个独立飞行 Session**（跨 4 个飞行日 `2021-02-03 / 02-05 / 02-18 / 02-23`，400 Hz 降采样至 50 Hz，共 74.9 分钟），**绝非**重叠滑窗 batch（旧文档“95 批次”表述已纠正为 **95 flight sessions**）。
- **零泄漏划分区间**（[L214-L255](exp8_neurobem_real_v02.py#L214-L255)）：
  - `12` 个最低偏航激励 session 作目标客户端；
  - `10` 个高偏航 + `6` 个低偏航 session 作 16 个诚实供体；
  - 另取 `3` 个互不重叠的高偏航 session 构造中毒/拜占庭供体；
  - `15` 个独立高机动 session 作留出测试集（按偏航排序 top-30 隔位取样，与供体严格无交集）；
  - 特征标准化 `(mu, sd)` 仅在非测试 session 上拟合，**0 时间重叠、0 飞行泄漏**。
- **客户端真实性定位**：***session-level simulated federated client partitioning***。

### 3.2 CMU `ALFA` 户外固定翼故障（[exp9_alfa_real_v02.py](exp9_alfa_real_v02.py)）
- **46 vs 47 条官方序列精准核对**：
  - 原始 `processed.zip` 共 47 个飞行目录；其中第 1 条为 **`carbonZ_2018-07-18-12-10-11_no_ground_truth`**（官方无故障真值标签，[L63](exp9_alfa_real_v02.py#L63) 显式过滤）；
  - 其余 **46 条有标签实飞**（跨 5 个飞行日）= **10 条 `no_failure` 正常飞行** + **36 条单故障飞行**（23 引擎 / 8 副翼 / 3 方向舵 / 2 升降舵，每条飞行对应 1 个精确故障起始时间戳）。
- **严格跨日划分（Leave-One-Flight-Day-Out，严于 `flight-disjoint`）**：
  - 目标客户端仅使用测试日第 1 条正常飞行的**前 15 秒（300 帧）**模拟外场冷启动；
  - 全部供体来自**其余 4 个飞行日**；标准化 `(mu, sd, y_sd)` 仅在 `tgt + donors` 上拟合；测试集为测试日全部留出故障飞行的故障前正常段与故障后全段，**0 飞行泄漏**。
- **本次审计发现并修复的关键阈值透明度问题**：
  - 原 `exp9` Part B 仅打印 `th5 = quantile(npks, 0.95)` 下的 `Rec@5% / T2s@5% / Delay`（属于 ROC 5%-FPR 工作点，需依赖测试前段分布对齐虚警率），虽计算了严格无泄漏纯训练阈值 `th_tr`（仅用 15s 训练正常段标定，[L358](exp9_alfa_real_v02.py#L358)），但未打印输出；
  - **已修复**：[exp9_alfa_real_v02.py](exp9_alfa_real_v02.py#L404-L458) 现同时输出 **① 阈值无关 AUROC（含 1000 次飞行级 Bootstrap 95% CI）**、**② 明确标明为 ROC 工作点的 `ROC@5%FPR`**、以及 **③ 100% 零泄漏纯训练可部署阈值 `th_tr` 实测表**！
  - **实测亮点（`H=10`，Clean，纯 15s 训练集零泄漏阈值 `th_tr`）**：
    - `Local (15s)` 与 `FedProx` 因冷启动过拟合，测试前段误报率均达 **`100.0%`**（净召回 **`0.0%`**，完全不可部署）；
    - `v0.1 2Grp(Avg)` 前段误报 `58.3%` / 净召回 `41.7%` / `T2s 27.8%`；
    - **`v0.3 RobSum (W-Fleet)`** 凭借 `W-FleetUnc` 不确定度校正，前段误报较 `v0.1` 腰斩至 **`27.8%`**，取得全场最高 **`61.1%` 净召回 / `44.4% T2s` / `0.70s` 中位延迟**（比 `FedAvg` 净召回 `47.2%` / `T2s 25.0%` / `1.65s` 更准且快 **2.4×**）；
    - `H=4` 含 2 个异常故障供体污染下，`v0.3 RobSum (W-Fleet)` 取得全场最低前段误报率 **`16.7%`**（vs `FedAvg 27.8%`、`FedProx 75.0%`、`Local 100.0%`）。
- **同期文献检索确认**：已核实 2025/2026 年存在 MDPI 自监督联邦 LSTM ALFA 研究（47 飞行 / 13 客户端 / `flight-disjoint` / FedAvg ~0.908 AUC），将在 Related Work 准确引用，并在 Phase 2 明确对照任务差异（全正常航班离线深度 LSTM vs 15s 跨日冷启动无神经物理模型 + 异常供体抗毒）。

---

## 四、Phase 2 明确待办清单（从旧脚本收口到统一冻结口径）

本次审计同时发现两处旧仿真脚本（[exp5b_2group_fault_check.py](exp5b_2group_fault_check.py)、[exp6b_v02_stress_retest.py](exp6b_v02_stress_retest.py)）仍保留 `v0.1/v0.2` Ridge 残差或固定 `lag=5` 调用，**未接入 `v0.3.4` 一阶 IV 残差与增长 NW 带宽**。因此在 Phase 2 中，只需新建 **1 个统一的冻结版实验主脚本**（不改动核心算法 `iv_afedsysid.py`），一次完成四件高价值收口工作：
1. 在冻结 `v0.3.4` 统一口径下生成 **Table IV 完整消融表**（`Full / No-IV / No-HAC / Scalar-EB / No-Robust-Gate / No-W-FleetUnc / Fixed-EWMA`）；
2. 在同一脚本中完成 **实测通信载荷字节数、服务端聚合毫秒数与机载单步检测毫秒耗时**（记录完整 CPU 硬件环境）；
3. 为 `exp1` / `exp5b` / `exp6b` / `exp8` 统一输出 **聚类/飞行级 95% Bootstrap 置信区间**；
4. 补充 `ALFA` 与 `flight-disjoint` 协议对齐的公平基线对照，随后一次性导出 5 张出版级主图。
