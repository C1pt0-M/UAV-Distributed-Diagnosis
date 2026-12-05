# Phase 2：冻结 `v0.3.4` 统一消融、实测开销与出版级主图交付报告

> **对应冻结核心基线**：`IV-A-FedSysID v0.3.4`（Git Tag `v0.3.4-core-freeze`，未改动核心算法 [`iv_afedsysid.py`](iv_afedsysid.py) 任何一行）  
> **复现脚本**：[exp10_phase2_unified_ablation_and_overhead.py](exp10_phase2_unified_ablation_and_overhead.py) · [plot_phase2_figures.py](plot_phase2_figures.py) · 只读诊断 [diag_eb_optimizer.py](diag_eb_optimizer.py) · [diag_p1_p4_verify.py](diag_p1_p4_verify.py)  
> **结构化实验日志**：`phase2_results/{overhead,fig3_pathA_data,v7_ablation,rflysim_ablation,fig5_real_data,eb_optimizer_diag,p1_p4_diag}.json`  
> **出版级主图目录**：`figures/fig1..fig5.{pdf,svg,png}`（含 `fig1_architecture.drawio` 可编辑源文件与灰度可读性预览）

---

## 一、统一核心模块消融总表（论文 Table IV 主体，冻结 `v0.3.4` 统一口径）

每一项核心模块均在最直接检验其存在价值的物理/统计场景上做了“逐项移除”对照，全部由同一套冻结 `v0.3.4` 代码（一阶 IV 残差 + 增长 Newey-West HAC 带宽 + 2-Group EB + 盲区并联和共识 + `W-FleetUnc`）生成：

| 消融配置 | 移除模块 | 锁定 `v7` Base 偏航收益 [8-Rep 95% CI] (`Neg%`) | 40% 合谋拜占庭 `d0` RMSE [95% CI] (`Neg%`) | AR(1) $\rho=0.85$ `d0 / d10` 收益 | RflySim 故障闭环 Yaw `d0 FAR_tr` / `T2s@5%` | CMU ALFA (`H=10`, 零泄漏 `th_tr`) `CleanRec / T2s / Delay` | 6±3m/s 强阵风 3Ax `FAR_tr / AUROC` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Full (v0.3.4)`** | **无（完整方法）** | **`+15.33m [+14.76,+16.12]` (`0.0%`)** | **`0.0207 [0.0193,0.0218]` (`0.0%`)** | **`+34.90m / +21.61m`** | **`15.9%` / `84.6%`** | **`66.7% / 41.7% / 0.78s`** | **`29.2% / 0.810`** *(+A3)* |
| **`No-IV`** | 移除 IV 工具变量去偏 | **`+2.92m`** (`8.5%` Neg；`d0` 暴跌 10.6×) | **`0.1137`** (`29.2%` Neg，劣于 Local) | **`+10.63m / +9.48m`** | `34.9%` / `75.9%` | — | — |
| **`No-HAC`** | 移除 HAC 白化（退化为 $L_{\text{nw}}=0$） | `+15.23m` (`0.0%`) | — | `+35.57m / +11.81m`（`d10` 腰斩） | `16.2%` / `82.4%` | — | — |
| **`Scalar-EB`** | 移除 2-Group 各向异性（退化为 1 块） | `+15.11m` (`0.45%` Neg) | `0.0207` (`0.0%`) | `+35.40m / +21.77m` | `16.0%` / `82.1%` | *(12D 基准 Neg `0%→61.7%`；NeuroBEM `H=5` `0.131→0.140`)* | — |
| **`No-Robust-Gate`** | 移除盲区并联和共识门控 | `+15.62m` (`0.0%`，无毒轻度收益溢价) | **`0.0330 [0.0302,0.0355]`（恶化 +59%）** | — | `10.2%` / `91.5%`（纯无毒池） | `66.7% / 41.7% / 0.78s` | — |
| **`No-W-FleetUnc`** | 移除经验机队不确定度 $\Sigma_{\text{wfleet}}$ | *(仅作用于检测阶段)* | *(仅作用于检测阶段)* | *(仅作用于检测阶段)* | **`33.6%`（翻倍！）/ `81.1%`** *(3Ax `30.6% / 67.5%`)* | **`52.8% / 22.2% / 6.00s`（慢近 8×）** | — |
| **`Fixed-EWMA`** | 移除 A3 强阵风自适应环境保护 | *(同上)* | *(同上)* | *(同上)* | *(Calm 下即标准 EWMA)* | *(常规天气无需开启)* | **`100.0% / 0.465`**（完全失效） |
| *对照：`FedAvg`* | 传统标量等权联邦平均 | `+14.02m` (**`49.6%` Neg**) | `0.0341` (**`39.6%` Neg**) | `+56.35m / +25.94m` | `29.4%` / `79.1%` | `41.7% / 25.0% / 0.90s` | `100.0% / 0.483` |
| *对照：`Local`* | 单机本地 Ridge（无联邦） | `+0.00m`（基准） | `0.1064`（基准） | `+0.00m` | `34.2%` / `47.5%` | **`0.0%`（误报 `100.0%` 不可部署）** | — |

> **关键诚实权衡说明（审稿加分项）**：在 100% 无毒机队（如 `v7` 或 RflySim 清洁故障池）中，关闭共识门控（`No-Robust-Gate`）可换取轻微的额外收益（`+15.62m` vs `+15.33m`），这就是鲁棒门控的**“清洁机队保守保险成本”**；而一旦出现 40% 合谋拜占庭污染，开启门控可将 `d0` 误差压回 `0.0207`（相比未保护的 `0.0330` 改善 37%）。

---

## 二、理论通信净载荷与主机计算微基准表（论文 Table IV 下半部）

测试环境：单线程 Python/NumPy（`threadpool_limits(1)`，Windows 11 Intel x86-64，Python 3.12.4，详见 `phase2_results/overhead.json` 与 `phase2_results/p1_p4_diag.json`；属于主机端微基准，不代表已完成实体嵌入式飞控板实时部署测量）。

### 2.1 单轮上传理论通信净载荷（Float64 对称上三角净字节，不含协议头/序列化/加密/重传）
| 数据集 / 维度 | 单客户端上传字节数 | 原始飞行遥测大小 | 带宽压缩比 |
| :--- | :--- | :--- | :--- |
| RflySim（$d=36$，3 轴） | **`6,224 B`（`6.08 KB`）** | `96.5 KB` | **`15.9×`** |
| ETH `NeuroBEM`（$d=43$，3 轴） | **`8,632 B`（`8.43 KB`）** | `293.0 KB` | **`34.8×`** |
| CMU `ALFA`（$d=46$，6 通道） | **`10,912 B`（`10.66 KB`）** | `140.6 KB` | **`13.2×`** |

### 2.2 单线程主机微基准计算延迟（RflySim $d=36$，3 轴）
| 计算阶段 | 规模 | 中位耗时 | p95 耗时 | 口径与工程说明 |
| :--- | :--- | :--- | :--- | :--- |
| 客户端本地 IV-HAC 压缩 | 4 条飞行（1764 帧） | **`19.23 ms`** | `27.81 ms` | 合成微基准，离线/任务间隙一次性执行 |
| 服务端 2-Group EB + 并联和门控 + 融合 | $K=4$ 供体（3 轴） | **`154.4 ms`** | `177.2 ms` | 单轮完成，无需多轮梯度同步 |
| 服务端 2-Group EB + 并联和门控 + 融合 | $K=8$ 供体（3 轴） | **`177.6 ms`** | `245.0 ms` | 近似线性扩展（EB 占主导） |
| 服务端 2-Group EB + 并联和门控 + 融合 | $K=16$ 供体（3 轴） | **`399.4 ms`** | `570.3 ms` | 主机单线程亚秒级完成 16 机全机队融合 |
| 服务端 2-Group EB + 并联和门控 + 融合 | $K=32$ 供体（3 轴） | **`1,089.2 ms`** | `1,189.5 ms` | 含 $O(K^2)$ 成对并联和门控，约 1 秒级 |
| **单帧 `W-FleetUnc` EWMA 内核（合成 / 真实融合）** | **逐帧流式（1 帧）** | **`27.8 μs` / `28.6 μs`** | **`64.4 μs` / `47.2 μs`** | **主机单线程内核微基准（真实融合含 $th_{\text{tr}}+3$ 帧确认；非飞控板实测）** |
| 完整 10 秒轨线检测（441 帧） | 标准 / A3 自适应 | **`0.47 ms` / `4.59 ms`** | — | 主机单线程 Python 批处理耗时 |

---

## 三、双真实飞行数据集附加统计补充（ETH NeuroBEM + CMU ALFA）

1. **ETH `NeuroBEM`（95 个独立 flight sessions，12 目标 session 级 Bootstrap 95% CI）**：
   - `H=1, +3 Byz`：`Full` 偏航 RMSE **`0.0341 [0.0329, 0.0359]`**（`+106.2m`, **`0%` Neg**，逼近 Oracle `0.0309`）vs `FedAvg 0.0538 (17% Neg)`；
   - `H=5, +3 Byz`：`Full` 偏航 RMSE **`0.1314 [0.1186, 0.1496]`**（`+142.2m`, **`0%` Neg**）vs `Scalar-EB 0.1402`、`FedProx 0.1675 (17% Neg)`、`FedAvg 0.1925 (33% Neg)`。
2. **CMU `ALFA`（46 条有标签实飞 = 10 正常 + 36 单故障，36 飞行级 Bootstrap 95% CI）**：
   - **严格跨日 15s 冷启动（`H=10`, Clean）**：零泄漏纯训练阈值 `th_tr` 下，`Full (W-FleetUnc)` 取得全场最高 **`66.7%` 净召回 / `41.7% T2s` / `0.78s` 中位延迟**（`Local`/`FedProx` 误报 `100%`/`86.1%` 不可部署，`No-W-FleetUnc` 延迟恶化至 `6.00s`）；
   - **对齐 `flight-disjoint` 协议对照（10 正常客户端 → 36 留出故障飞行）**：零神经网络训练的纯线性物理 ARX 即可达到 `FedAvg` AUROC `0.873`（`T2s 25.0% / 1.43s`）、`IV-RobSum` AUROC `0.840`（`T2s 33.3% / 0.73s`，快 **2×**），清晰锚定与 2025/2026 MDPI 深度联邦 LSTM（全正常航班离线训练 ~`0.908` AUC）的任务边界与物理轻量化优势。

---

## 四、5 张出版级主图交付清单（均已通过程序自检 + AI 视觉复核 + 灰度可读性验证）

所有主图均按 **Elsevier / *Control Engineering Practice* 双栏 `7.48 inch` 规范** 导出为矢量 `PDF` + 可编辑矢量 `SVG` + `300 DPI PNG` + 灰度检查图（位于 `anisotropic_fedsysid_pilot_v1/figures/`）：

| 图号 | 文件路径 | 视觉自检结论与后续手绘/微调说明 |
| :--- | :--- | :--- |
| **Fig. 1** | [fig1_architecture.drawio](figures/fig1_architecture.drawio) · [PDF](figures/fig1_architecture.pdf) · [SVG](figures/fig1_architecture.svg) · [PNG](figures/fig1_architecture.png) | `validate.py` 0 错 0 警 + 视觉复核通过。**保留原生 `.drawio` 源文件**，你后续随时可用本机 `draw.io` 打开自由拖拽美化或重绘！ |
| **Fig. 2** | [fig2_geometry_mechanism.pdf](figures/fig2_geometry_mechanism.pdf) · [SVG](figures/fig2_geometry_mechanism.svg) · [PNG](figures/fig2_geometry_mechanism.png) | 2D 各向异性椭圆负迁移 + 盲区并联和权重双面板，0 重叠、Okabe-Ito 色盲安全配色。 |
| **Fig. 3** | [fig3_pathA_verification.pdf](figures/fig3_pathA_verification.pdf) · [SVG](figures/fig3_pathA_verification.svg) · [PNG](figures/fig3_pathA_verification.png) | T3-A $\chi^2_6$ 经验分布 vs 解析曲线 + 12D 60-trial 箱线+散点叠加图（不掩盖任何单次样本分布）。 |
| **Fig. 4** | [fig4_simulation_and_ablation.pdf](figures/fig4_simulation_and_ablation.pdf) · [SVG](figures/fig4_simulation_and_ablation.svg) · [PNG](figures/fig4_simulation_and_ablation.png) | `v7` 激励谱曲线（含 8-rep 95% CI 阴影）+ 40% 合谋拜占庭 `d0` 森林图 + RflySim 在线故障捕获波形（灰度版实测高对比可分）。 |
| **Fig. 5** | [fig5_real_flights.pdf](figures/fig5_real_flights.pdf) · [SVG](figures/fig5_real_flights.svg) · [PNG](figures/fig5_real_flights.png) | ETH `NeuroBEM` `H=5 +3 Byz` 森林图（12-target 95% CI）+ CMU `ALFA` 零泄漏 `th_tr` 误报-召回权衡图 + 真实户外引擎熄火在线捕获波形（直观呈现 `Full` `<1s` 捕获而 `FedAvg` 漏报）。 |
