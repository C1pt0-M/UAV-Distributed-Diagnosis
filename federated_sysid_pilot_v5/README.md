# 联邦系统辨识 v5

[中文实验报告](实验报告.md) · [主实验协议](protocol.md) · [逐设备预测结果](results/device_performance.csv) · [逐设备风险识别](results/device_risk.csv)

## 一键复现

Windows x64，Python 3.12.4，g++（MinGW）在 PATH。实验环境为 NumPy 2.5.1、pandas 2.3.1、SciPy 1.17.0、scikit-learn 1.7.1、Matplotlib 3.10.8、threadpoolctl 3.6.0。RflySim 安装根目录默认为 D:/PX4PSP，可通过环境变量 RFLY_ROOT 指向同版安装。native.py 校验 MulticopterModel.zip 的 SHA-256，并使用其中的生成代码编译模型；本目录附有本次使用的包装代码及编译产物。

在本目录的独立副本中运行以下命令。脚本将在该副本的 results 目录重建数据与评估。v4 分类器已随目录保存，脚本校验其 SHA-256。无需原大创仓库、联网或 GPU。

~~~powershell
.\run.ps1
~~~

复用已生成的飞行及冻结预测时，可单独运行 python -B evaluate.py、python -B operating_points.py、python -B figures.py、python -B verify.py。前者会验证训练产物的哈希。补充阈值仅根据开发标签选择，未纳入主阈值 0.5 的结果。

## 数据与结果索引

| 文件（results/） | 内容 |
|---|---|
| devices.csv、flights.csv | 完整参数配置，逐段飞行的设备、数据角色、任务、幅度、种子和数组行号 |
| train/reference/test.npy 及对应的 *_refs.npy | 每段 350 帧，前者为原始遥测（列序见 native.COLUMNS），后者为横滚、俯仰、偏航和高度的任务参考 |
| cases.csv、members.csv | 案例的目标、供体、激励条件，以及两端训练飞行的行号 |
| features.npy、development_labels.csv、rules.json、probabilities.csv、lock.json | 训练特征、开发监督、规则参数、每案例风险概率与测试前锁定哈希；冻结的旧模型见根目录 v4_models.json |
| coefficients.npy | 按 case 行号索引，本地/共享/个性化三套 36×3 系数；分轴开关按 probabilities.csv 和阈值选择列 |
| test_cases.csv、cells.csv | 每案例风险标签、各策略偏航 RMSE，以及按设备对和剂量汇总的结果 |
| per_flight_mse.npy、test_index.npz | 每案例、方法、完整测试飞行、轴的 MSE；方法顺序见 verification.json，各目标对应的 60 个测试行号见 npz |
| device_performance.csv、device_risk.csv | 各方法每台设备及合并的整体与分轴 RMSE、风险混淆矩阵、ROC-AUC、AP 和 Brier 分数 |
| thresholds.csv、development_thresholds.csv、development_cutoff_test.csv | 固定阈值扫描，以及开发组另定阈值时的敏感性分析 |
| paired.csv、single_factor.csv | 配对相对 RMSE 改善及 95% 区间，单参数供体相对同参数供体的收益变化 |
| figures/、verification.json | 报告图、锁定与数值复核摘要 |

预测重建使用 arx.design 与 coefficients.npy。对指定飞行先得到三轴增量，按需要拼接共享与本地偏航列，再加上同帧原始角速度。风险分类的正类为直接共享有害；tn 表示接纳有益，fp 表示误拒有益，fn 表示放行有害，tp 表示拦下有害。no_yaw 表示供体无主动偏航，rich 表示供体具有完整偏航任务幅度。
