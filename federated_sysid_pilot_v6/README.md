# 联邦系统辨识 v6

[中文报告](实验报告.md) · [主实验协议](protocol.md) · [总览图](results/overview.png)

## 复现

在本目录的副本中用 PowerShell 运行 `.\run.ps1`，各阶段写入副本下 results。需要 Windows x64、Python 3.12、NumPy、pandas、SciPy、scikit-learn、threadpoolctl、Matplotlib 和可在 PATH 中调用的 MinGW g++。原 RflySim 多旋翼代码归档位置由 native.py 定义，可用 RFLY_ROOT 指定安装目录，默认为 D:/PX4PSP。编译前校验归档 SHA-256。v4 冻结风险模型随实验保存。重做分析且沿用现有飞行与决策文件时，可从 `python -B assess.py` 开始，再运行 checks.py、figures.py。

## 结果索引

| 文件（results/） | 内容 |
|---|---|
| devices.csv、flights.csv | 含控制器增益的配置表与飞行清单。alt 表示目标使用 0.12 增益。飞行主键为 split 和 row |
| train/reference/test.npy 及对应 *_refs.npy | 350 帧原始遥测和轨迹指令；遥测字段顺序见 native.COLUMNS |
| cases.csv、members.csv、coefficients.npy | 案例、两端训练飞行、Local/Full/Personal 三套 36×3 ARX 系数；每个 case 对应一行 |
| development_labels.csv、v4_models.json（根目录）、value_features.csv、value_models.json、value_scores.csv、value_lock.json | 开发标签、冻结风险模型、训练可见特征、单变量规则系数（均值、标准差、斜率、截距）、有益分数与双阶段决定、测试前哈希 |
| heldout_cases.csv | 每个留出目标–供体案例的训练分数、实际直接共享收益、偏航 RMSE、双阶段决定 |
| prediction.csv、auc_intervals.csv、donor_ranking.csv | 供体价值预测 AUC、AP、Spearman，配对区间及组内首选收益 |
| performance.csv、worst_cases.csv、paired.csv | 按设备/控制器/供体类型列出六种策略的整体和分轴 RMSE、负迁移、尾部损失、典型失败与双阶段配对区间 |
| matched_risk.csv、controller_check.json | 匹配开发接纳量的风险单关与控制器操纵核验 |
| per_flight_base_mse.npy、test_index.npz | 每个留出案例、60 个完整测试飞行、三套基础模型、三轴的 MSE；npz 给出案例及各目标的测试行号 |
| verification.json、overview.png | 测试数据独立性与数值复核摘要、报告图 |

原始记录支持逐点重建预测。使用 arx.design 生成 X，乘以相应案例系数得到未来 100 ms 角速度增量，再加上当前角速度。门控策略的横滚俯仰取 Full；偏航按规则在 Full/Local 间选择。
