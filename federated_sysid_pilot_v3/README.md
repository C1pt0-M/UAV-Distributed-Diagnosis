# 联邦系统辨识 v3

[中文实验报告](实验报告.md) · [因素和设备路由](results/routes.csv) · [各条件结果](results/cells.csv)

## 运行与复核

在本目录运行 `./run.ps1`，按顺序重新编译 RflySim 模型、生成新飞行、拟合、统计、绘图和独立核验。脚本覆盖本目录 results。需要保留本次计时或比较两次运行时，可将本目录的 Python、C++、PowerShell 脚本复制到新目录后运行。依赖 Windows 64 位 Python 3.12、MinGW g++、numpy、pandas、matplotlib、threadpoolctl。默认模型安装在 D:/PX4PSP，可用 RFLY_ROOT 指定其他目录；native.py 锁定生成源码归档 SHA256。运行数据不依赖原大创仓库、v1 或 v2。

## 试验单位和参数

目标 A 是上一轮基准机，B 是按安装包端点构成的新目标。给每个目标配同动力学独立供体、三个单因素的低中高差异供体、三因素同时变化的低中高供体。两台目标使用相同的相对参数变化。精确值在 devices.csv 中；routes.csv 指定目标、供体与因素。目标训练幅度为 0%、5% 至 25% 每 2.5 个百分点、100%；供体固定为 0% 或 100%。每个条件八个独立训练批次，单客户端四段完整飞行。训练、验证和测试的新种子命名空间互不重叠。跨设备和激励处理共用种子属于成组配对设计。

## 查找数据

结果文件均位于 results。

| 文件 | 如何读取 |
|---|---|
| schema.json、devices.csv、routes.csv、probe.csv、probe.npz | 信号列顺序、参数来源、完整变参和开环探针。剩余常量由固定归档模型构造器和 plant.cpp 确定 |
| flights.csv、telemetry.npy、references.npy | flight 对应两个数组的第 0 维。每次独立仿真 350 帧，种子、组、工况、角色和分区在清单内 |
| cases.csv、training_roles.csv | case 从零开始；target、factor、level、dose、relation、rep 定位一个运行。可回查各次训练的准确飞行 ID、通信和计时 |
| coefficients.npy | case × 方法 × 36 × 3。模型顺序为 Local ARX、Centralized ARX、Federated SS、Personalized ARX、Weighted ARX。截距后依次为五帧三轴陀螺和五帧四路控制，各自从当前到最早。控制按 v2 常数缩放 |
| per_flight_mse.npy、heldout_index.npz | case × 方法 × 目标机留出飞行 × 轴。留出飞行顺序由 heldout_index 中 A 或 B 的 flight ID 给出，含验证和测试。全轴 RMSE 对三列 MSE 求平均后开根号 |
| cells.csv、seed_metrics.csv、task_errors.csv、negative_cases.csv | 验证及测试汇总、每个独立训练批次的测试结果、各任务分轴 RMSE，以及总体或偏航指标变差的全部案例 |
| intervals.csv、paired_contrasts.csv、boundaries.csv | 相对本地的增益与点位区间，包括成组比较、换目标差异、相对同动力学供体的增益差、离散边界及所有负值点 |
| excitation.csv、figures/、verification.json | 四维输入协方差和完整特征值谱、35 维设计矩阵谱与数值秩、PNG/SVG 结果图、独立核验 |

例如 `python -B predict.py 0 case0_predictions.npz` 可从保存的系数和原始飞行重建设定 0 的全部逐窗口预测，输出包含真实未来陀螺值、方法轴、飞行 ID 和发出预测的索引。所有设定均可用同一命令导出。留出逐飞行平方误差用每段的二阶矩计算；verify.py 另行逐窗口显式预测，核对所有模型、案例和轴。

Bootstrap 按完整测试轨迹与独立训练批次进行，六种测试任务等权。读图时请区分总体 RMSE、偏航轴 RMSE、均值首次低于零和逐点区间上限低于零。不同设备、方法及剂量共享飞行参考，不能把条件数或窗口数作为独立重复次数。
