# federated_sysid_pilot_v2

[中文实验报告](实验报告.md) · [实验条件和主结果](results/test_cells.csv) · [核验结果](results/verification.json)

## 复现

在 Windows PowerShell 中进入本目录，运行 `./run.ps1`。脚本在本目录的 results 下生成仿真、训练、统计和图表，随后重建留出预测并核对指标。要保留本次的计时与已有结果，可把本目录的 py、cpp、ps1 文件复制到一个新目录运行。只从已有结果重画图用 `python -B figures.py`，只核验用 `python -B verify.py`。

使用 Windows 64 位 Python 3.12、MinGW g++（本次为 15.2.0），依赖 numpy、pandas、threadpoolctl、matplotlib。要求 python、g++ 在 PATH，本机 RflySim 安装目录默认为 D:/PX4PSP，可设置 RFLY_ROOT。native.py 校验本地 Exp1_MinModelTemp 生成源码 ZIP 的固定 SHA256 并在临时目录编译。运行不读取 v1 实验数据或原大创数据。Simulink 生成器版本和安装包入口固化在源码归档及 results/schema.json 中。

## 读取结果

| 文件 | 内容 |
|---|---|
| devices.csv、schema.json、probe.csv、probe.npz | 全部变参、固定参数追溯、信号列顺序与同输入响应。其余参数由归档模型构造器和 plant.cpp 唯一定义 |
| flights.csv、telemetry.npy、references.npy | 飞行 ID 对应两个数组的第 0 维。每段 350 帧。清单含设备、任务、数据角色、两种种子、配对组和飞行包线 |
| training_roles.csv、cases.csv | 每个设定训练飞行的准确归属、预算、计时与数值等价检查 |
| excitation.csv | 按训练数据块保存四维控制协方差、完整谱、最小特征值、条件数、熵有效秩，以及标准化 35 维回归量的谱与数值秩 |
| coefficients.npz | 键为 case。数组形状为 5 × 36 × 3。模型顺序取 fit.py 中的 METHODS，系数依次为截距、五帧陀螺、五帧混控前控制，每类从当前到最早 |
| predictions、prediction_index.npz | 每设定一个 float32 数组，顺序为 Local ARX、Federated SS、Personalized ARX、Weighted ARX。随后三维为留出飞行、预测时刻、预测轴。集中式输出另由独立系数精确重建。origin+5 为应验帧 |
| per_flight.csv | 所有验证、测试飞行的三个分轴 MSE。每轴 RMSE 取该列平方根，三轴 RMSE 取三列平均后开根号。flight 和 case 回连原始记录 |
| test_cells.csv、test_tasks.csv、test_seeds.csv | 每个条件的全部五种模型及分轴 RMSE、相对本地改善、逐任务及逐训练重复结果。validation 前缀为独立验证 |
| intervals.csv、contrasts.csv、interaction.csv | 两层配对抽样结果、方法与供体对比、动力学高低档差和跨激励的差中之差。negative_seeds 为该条件中出现退步的训练批次数 |
| negative_cases.csv、figures/ | 全部负迁移设定及四套 PNG/SVG 图 |

以上输出均在 results/。窗口保留索引 54 至 344（含），预测未来 5 帧。三轴单位 rad/s；百分比改善为 100 × (1 − 方法 RMSE / 参照 RMSE)。表中重复、窗口和共用的测试飞行应按报告所述成组统计。
