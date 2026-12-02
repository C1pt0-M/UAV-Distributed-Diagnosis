# federated_sysid_pilot_v1

[中文实验报告](实验报告.md) · [主比较](results/test_models.csv) · [逐设定收益及损失](results/transfer_cases.csv)

## 一键复现

Windows PowerShell 中进入本目录，运行 `./run.ps1`。脚本依次重新编译动力学、生成飞行、训练并评估、生成图表、核验所有留出预测，覆盖本目录 results。保留当前运行记录时，请将脚本、plant.cpp 放入另一个新目录再运行。原大创仓库和 RflyMAD 日志都不是输入。

本次使用 Python 3.12.4、MinGW g++ 15.2.0、NumPy 2.5.1、pandas 2.3.1、SciPy 1.17.0、Matplotlib 3.10.8、threadpoolctl 3.6.0。Python 和 g++ 需在 PATH。默认 RflySim 安装目录为 D:/PX4PSP，可通过 RFLY_ROOT 环境变量指定。脚本检查生成源码压缩包 SHA256，读取本地安装文件，在临时目录编译，保留原厂源码。仅重算统计与图表可执行 `python -B analyse.py`。独立核验执行 `python -B verify.py`。

## 输入和输出

- simulate.py 和 plant.cpp 固定所有设备参数、控制器、混控、参考生成器和随机种子。results/clients.csv 的六列替换原生构造器中的对应物理参数，剩余完整配置由 results/provenance.json 中锁定的源文件以及 plant.cpp 给出的初值确定。probe.npz 保存开环同指令响应。
- flights.csv 的 id 对应 telemetry.npy 的第一维。其后两维是 350 个发布时刻和 15 个信号，列顺序见 provenance.json。flights.csv 记录任务、设备、轨迹和传感器种子、关联组和数据角色。同一任务测试组横跨机型，Bootstrap 时共享抽样。训练重复使用各任务互斥的前后八段。
- fit.py 中 METHODS 固定七个模型的轴顺序。cases.csv 定义主矩阵及其派生条件。training_roles.csv 中每条 case、role、flight 可回查确切训练来源。集中式及联邦按所有参与方的窗口数加权，每段有相同的有效长度。
- coefficients.npz 的键为 case，每组形状为 7 × 36 × 3。系数行依次为截距、从当前至四帧前的三轴观测、从当前至四帧前的四路控制。控制先减 [0,0,0,.55]，再除 [.05,.05,.05,.2]。Persistence 的增量系数为全零。每个模型预测增量后加当前观测。
- predictions/<case>.npz 中 flight_id 定位验证或测试飞行，origin 是预测发出时刻的零基索引。prediction 维度顺序为模型、飞行、发出时刻、三轴；future_rate 是五帧后的观测。存档用 float32，拟合和指标计算均用 float64。
- excitation.csv 保存每个运行条件的四维控制协方差矩阵及完整特征谱。per_flight.csv 保存每次完整飞行的分轴 MSE、三轴 RMSE。validation_* 与 test_* 由数据分区分别计算。paired_contrasts.csv 是分任务成组配对区间，transfer_cases.csv 含负迁移设定。图表有 PNG、SVG 两种格式。
- 论文候选结论以报告指定的主比较为准。180 行实验设定共享测试数据；用于统计的独立测试单位是 24 个轨迹关联组。下游使用时请保留这种配对关系。
