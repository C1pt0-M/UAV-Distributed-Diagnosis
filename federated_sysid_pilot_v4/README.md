# 联邦系统辨识 v4

[中文报告](实验报告.md) · [冻结设计](protocol.md) · [复核](results/verification.json)

Windows PowerShell 运行 `./run.ps1`。Python 3.12 环境需 numpy、pandas、matplotlib、scipy、scikit-learn 和 threadpoolctl，g++ 需在 PATH。RFLY_ROOT 默认 D:/PX4PSP，native.py 校验安装包中模型源码归档的 SHA256。脚本会覆盖本目录 results，再次运行可先复制源码到新目录。只重绘用 `python -B figures.py`。

simulate.py 生成独立的 train、devref、test 遥测数组和控制参考，flights.csv 通过 split 和 row 对应各数组。train.py 从 train 生成模型与特征，只从 A、B 的 devref 生成开发标签。decision_lock.json 保存决策相关文件的哈希。evaluate.py 先检查哈希再读取 test 并比较。verify.py 独立重建概率和测试窗口输出，核对各设定逐飞行评分。

results/devices.csv、probe.csv、probe.npz 给出物理配置、同指令开环响应。members.csv 记录每案例的训练来源。base_coefficients.npy 为案例 × 四种基础模型 × 36 × 三轴。actions.npy 为案例 × 六种选择策略 × 三轴，True 表示选择直接共享系数，False 表示选择本地系数。方法顺序见 train.py 的 METHODS。每次预测以当前及四帧历史的三轴陀螺、四通道混控前指令计算增量，加当前观测，还原未来角速度。每段索引 54 至 344 为发出预测的时刻，未来第五帧为应验时刻。

per_flight_mse.npy 按案例、方法、测试飞行、轴保存，test_index.npz 给出各设备对应的测试飞行 row。utility.csv 汇总按方向的收益、最差设定和负迁移数；cells.csv 与 tasks.csv 含每个 Cm、剂量和任务的分轴结果；case_metrics.csv 保留全部案例。risk_metrics.csv 的正类是直接共享有害，fn 为漏放有害更新，fp 为拒绝有益更新。概率、特征名、标准化参数和风险模型系数可在 probabilities.npy、features.npy 和 risk_models.json 中复查。
