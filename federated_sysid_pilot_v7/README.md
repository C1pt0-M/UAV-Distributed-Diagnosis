# v7 供体选择与收益预测

[中文实验报告](实验报告.md) · [主实验协议](protocol.md) · [全部方法及三个候选池](results/comparison.csv) · [图](results/overview.png)

在本目录副本运行 `.\run.ps1`。脚本在副本内重建 results。环境为 Windows x64、Python 3.12、NumPy、pandas、SciPy、scikit-learn、threadpoolctl、Matplotlib 和 MinGW g++。native.py 校验原 RflySim 生成模型压缩包的 SHA-256，默认安装目录 D:/PX4PSP，也可设 RFLY_ROOT。原模型的生成代码和旧 v4 系数的来源沿用 v6，本实验没有读原大创封存的测试数据。

## 文件索引

- config.py、plant.cpp、simulate.py 和 results/devices.csv、flights.csv 给出动力学、控制器、轨迹角色和种子。train、reference、test 三个 NPY 是遥测，*_refs.npy 是控制器任务参考。各数组行号由 flights.csv 中的 split、row 定位。
- cases.csv 中 case 也是 weights.npy、baseline_scores.npy、features.npy、scores.npy 第一维下标。训练飞行按目标设备、local、rep、dose，或供体设备、relation、rep、对应剂量（rich=100、no_yaw=0）关联。每种角色取四段。
- weights.npy 次维依次为本地、等权共享、固定个性化、目标整飞行交叉验证选权的 Xin WLS；后两维为 36×3。basis 与轴顺序见 arx.design。baseline_scores.npy 为 case × 三轴 × [互补度、负 MMD²、Xin 的 CV 改善、源先验 IF、v4 有益概率、该轴优选 q]。scores.npy 的八个分数名位于 decide.SCORES。连续收益标签（rad/s）在 dev_gain.csv。
- estimators.json、kernel.json、calibration.csv、decisions.csv、decision_lock.json 保存主模型、拒绝界和首次测试评分前锁定的决策。chosen 保存所有并列首位案例编号，随机和固定个性化给出全体编号以取等权期望。
- test_flight_mse.npy 按留出案例、完整测试飞行、四种迁移操作、三轴索引；test_index.npz 给出案例 ID 及不同目标的测试飞行行号。test_candidates.csv 有三轴测试收益及对应预测。group_results.csv 是每组每决策的实际结果。comparison.csv 汇总全池、丰富偏航和无主动偏航池；device_dose.csv 保留设备与激励档。
- candidate_metrics.csv、paired.csv 分别为候选级相关性/回归误差与配对的 v4 平均收益优势区间。supplement.csv、v4_top_personal.csv 和 uncertainty.csv 是补充对照。uncertainty_actions.csv 保存候选相关的预测误差尺度、扣减量及拒绝决定。
- 其余方法复核边界、单位与指标定义见中文报告。IF_prior 表示一阶源参数先验影响对照；Ping 原版 IF-MTI 的逐式复现仍待核对原文。
