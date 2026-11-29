# EIT v8 航向测量频率评估

航向测量频率为 0、0.5、2、5 Hz。表中轨迹数按实际执行的独立轨迹计，GT 基线跨频率复用。

| 训练组 | 评估 | 动作数 | 评估种子数 | 轨迹数 | 结果 |
|---|---|---:|---:|---:|---|
| GT、Mean、Belief 各 5k 步 | full | 40 | 16 | 8,320 | [频率图](three_methods_5k/full/tracking-by-frequency.png) · [指标表](three_methods_5k/full/tracking.csv) · [完整报告](three_methods_5k/full/report.json) |
| GT、Mean、Belief 各 5k 步 | pilot | 2 | 1 | 26 | [频率图](three_methods_5k/pilot/tracking-by-frequency.png) · [指标表](three_methods_5k/pilot/tracking.csv) · [完整报告](three_methods_5k/pilot/report.json) |
| GT、Mean λ=0、Belief λ=0 各 50k 步，Belief λ=1 为 30k 步 | full | 40 | 16 | 10,880 | [频率图](merged_50k_30k/full/tracking-by-frequency.png) · [指标表](merged_50k_30k/full/tracking.csv) · [完整报告](merged_50k_30k/full/report.json) |
| GT、Mean λ=0、Belief λ=0 各 50k 步，Belief λ=1 为 30k 步 | pilot | 2 | 1 | 34 | [频率图](merged_50k_30k/pilot/tracking-by-frequency.png) · [指标表](merged_50k_30k/pilot/tracking.csv) · [完整报告](merged_50k_30k/pilot/report.json) |

每份报告还附有配对比较（`paired.csv`）、逐轨迹指标（`episodes.csv`）和评估配置及 checkpoint 摘要（`manifest.json`）。

## 合并实验的后验校准与里程计

每档使用同一组动作和噪声种子。世界系 x、y 保留初始位置误差；yaw 在有效航向包到达时获得直接测量。

| 评估 | 在线估计轨迹 | 可观分量 | 世界系 x/y/yaw | 里程计 |
|---|---:|---|---|---|
| full | 10,240 | [校准图](merged_50k_30k/full/posterior-odometry/calibration-observable.png) | [校准图](merged_50k_30k/full/posterior-odometry/calibration-xy-yaw.png) | [漂移图](merged_50k_30k/full/posterior-odometry/odometry.png) · [指标表](merged_50k_30k/full/posterior-odometry/odometry.csv) |
| pilot | 32 | [校准图](merged_50k_30k/pilot/posterior-odometry/calibration-observable.png) | [校准图](merged_50k_30k/pilot/posterior-odometry/calibration-xy-yaw.png) | [漂移图](merged_50k_30k/pilot/posterior-odometry/odometry.png) · [指标表](merged_50k_30k/pilot/posterior-odometry/odometry.csv) |

## 同训练步数的 Belief NLL 扫描

五个 λ 在四档航向频率下的 12,800 条配对轨迹。[正式结果与解读](belief_nll_sweep_30k/README.md) · [相对 λ=0 的变化](belief_nll_sweep_30k/full/lambda-comparison/lambda-vs-zero.png)
