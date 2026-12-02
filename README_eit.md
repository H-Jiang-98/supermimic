# EIT 训练

EIT 默认使用 v9 的 x/y/yaw 外源观测。v8 航向观测可通过 `train_eit_v8.toml` 显式选择。两个版本均支持 gt、mean 和 belief，续训时从 checkpoint 读取策略版本。[v8 训练说明](docs/eit_v8.md) · [评估说明](README_eval.md)

## EIT v9 平面定位

在 `train_eit_v9.toml` 的 `[paths]` 下设置训练环境、数据集与输出目录，然后运行：

```bash
.venv/bin/python -m supermimic.scripts.launch_eit --config train_eit_v9.toml
```

v9 在 MuJoCo 采集中模拟世界系根部 x、y、yaw 定位。三个分量同时到包，默认使用 0.2–2 Hz 的逐 episode 频率、随机相位和 25% 整段缺测概率。每个环境逐包独立均匀抽取位置标准差 `xy_std`（默认 0.01–0.09 m）与航向标准差 `heading_std`（默认 0.02–0.20 rad）。x、y 两轴共用该包的位置标准差，各分量的高斯噪声独立。标量或单值列表表示固定标准差。本体校正之后，滤波器联合融合有效的位置和航向；机身纵轴接近竖直导致航向不可用时，仍可校正位置。协方差拟合使用 replay 中实际记录的包。策略想象从已融合的后验出发，每个 replay 起点展开一条轨迹。每步用世界模型的均值预测头推进模拟状态。mean 和 belief 策略的滤波器使用学习到的过程协方差 Q，并用带噪本体观测校正后验。旧训练参数 `samples=1` 可省略。v9 的初始化和续训 checkpoint 使用独立的版本号。

训练 TOML 的 `[training]` 支持 `external_measurement_hz = 2.5`（固定频率）或 `[0.5, 5.0]`（每个回合在区间内按对数均匀分布抽取）。频率范围为 0–50 Hz，0 关闭外源包。可变区间的下界必须大于零。旧 checkpoint 续训时沿用已保存的标准差和历史频率采样规则。要让每个回合都按设定频率收包，请同时设置 `heading_dropout_probability = 0.0`。v8 仅调度 yaw，v9 的 x/y/yaw 共用一次调度。已有 TOML 的 `heading_min_hz`、`heading_max_hz` 仍可使用。

固定频率评估沿用 tracking 入口。评估预设 `eval_eit_tracking_v9.toml` 读取相同训练预算的 v9 GT、mean、belief 残差策略，路径与训练预设对应。主训练预设默认只启用 belief；生成配对评估权重时启用三个方法。运行以下命令可在 0、0.1、0.2、0.5、1、2、5 Hz 下检查两个动作片段，生成跟踪和后验报告：

```bash
.venv/bin/python -m supermimic.scripts.eval_eit_tracking_v8 posterior --config eval_eit_tracking_v9.toml --pilot
```

评估从 checkpoint 读取观测模式与噪声。v9 报表中 `heading_hz` 表示整个定位包的频率，`packets.csv` 给出实际位置融合数及校正前后的平面距离 RMSE（米），`packet-update.csv` 给出航向校正前后的误差（度）。

## EIT v9 续训

以 `belief_reward_tuning` 实验为例。原训练进程退出后，在远端 `supermimic` 仓库根目录运行以下命令，从最近保存的 `training.pt` 恢复，并继续写入原目录。

```bash
source ../env.sh
experiment=eit_v9_Lafan_h32_belief_reward_tuning_4096envs_compact_cov
variant=belief-residual-lambda-1-covjac-on-policyjac-off
run_dir="$SUPERMIMIC_LOG_ROOT/$experiment/seed2027/$variant"

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 WANDB_MODE=offline \
  .venv/bin/python -m supermimic.scripts.train_eit \
    --resume "$run_dir/training.pt" --output "$run_dir" \
    --motion-file "$SUPERMIMIC_DATA_ROOT/motions/*.npz" \
    --device cuda:0 --seed 2027 --policy-cuda-graphs \
    --env.sim.mujoco.iterations 20 --env.sim.mujoco.ls-iterations 50 \
    --max-iterations 50000
```

`--max-iterations` 是每个环境的累计目标步数，包含已完成的步数。中断后继续到原目标用 `50000`，已跑满 5 万步再训 3 万步则改为 `80000`。
