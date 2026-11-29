# SuperMimic 评估与可视化

先完成 [环境安装](README.md#setup)，以下命令均在仓库根目录执行。
`play.py` 加载已有模型，在单个仿真环境中观察策略跟踪效果和世界模型预测，不更新权重。

v9 使用 `eval_eit_tracking_v9.toml` 评估 x/y/yaw 外源观测。v8 使用 `eval_eit_tracking_v8.toml` 评估航向，两者共用下方 tracking 入口。[训练与配置](README_eit.md)

## EIT v8 航向频率与 tracking performance

`eval_eit_tracking_v8.toml` 指定同一训练 seed 和步数的 GT、Mean、Belief residual checkpoint。默认从相同参考首帧开始，在 40 个 clip 和 16 个配对 seed 上分别测试 0、0.5、2、5 Hz 的绝对航向。物理参数、终止条件和动作后计分与 nominal tracking 一致。

```bash
.venv/bin/python -m supermimic.scripts.eval_eit_tracking_v8 --dry-run
.venv/bin/python -m supermimic.scripts.eval_eit_tracking_v8 run --pilot
.venv/bin/python -m supermimic.scripts.eval_eit_tracking_v8 run
.venv/bin/python -m supermimic.scripts.eval_eit_tracking_v8 report
```

| 方法 | 策略与跟踪误差输入 |
|---|---|
| GT | GT actor，使用 checkpoint 规定的逐帧扰动真值。每个场景运行一次，四档复用此轨迹。 |
| GT-Estimated | 冻结同一 GT actor，历史各帧改用该轨迹的 Mean 滤波后验，保留 GT actor 的 normalizer。 |
| Mean-in-Loop | Mean actor 和自身滤波后验。 |
| Belief-in-Loop | Belief actor 和自身滤波后验，FiLM 使用投影到当前跟踪误差空间的协方差。 |

在跟踪或后验评估 TOML 的 `[study]` 中设置 `external_measurement_hz = 7.5` 可只评估 7.5 Hz，也可写 `external_measurement_hz = [0, 2.5, 10]` 扫描多档。支持 0–50 Hz，影响 v8 的 yaw 或 v9 的整组 x/y/yaw。GT 轨迹只在最低档运行一次，各档共用；包含 0 Hz 时才计算相对无外源包的差值。改变频率列表请使用新的输出目录。单 checkpoint 入口 `eval_eit --config <文件>` 可读取同一字段的单一频率，启用后每个回合都按该固定频率调度；省略频率配置时沿用 checkpoint 的频率和缺测概率。评估标准差由 `[study]` 的 `heading_std`（默认 `[0.08]` rad）和 v9 的 `xy_std`（默认 `[0.05]` m）控制。双值列表按包独立均匀抽样，相同场景和 seed 共用抽样。批量排名可通过 `batch_eval_eit freeze --config <文件>` 冻结同一组设置。

正频率场景每条轨迹采用固定频率和随机初相，0 Hz 全程无包。各方法共享每个 clip/seed 的初始扰动、本体噪声、航向相位与标准化噪声，每帧读数使用该控制器自己轨迹的实际 yaw。每个有效包在本体更新之后、选动作之前融合一次。GT 的状态扰动使用独立随机流。

主报告在 `artifacts/eit-validation/tracking-v8/full/nominal/`。每档各方法覆盖 640 个场景，全套共 8,320 条实际闭环轨迹。`tracking.csv` 与 `tracking-by-frequency.png` 展示局部 MPJPE、高度、roll、pitch、机体系速度和全局根位置六项误差，以及整片成功率 SR 和完成率 CR 随航向频率的变化。图中阴影为 95% 区间，表中另列平均 Cost 和最差 10% Cost。误差按实际执行帧计算，包含失败步；成功率和代价按轨迹等权。`paired.csv` 给出方法间及相对各自 0 Hz 的配对差值，区间使用 2,000 次整 clip bootstrap。`episodes.csv` 每条实际轨迹一行。逐帧 NPZ、断点清单和运行时间保存在各频率子目录。

`--pilot` 在独立目录测试 walk 与 fall/get-up 各最多 32 步，报告会核对实际融合掩码及配对噪声；短程完成率只反映该前缀。可用 `run --heading-hz 2` 单独运行一档，所选档位完成后运行 `report` 汇总。默认每批最多 2,560 个环境，使用 `--num-envs` 调整。续跑请沿用同一容量。

v9 pilot 在融合前分别记录 XY 与航向是否可用。报告逐帧对照调度和这两项记录，能区分航向投影退化与应融合的观测被跳过。重新运行 `run --pilot` 会补跑缺少这些记录的旧 v9 轨迹。

噪声扫描需要显式指定 `--condition prior-2|prior-4|sensor-2|sensor-4`。每个条件单独跑四档，使用独立结果目录。prior 倍率作用于先验均值扰动和协方差平方根，sensor 倍率仅作用于本体噪声和滤波器本体测量标准差。各条件使用 checkpoint 的航向标准差及 GT 状态扰动。

## 旧 checkpoint 启动播放

编辑 [play_config.toml](play_config.toml)，填写自己的 W&B 用户名或团队名。例如固定使用 `v32`：

```toml
wandb_path = "YOUR_ENTITY/supermimic/91lwm1v7"
checkpoint = "v32" # 也可使用 v25 或 latest；配置文件默认 latest
motion_file = "data/motions/*.npz"
viewer = "viser"
initial_task = "motion"
```

```bash
uv run src/supermimic/scripts/play.py SuperMimic-GenCoord-G1 \
  --config play_config.toml
```

打开终端打印的 Viser 地址。任务名须与训练一致：广义坐标用
`SuperMimic-GenCoord-G1`，最大坐标用 `SuperMimic-MaxCoord-G1`。
`viewer = "native"` 使用本地窗口；`"auto"` 按是否有显示环境选择 native 或 viser。

**命令行显式参数 > TOML 文件 > 默认值**；TOML 用下划线，CLI 用连字符。
路径相对于启动目录，修改配置后需重启。临时换版本、只看一条动作：

```bash
uv run src/supermimic/scripts/play.py SuperMimic-GenCoord-G1 \
  --config play_config.toml --checkpoint v25 \
  --motion-file data/motions/run1_subject5.npz
```

`motion_file` 支持单个 NPZ 或 glob；CLI 中的 glob 要加引号。
省略该项时使用 run 关联的 motion artifacts，因此使用本地动作训练的 run 应显式填写路径。
完整参数见上述启动命令追加 `--help`。

## 旧策略的实体机器人和两个半透明机器人

以下是默认配色，实体指画面中的不透明模型，仍是仿真机器人。

| 外观 | 表示什么 | 状态如何产生 |
| --- | --- | --- |
| 不透明机器人 | 策略在物理仿真中的实际表现 | `actor.pt` 根据仿真观测输出动作，由 MuJoCo 推进，包含接触、碰撞等物理效果。 |
| 绿色半透明机器人 | 参考动作，表示要模仿的目标 | 直接显示当前 motion 帧的根部姿态和关节位置，不参与物理仿真。 |
| 蓝紫色半透明机器人 | 世界模型中的策略预测轨迹 | 从仿真状态初始化；同一个 actor 根据预测状态生成动作，再由 `world_model.pt` 递推下一状态。仅作为可视化叠加。 |

**实体与绿色的差异用于观察动作跟踪效果；实体与蓝紫色的差异用于观察世界模型闭环推演的偏离。**
两个策略分支分别根据自己的状态计算动作，动作可能不同，因此后一种差异包含预测与控制的累积影响，
不能直接当作“相同动作输入下的单步预测误差”。

`num_steps_rollout` 控制世界模型连续推演多少步后重新对齐仿真状态，默认 `1000000`；
仿真回合结束或手动重置时也会重新对齐。它不是播放总步数。
可调小此值观察短时预测；设为 `1` 时每步都从当前仿真状态重新开始预测。

Viser 常用控件：

- **Motion Clip**：选择动作，并从该动作的随机帧重置；每次观察的起点可能不同。
- **Play/Pause、Step、Reset Environment**：播放/暂停、单步、重置。
- **Task**：切换策略任务分支；只评估实际训练过的分支。`motion: 1, velocity: 0` 的 run 应使用 motion。

推演和预测配色见 [viewers.py](src/supermimic/scripts/viewers.py)；绿色参考模型由
[MotionCommand](src/supermimic/motion_command.py) 继承的 mjlab tracking 可视化绘制。
两种坐标表示均使用 `add_ghost_mesh()`；MaxCoord 预测按各跟踪刚体的位姿绘制。

## Run ID 与 checkpoint

`wandb_path` 格式为 `entity/project/run_id`。打开 W&B 运行页面，网址中
`/runs/91lwm1v7` 的最后一段就是 Run ID，与运行显示名称、checkpoint 版本号不同。

- `checkpoint = "latest"`：加载带 latest 别名的 model artifact。
- `checkpoint = "v25"`：固定加载该 run 输出的 v25；不存在或已删除时会报错并列出可用版本。
- 启动日志会打印实际加载的 artifact 名称；同一版本的 `actor.pt`、`world_model.pt` 一起加载，`critic.pt` 不用于播放。

本项目模型集合命名为 `model-<run_id>`。本地三个 `.pt` 是一套模型的组成部分，
每次保存会覆盖同名文件；远端按版本保存，清理规则保留最新 5 个版本、版本号为 25 倍数的版本，
以及带 alias 的版本。规则见 [wandb_artifacts.py](src/supermimic/utils/wandb_artifacts.py)。
旧 checkpoint 播放仍需 W&B run/config/artifact，不能直接把本地 checkpoint 目录填入
`wandb_path`；EIT 使用前述 `--eit-checkpoint`。

## 观察哪些指标

打开训练终端的 `View run at ...` 链接查看曲线：

| 指标 | 用途 |
| --- | --- |
| `Metrics/motion/error_*` | 检查位置、姿态、关节及速度的跟踪误差。 |
| `Train/*`、`Episode_Termination/*` | 结合回报、回合长度和终止原因判断稳定性。 |
| `Loss/*`、`Policy/*`、`Episode_Reward/*` | 查看世界模型学习、策略/价值函数及奖励分项。 |
| `Perf/*` | 查看训练吞吐与耗时。 |

这些是训练统计；`play.py` 用于交互观察，不自动生成跨动作的定量评估报告。
比较 checkpoint 时应固定 motion 和仿真设置，并观察多次重置，避免只比较某一次随机起点。
[benchmark.py](src/supermimic/scripts/benchmark.py) 测量仿真和世界模型的 steps/s，
不衡量跟踪精度；目前只加载 latest，使用首个关联 motion artifact，且不读取 `play_config.toml`。

## 仿真警告

在 `play_config.toml` 中调整对应参数后重启：

| 警告 | 参数 | 当前示例值 |
| --- | --- | --- |
| `broadphase overflow` | `[sim]` 的 `nconmax`：接触/碰撞候选缓冲区容量 | `256` |
| 约束数量超过 `njmax` | `[sim]` 的 `njmax`：约束容量 | 未显式设置；需要时可设 `1024` |
| `iterations limit reached` | `[sim.mujoco]` 的 `iterations`：求解器迭代上限 | `100` |
| `linesearch iterations limit reached` | `[sim.mujoco]` 的 `ls_iterations`：线搜索上限 | `50` |

未显式设置时，以上参数从 run 保存值回退到任务默认值；`nconmax` 额外保证至少为 `256`。
若仍报警，继续增大对应参数并检查机器人状态。更大的容量/上限会增加内存或计算开销，
不能保证所有状态都收敛；关闭打印也不会解决溢出。

### v8 后验校准与里程计

`python -m supermimic.scripts.eval_eit_tracking_v8 posterior` 使用
`eval_eit_posterior_v8.toml` 里的冻结权重，在 0、0.5、2、5 Hz 的同次闭环轨迹中评分。
`--pilot` 选 walk、fall/get-up 各一个 32 步前缀。`--heading-hz` 可单跑一档。
`posterior-report` 从四档已保存的轨迹离线重建结果。`--condition` 默认为 nominal。
GT 仅输出物理跟踪，其余路线均记录在线滤波结果。每份报告的 manifest 保存各权重步数、散列、噪声和配对种子。

`posterior-report/calibration-observable.png` 展示高度、roll、pitch 和三个机体系速度分量。
`calibration-xy-yaw.png` 展示世界系 x、y 和 yaw。x、y 无绝对位置测量；yaw 在有效航向包到达时受到绝对观测。
图中给出 RMSE、预测标准差以及实际 1σ、2σ 覆盖率。x/y 校准直接使用世界系真值减后验位置，保留初始偏差；
协方差从后验右局部 RPV9 投影到世界系，yaw 使用包裹角差和航向 Jacobian。
航向投影奇异的帧单独从 yaw 分母剔除，x/y 继续评分。
联合指标包含局部六维、世界 x/y/yaw 三维和完整根状态九维的归一化 NEES，以及根状态 NLL。

`packets.csv` 记录调度、真值可测、实际融合的包数以及融合前创新 NIS；
`packet-update.csv` 记录同帧融合前后的统计。`packet-age.csv` 按距上次实际融合的秒数分箱，0 Hz 和首次融合前单列。
`odometry.csv` 汇总滤波器自身轨迹、真值旋转下的速度积分及后验旋转下的速度积分。
轨迹仅平移对齐起点，分别报告 XY 和三维 ATE、终点误差及漂移率。相对漂移率要求对应真值路径长度大于 1 m。
校准使用执行动作前的 τ 帧；积分另含末动作后的一个本体更新终点。逐轨迹结果按完成和失败前缀汇总，
`paired.csv` 相对 0 Hz 的区间按 clip 联合重采样，同一 clip 保留所有种子和频率。
