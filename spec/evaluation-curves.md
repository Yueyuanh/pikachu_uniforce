# 评估曲线与指标规范

状态：`v0.2-draft`

本规范解决“同一个任务每次画出来的曲线不一样”的问题。它适用于 Pikachu 的 velocity、walk、
crawl、四足和 transition 任务；上游 Unitree 示例可以复用图表结构，但不能把 Pikachu 的阈值直接
套过去。

## 为什么现有曲线不可直接比较

当前仓库同时存在多套口径：

- `scripts/archive/v035/plot_v035_training.py` 默认使用 20 点滑动平均，并把 TensorBoard 的训练期 reward、速度误差
  和终止率画在一起；这是优化遥测，不是独立行为评估。
- `scripts/archive/v035/eval_v035.py` 默认 8 秒、16 个环境、seed 42，并使用固定的低速 forward/backward/lateral/turn
  命令；它和 full 规范要求的 10 秒、50 Hz、训练速度范围 80% 不是同一协议。
- `scripts/archive/v035/record_v035_metric.py` 使用另一套 CSV/视频接口；V03 旧报告还曾丢弃前 12.5% 起步数据。
- 有些评估关闭随机化，有些保留 friction、COM、encoder bias 或 push；有些 run 使用 640x480 诊断视频，
  有些使用 1280x720 主视频。
- 16 个环境如果使用完全相同的 reset 状态，并不等于 16 个独立样本；平均曲线看起来更平滑，但不能
  当作 16 个独立 seed。

因此，曲线比较前必须先比较协议。曲线文件名、图例或 W&B 面板不能代替协议 manifest。

## 调研结论

本仓库已固定核对 Isaac Lab、rsl_rl、legged_gym、CleanRL 和 Habitat Lab 的 logging 做法，见
[open-source-logging.md](research/open-source-logging.md)。它们虽然目录不同，但在曲线管理上有共同点：

1. TensorBoard/W&B 曲线主要描述优化过程，不能代替最终行为评估。
2. checkpoint、有效配置、代码身份和评估协议必须随 run 绑定。
3. 训练结束后用独立 evaluator 对固定 checkpoint、固定命令和固定随机化协议重新测量。
4. 横向比较使用相同指标、单位、采样率、时间窗和聚合方法；不能用不同脚本的“平均 reward”直接排序。
5. 原始时序数据保留为证据，PNG/HTML 只是可重复生成的派生物。

## 三层曲线模型

每个实验只允许把下面三类曲线分别命名和使用：

| 层 | 目的 | 横轴 | 能回答的问题 | 不能回答的问题 |
| --- | --- | --- | --- | --- |
| `T` training telemetry | 观察优化过程和训练健康 | policy update iteration | 是否在学习、是否发散、吞吐和资源是否正常 | 最终策略是否真的走得好 |
| `C` checkpoint sweep | 比较不同 checkpoint 的独立行为 | checkpoint iteration | 哪个 checkpoint 在固定协议下最好 | 训练过程中的 reward 为什么变化 |
| `R` response/evaluation | 解释最终策略行为 | time in seconds 或 normalized motion phase | 跟踪误差、漂移、跌倒、步态和执行器余量 | 训练是否收敛 |

报告中必须明确标注 `T`、`C` 或 `R`。禁止把 `Episode_Reward/*` 标为“最终速度准确率”。

## A. 训练遥测曲线（T）

### 固定横轴与原始数据

- 横轴统一为 `policy_update`，从 0 开始；如果需要样本量，另显示
  `transitions = policy_update × num_envs × num_steps_per_env`，不得用 wall time 代替。
- 每个 scalar 保留原始点；平滑曲线只能作为叠加层，不能覆盖原始点。
- 默认平滑方法为 centered rolling median 或 trailing EMA，窗口必须写入图例和 manifest；默认窗口为
  20 个 update。不同 run 比较时必须使用相同窗口，或只比较未平滑数据。
- 训练中改变 env 数、课程、命令分布、奖励权重或随机化时，在图上画竖线并写 annotation；不能把
  不同阶段拼成一条无标记曲线。

### 所有 locomotion run 的最小 T 图

1. `T1_training_overview`：
   - `Train/mean_reward`
   - `Train/mean_episode_length`
   - `Episode_Termination/fell_over`
   - `Episode_Termination/time_out`
2. `T2_training_health`：
   - policy entropy / action standard deviation
   - value loss、surrogate/policy loss、learning rate
   - FPS、GPU memory、NaN/finite failure count（有则必须画）
3. `T3_training_behavior`：
   - `track_linear_velocity`、`track_angular_velocity` 等 reward term 仅作为训练期诊断；
   - `Metrics/twist/error_vel_x/y/yaw` 和 command/actual 只作为带探索噪声的遥测；标题必须包含
     “training telemetry”，不得当作最终评估。

### T 曲线禁止事项

- 不同 reward 配方之间不得直接按 `mean_reward` 排序；reward 权重或公式改变后，reward 曲线只能在
  各自 run 内解释。
- 不把不同 seed、不同命令分布、不同 episode length 的点直接取平均后画成一条曲线。
- 不用 TensorBoard 最后一个点替代独立评估；训练 reward 上升但横移/转向失败的情况在 Pikachu 中是
  已经出现过的真实风险。

## B. Checkpoint 横向评估曲线（C）

### checkpoint 选择

每个正式实验预先声明 checkpoint sweep。推荐：

```text
pilot:  起点、25%、50%、75%、100%
full:   起点、每 500 update 一个点；超过 20 个点时等间隔采样为最多 20 个点
```

每个点使用完全相同的 evaluator、环境配置、命令、时长和随机化。checkpoint 选择不能看训练 reward
后再临时挑点；若只评估最终 checkpoint，报告必须写明“未做 checkpoint sweep”。

### C 图表

- `C1_checkpoint_score`：横轴 `checkpoint_iteration`；每个 case 一条线，显示 median 和 IQR；不要
  把多个 case 混成一个总分。
- `C2_checkpoint_stability`：跌倒率、survival、终止原因、最大倾角/高度误差。
- `C3_checkpoint_actuator`：扭矩占用、速度占用、动作饱和率和超限帧占比。
- `C4_checkpoint_gait`：步频、步长、双支撑脚宽 P10、脚滑移速度、支撑脚数量。

如果要生成单一选择分数，必须在实验 README 中提前写出权重和 guardrail。推荐采用“先过滤后排序”：
先排除跌倒、执行器超限、明显漂移的 checkpoint，再在通过者中按任务主指标排序。不得让高速度掩盖
横移/转向完全失效。

## C. Pikachu 固定行为评估曲线（R）

### 通用协议

除 transition 专项外，所有 locomotion full candidate 使用以下固定协议：

- nominal：seed `42`；随机化关闭；初始姿态、命令和 episode length 固定；
- 抗干扰：执行 `scripts/pipelines/evaluate_disturbance.py`（力脉冲/推扰/弹丸等），不再用多 seed
  代替；条件写入 manifest；
- 每个 case 总时长 10 s、采样率 50 Hz、命令不重采样；保留完整 10 s 原始时序；
- 前 1 s 作为 startup window 单独报告，steady-state 统计使用后 9 s；不得静默删除起步数据。
  若任务研究的就是起步，则必须同时报告 startup 和 steady-state；
- 使用确定性 actor inference，不使用训练探索噪声；记录 `num_envs`，但只有独立 initial state/seed
  才算独立样本；
- 固定速度：forward 为 `0.8 × forward_max`，backward 为 `0.8 × backward_min`（保留负号）；
  如果任务支持 lateral/turn，则增加 `±0.8 × lateral_max` 和 `±0.8 × yaw_max`，方向必须分别测；
- 每个 case 保存 CSV/JSON/MP4 和 protocol manifest；数据 stem 包含方向、实际速度、80%、10s、50hz；
- `metrics/` 保存 nominal 原始时序和汇总；nominal 视频放 `evaluation/video/`，按
  `<test_type>__<data_stem>.mp4` 命名（`fixed`/`random`/`matrix`）。晋升抗干扰证据使用
  `evaluation/disturbance/<condition>/<direction>/<level>/` 自包含目录；
  `report/figures/` 保存派生图。

### R1 命令响应曲线

每个 case 固定画三行：

```text
vx: command dashed gray, measured solid blue, error light red
vy: command dashed gray, measured solid blue, error light red
wz: command dashed gray, measured solid blue, error light red
```

同一图内禁止改变颜色语义。每行显示 mean、median 或 10--90% band；报告必须说明聚合方式。

### R2 速度与方向指标

每个 case 至少计算并画/表格化：

- `MAE`、`RMSE`、bias、95th percentile absolute error；
- 命令/实测方向 cosine（直行不能只看 `vx`，必须检查 `vy` 和累计 `yaw` 漂移）；
- steady-state achieved speed / commanded speed；
- settling time、overshoot 和后 4 s/后 5 s 的稳定误差；
- 净位移 `dx/dy`、累计 `delta_yaw`；
- survival/fall count。

Pikachu 已出现“前向速度达标但一直绕圈”的情况，因此 `vx` 达成率单独通过不能写成“前进跟踪通过”。

### R3 稳定性和形态曲线

- base height 与目标高度误差；
- roll/pitch 的 mean、RMS、P95 和最大值；
- 支撑脚数时间序列；
- 脚滑移速度和双支撑脚宽，脚宽至少报告 P10，不只报告全程均值；
- 步频、每步推进、stance/swing 时间、接触相位一致性；
- 对 crawl/quadruped 增加身体接触/支撑拓扑；对 biped 增加左右脚交替和双支撑窗口；
- 对 transition 增加 motion phase、姿态误差、接触事件顺序和成功/失败时间。

### R4 执行器安全曲线

- 每个 actuator group 的 torque/effort ratio、velocity ratio、action saturation fraction；
- 超过 80% 规格的帧占比、超过 100% 的帧占比和最大值；
- 关节位置相对 soft limit 的 envelope；
- 有功率/温度估计时保留，但不能把估计值写成实测温度。

对 V031/V035 等 Pikachu 任务，执行器余量和 hip-roll/yaw 的长期饱和是一级指标，不得只放在附录。

### R5 tracking/transition 曲线

对于 motion tracking 或 up/down transition，不使用 velocity case 代替评估，固定画：

- MPJPE、R-MPJPE、joint velocity error；
- root position/orientation error；
- end-effector/contact timing error；
- reference phase vs actual phase；
- success rate、premature termination、完成时间；
- 每个关键阶段的 worst-case，而不是只报全片均值。

## 图表格式和比较规则

- 训练图和评估图必须在标题或 subtitle 中写 `Task ID / checkpoint / protocol version`。
- x/y 轴单位固定：iteration、s、m/s、rad/s、m、rad、N·m 或 ratio；禁止用“速度误差”而不写单位。
- 同一报告内 target 使用灰色虚线，candidate measured 使用蓝色实线，baseline 使用中性灰，失败/超限
  使用红色；颜色语义不得按图随意变化。
- baseline、candidate 必须共享相同的 y 轴范围；若必须断轴，图中显式标注。
- mean 曲线必须配 dispersion（IQR 或 10--90% band）；单条均值不能掩盖跌倒和长尾。
- 每个图的生成脚本、输入 manifest、脚本 commit 和参数写入 `report/figures/plots_manifest.json`。
- 图表文件命名固定：`T1_*.png`、`T2_*.png`、`T3_*.png`、`C1_*.png`、`C2_*.png`、`R1_*.png`、
  `R2_*.png`、`R3_*.png`、`R4_*.png`、`R5_*.png`；HTML 报告引用这些相对路径。

## 最低交付包

### `3-pilot`

- T1/T2；
- 至少一个 C checkpoint sweep；
- nominal 的 R1/R2/R3；
- 失败 run 的原始 CSV 和清晰的失败结论。

### `4-full`

- T1/T2/T3；
- C1--C4 或明确记录未做 sweep 的原因；
- nominal + disturbance 的 R1--R4；tracking/transition 任务补 R5；
- forward/backward 80% 固定协议的 CSV、JSON、MP4；
- `evaluation_protocol.json`、`plots_manifest.json`、所有原始时序 SHA-256。

## 命名和协议版本

在每个 full run 的 `config/evaluation_protocol.json` 中至少记录：

```json
{
  "protocol_version": "pikachu-curves-v1",
  "task_id": "...",
  "checkpoint": "...",
  "checkpoint_sha256": "...",
  "evaluator": "scripts/archive/v035/eval_v035.py",
  "evaluator_commit": "...",
  "seed": 42,
  "disturbance_protocol": "scripts/pipelines/evaluate_disturbance.py",
  "duration_s": 10,
  "sample_hz": 50,
  "warmup_s": 1,
  "commands": {},
  "aggregation": "median_iqr"
}
```

任何改变命令范围、时长、warmup、随机化、采样率、坐标系、指标公式或绘图平滑窗口的修改，都必须
增加 `protocol_version`，并在报告中标记“不可与旧协议直接排序”。

## 与现有脚本的迁移要求

- `scripts/archive/v035/plot_v035_training.py` 的 `--window` 必须写入 manifest；默认 20 只适用于 T 图，不能影响
  R 图。
- `scripts/archive/v035/eval_v035.py` 的 8 s/640x480 结果保留为历史诊断，不得冒充 full 主评估；新 full 使用通用
  10 s/50 Hz/1280x720 接口。抗干扰统一使用 `scripts/pipelines/evaluate_disturbance.py`。
- `scripts/archive/v035/record_v035_metric.py` 与 `eval_v035.py` 输出若要比较，必须统一 evaluator、warmup、命令
  和字段定义；否则在报告中分栏，不合并曲线。
- 旧 V03 报告中“去掉前 12.5%”的结果保留原样；新协议改用显式 `warmup_s=1` 并同时保留完整时序，
  不重写历史数字。
