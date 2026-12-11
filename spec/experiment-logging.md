# 实验、日志与模型保存规范

本规范适用于新建和继续运行的 mjlab/rsl_rl 实验。历史实验不要求批量迁移；一旦续训、重评或
选为正式候选，应在不移动活跃文件的前提下按本规范归档。

## 设计原则

- **先看阶段，再看 run**：实验根按风险阶段组织，打开目录即可直接进入 `4-full/`；阶段目录是
  门禁和索引，不代表每个实验都必须执行四次训练或永久保留四套完整产物。
- **run 是原子单元**：一个 run 的配置、checkpoint、曲线、指标、视频和报告放在同一 run 下，复制
  或归档 run 时不依赖实验根其他 artifact 目录。
- **本地证据优先**：W&B 等服务是可选索引，不能代替本地有效配置、TensorBoard、最终指标和
  checkpoint 身份。
- **训练和评估分离**：TensorBoard 说明优化过程；固定协议的 `metrics/` 和 `evaluation/` 才能
  说明最终策略行为。

这些原则综合了 Isaac Lab、rsl_rl、legged_gym、CleanRL 和 Habitat Lab 的实践，调研记录见
[research/open-source-logging.md](research/open-source-logging.md)。

## 唯一路径结构

```text
logs/rsl_rl/<robot>/<task>/<experiment>/
├── README.md
├── 3-pilot/
│   └── <run>/
└── 4-full/
    └── <run>/
        ├── config/
        │   ├── agent.yaml
        │   ├── env.yaml
        │   └── run.json
        ├── checkpoints/
        ├── exports/            # 训练阶段可空；ONNX 只在晋级 pre_train 时导出
        ├── tensorboard/
        ├── metrics/
        │   └── README.md
        ├── report/
        │   ├── figures/
        │   └── html/
        ├── evaluation/
        │   ├── video/              # 所有视频，文件名 <test_type>__<data_stem>.mp4
        │   └── training_plots/
        └── README.md

可选临时检查（不作为门禁，测完可删除）：
<experiment>/
├── 1-sanity/<run>/
└── 2-smoke/<run>/
```

实际使用的阶段中的 run 统一使用上述内部结构；未使用的阶段目录可以不创建，不得为了“补齐阶段目录”制造空 run。不得改回
`training/<run>`、`evaluation/<case>`、实验根 `reports/` 等按 artifact 类型拆分的布局。
`training_plots` 是固定拼写，不使用 `traning_plots`。文件名固定使用 `README.md`，避免在大小写敏感
系统中同时出现两个入口。

训练入口默认直接写入这些目录：`config/` 保存 YAML，`checkpoints/` 原子写入 `.pt`，
`tensorboard/` 保存 event。训练阶段（`1-sanity`/`2-smoke`/`3-pilot`/`4-full`）一律不导出
ONNX：启动命令显式使用 `--agent.export-onnx False`，`exports/` 可以是空目录。ONNX 只在模型
晋级 `pre_train` 时对最终选中的 checkpoint 导出一次（见
[pre-train-corpus.md](pre-train-corpus.md) §8），不为每个保存点生成部署格式副本。
禁止为兼容旧 runner 在 run 根目录再复制一套权重；resume 必须支持 `checkpoints/`。
`--use-run-layout False` 只用于明确要求原生扁平目录的旧工具，必须记录例外。

`<robot>`、`<task>`、`<experiment>` 使用稳定、可读的 kebab-case 名称：

- `robot`：机器人或硬件版本，例如 `pikachu_v035`（snake_case）；
- `task`：任务语义，例如 `velocity-flat`；
- `experiment`：本轮要验证的假设，例如 `arm-pose-fix`，不要重复日期或写 `test2`、`final-new`；
- 一个 Task ID 的不同实验必须落到不同 `experiment` 目录，不得把多个任务混入同一目录。

实验根 `README.md` 使用[实验入口模板](templates/experiment-readme.md)，只做目标、阶段状态和最终
候选索引，不堆放 run 产物。

## 阶段定义、选择与晋级

| 目录 | 目的 | 最低完成条件 |
| --- | --- | --- |
| `1-sanity/` | 可选临时：zero/random agent、配置、reset、NaN 和维度检查 | 环境可运行；测完可删 |
| `2-smoke/` | 可选临时：小资源验证 train/save/resume/eval/video 全管线 | 管线可恢复；测完可删 |
| `3-pilot/` | 门禁：中等资源验证学习方向和停止条件 | 达到预设 pilot 门槛 |
| `4-full/` | 门禁：放大已冻结的 pilot 配置 | 正常结束并完成评估与报告 |

阶段不是固定的四次训练计划，而是风险控制门：

| 场景 | 最低阶段要求 | 可选阶段 |
| --- | --- | --- |
| 纯文档、报告、可视化，不改变训练语义 | 无训练阶段 | 全部跳过 |
| 已有任务的低风险评估脚本或参数读取修复 | 可选 `1-sanity`/`2-smoke` | `3-pilot` 仅在需要行为结论时 |
| 修改奖励、观测、动作、终止、资产、随机化或新 Task ID | `3-pilot` | 可选 `1-sanity`/`2-smoke` |
| 新机器人代际、核心算法或准备产生正式候选 | `3-pilot` + `4-full` | 可选 `1-sanity`/`2-smoke` |
| 已完成且代码/配置/Task ID 不变的 full 续训 | 复核已有 pilot 证据 | 新建 `4-full` run |

默认规则是：凡是要启动 `4-full`，必须有当前代码和配置对应的 `3-pilot` 证据。`1-sanity`/`2-smoke`
是可选的临时检查，不是晋级条件，测完可删除。跳过 `3-pilot` 必须在实验 README 和 run manifest
记录：理由、引用的既有 run、风险判断和替代检查。

不得把失败 run 改名或移动到更高阶段来表示晋级。实际晋级是新建下一阶段 run，并在两个 run 的
`config/run.json` 中记录父子关系。上一阶段失败时不得无记录地直接启动 full；有充分理由的例外必须
写入实验 README。

### 阶段产物保留

- `1-sanity` / `2-smoke`：可选临时检查；测完可删除整个目录，只需在实验 README 记一句检查结论。
- `3-pilot`：保留选择依据、完整配置、主要曲线、关键 checkpoint 和评估报告；失败 run 保留能解释
  结论的证据。
- `4-full`：正式候选必须完整保留本规范定义的 config、checkpoint、metrics、evaluation 和 report；
  只有该阶段的候选可以申请进入 `pre_train`。

清理前必须检查 README、报告、`run.json`、父子 run 和 `pre_train` 是否引用目标文件，并在实验根
记录清理范围、日期、原因和保留证据。阶段目录可以保留轻量 `README.md`/manifest 作为索引，即使大
产物已清理。

## iteration 与 checkpoint 编号

- iteration 是 runner 的更新索引，从 `0` 开始；`model_0.pt` 表示完成第 1 次更新，不是第 0 次训练。
- 对标准 `mjlab` runner，单次从头训练设置 `max_iterations = N` 时，正常结束的最终文件通常是
  `model_{N-1}.pt`。因此目标 8000 次更新对应 `model_7999.pt`，不是 `model_8000.pt`。
- `save_interval` 只决定周期保存点，不改变目标更新次数。周期点如 `model_500.pt`、`model_1000.pt`
  是索引命中保存条件的结果。
- 续训必须明确 `max_iterations` 是“本次新增更新数”还是“总目标更新数”。标准 `train` 入口把
  `cfg.agent.max_iterations` 传给当前 `learn()` 作为本次新增次数；仓库内显式续训脚本可能采用总目标
  语义，必须以 `run.json`/脚本 metadata 为准。
- `model_7997.pt` 本身不是特殊目标，也不是非整数。它表示 checkpoint 保存时 runner 最后完成的
  更新索引为 7997，常见原因是进程在目标结束前中断、OOM/人工停止、保存前异常，或自定义续训脚本
  的目标/索引语义不同。必须查看退出码、`train.log`、`progress.json`、`complete.json` 和 checkpoint
  内的 `iter`，不能仅凭文件名判断训练是否完成。
- 训练结束后，manifest 必须同时记录 `target_iterations`、`start_iteration`、`updates_completed`、
  `last_checkpoint_iteration`、退出状态和 checkpoint SHA-256。只有 `status=completed` 且
  `updates_completed` 达到目标时，才可称为正常完成。

## run 命名

run 名固定为：

```text
E<实验序号>-R<重复批次>-<YY-MM-DD>
```

例如 `E01-R01-26-10-29`：

- `E` 表示该 experiment 下的配置/假设序号，修改有效配置或主要假设时递增；
- `R` 表示同一 `E` 的独立重复批次或 seed，重跑时递增；
- 序号至少两位补零，日期使用启动日期和 `YY-MM-DD`；
- 同一天重启也不得覆盖原 run，必须增加 `R`；续训不改 run 名，并在 `run.json` 写明恢复记录；
- 阶段已经由父目录表达，run 名中不再写 `sanity`、`smoke`、`pilot`、`full`。

## run 内部契约

### `config/`

- `agent.yaml` 和 `env.yaml` 必须是启动时实际生效的解析后配置，不是未经 override 的默认值。
- `run.json` 是单一 manifest，至少记录 schema version、阶段、run ID、Task ID、完整启动命令、seed、
  环境数、迭代目标、开始/结束时间、退出状态、branch、base commit、代码 commit 和 dirty 状态、
  已推送远端及 remote SHA、依赖身份、父 checkpoint、恢复范围、最终 checkpoint 相对路径和 SHA-256、
  外部 logger ID/URL。
- dirty 工作树启动正式 run 时，应在 `config/` 保存可复现的 diff，例如 `git.patch`；不得在配置快照
  中写入 token、密码或内网凭据。
- `run.json` 的状态至少区分 `running`、`completed`、`interrupted`、`invalid`。只有
  `completed` 且最终 checkpoint 哈希存在，才表示训练正常结束。

### `checkpoints/`、`exports/` 与 `tensorboard/`

- `checkpoints/` 保存 runner 原生 checkpoint；必须保留足以恢复的 iteration、optimizer 和相关状态。
- 候选选择完成前不得只保留最后一个 checkpoint。不得按编号最大或 mtime 最新自动认定最终模型。
- 训练 run 不导出 ONNX：启动命令必须显式 `--agent.export-onnx False`，`exports/` 在训练阶段
  可以为空；不得为每个 checkpoint 生成 ONNX。ONNX 只在晋级 `pre_train` 时对最终选中的
  checkpoint 导出一次，绑定源 checkpoint SHA-256，并完成加载/推理一致性检查；该文件随晋级
  产物复制到 `pre_train/.../exports/`，训练目录本身不事后补写。
- `tensorboard/` 保存 event 文件；训练 stdout/stderr 可保存为 `tensorboard/train.log`，不要再在实验根
  建立平行的 `logs/training/`。
- 多进程训练仅由 rank 0 写共享日志、配置和 checkpoint，避免 event 与 manifest 冲突。

### `metrics/`

#### 训练完成后的自动行为评估

V036 crawl 训练必须支持在训练结束后立即生成行为证据。训练命令增加
`--evaluate-after-training` 时，只有目标 checkpoint `model_{max_iterations-1}.pt`
存在后才启动评估；评估失败必须使命令失败，不能把“训练完成”当成“策略通过”。
默认协议为 seed 42、确定性 actor、1 个环境、10 秒、前 1 秒 warmup、50 Hz、
三分之四视角 1280x720 视频，并在同一 run 内生成：

- `evaluation/video/`：`fixed__` 固定命令、`random__` 分层随机、`matrix__` 2x2 拼接、`disturbance__` 抗干扰；CSV/JSON 留在 `metrics/`；
- `metrics/forward-80.*`、`metrics/backward-80.*`、`metrics/zero-hold.*`：80% 前进、80% 后退和零速保持的 CSV/JSON；对应视频在 `evaluation/video/fixed__*.mp4`；
- 每个 JSON 必须包含 checkpoint SHA-256、Task ID、命令、seed、warmup、采样率和视频信息。

使用示例：

```bash
uv run train Mjlab-Velocity-Flat-Pikachu-V036-Crawl-Omni-Head-Up \
  --evaluate-after-training
```

该参数当前只对 V036 crawl 任务开放；其他任务必须显式使用其固定协议 evaluator，不能静默跳过。

`metrics/` 保存独立评估产生的机器可读时序数据，不保存 TensorBoard event；视频在
`evaluation/video/`。CSV/JSON、视频和录制 manifest 使用同一 stem（视频加 `<test_type>__` 前缀），
使 `scripts/plot_logs/serve.py` 能自动关联。

每个 `4-full` run 正常完成后，必须对最终 checkpoint 产出两档固定命令评估。有自动入口的任务
（当前仅 V036 crawl）使用 `--evaluate-after-training`；其他任务用固定协议 evaluator，不把“自动”
作为 full 的门禁：

1. 前进：`vx = 0.8 * forward_max`；
2. 后退：`vx = 0.8 * backward_min`，保持负号。

每档均为 10 秒、50 Hz，并保存 CSV、汇总 JSON 和同步 MP4。`forward_max` 与 `backward_min` 必须取自
该 run 的有效 `env.yaml`；禁止在规范或脚本中假定所有任务速度范围相同。文件 stem 必须包含方向、
实际命令速度、80%、时长和采样率，例如：

```text
metrics_forward_vx_p0p40mps_p80_10s_50hz_with_target.csv
metrics_forward_vx_p0p40mps_p80_10s_50hz_with_target.json
metrics_forward_vx_p0p40mps_p80_10s_50hz_with_target.mp4
metrics_backward_vx_m0p24mps_p80_10s_50hz_with_target.csv
metrics_backward_vx_m0p24mps_p80_10s_50hz_with_target.json
metrics_backward_vx_m0p24mps_p80_10s_50hz_with_target.mp4
```

速度编码固定为 `p|m<整数>p<小数>mps`，例如 `+0.40 m/s -> p0p40mps`、
`-0.24 m/s -> m0p24mps`，避免 `-` 被误解为分隔符。若接口生成 `.recording.json`，也使用同 stem。

`metrics/README.md` 使用 [metrics 模板](templates/metrics-readme.md)，至少写明 checkpoint、两档
速度的计算来源、录制命令、字段/单位/坐标系，以及查看方法：

```bash
uv run python scripts/plot_logs/serve.py
```

固定命令录制的通用入口是 `scripts/pipelines/record_metrics_replay.py`；V033 的
`scripts/archive/v033/review_v033_policy.py` 仅作为历史参考。录制正式主视频必须使用 three-quarter、
`base_link` tracking、50 FPS；实际参数始终以当前脚本 `--help` 为准。

### `evaluation/`、`report/` 与 run `README.md`

- `evaluation/video/` 保存所有视频（按 `<test_type>__<data_stem>.mp4` 命名）；CSV/JSON 留在 `metrics/`；`evaluation/training_plots/` 保存训练曲线导出图。
- `report/figures/` 保存报告引用的派生图，`report/html/` 保存可独立打开的 HTML 报告。原始指标仍以
  `metrics/` 为准，重新作图不得改写原始数据。
- run `README.md` 使用 [run 模板](templates/run-readme.md)，必须包含本次实验的简短总结、状态与核心
  指标，嵌入训练曲线和最终效果视频，并给出可复制的训练复现命令、play 命令和带完整参数的视频
  录制命令。
- Markdown 客户端不能内嵌播放 MP4 时，使用带 poster/缩略图的相对链接；不得只贴某台机器的绝对
  路径或只贴 W&B URL。

## 最终视频规格

每个 `4-full` run 的最终效果视频统一遵循[视频录制规范](video-recording.md)。特别是：正式视频按
1.0x 仿真时间编码，每个 MP4 不超过 20 秒；locomotion 必须同时保留固定命令单项、2x2 速度/方向
矩阵和覆盖正负三轴的分层随机命令视频，不能只录前进方向。视频只能用于行为复核，不能代替数值评估。

## 活跃 run、续训与清理

- 训练期间 runner 若要求原生布局，必须让 runner 从一开始就把 run 根指向上述 `<stage>/<run>/`；
  不得在进程运行中移动 checkpoint、event 或配置。确实无法兼容时记录例外，并在退出后一次性归档。
- 续训前核对父 checkpoint SHA-256、Task ID、观测/动作契约和 optimizer 加载范围；追加到同一 run
  时必须在 `run.json` 保留每次 continuation 的起止迭代与命令。
- 删除失败 run、重复日志或中间 checkpoint 前，检查 README、报告、续训和最终候选引用，并在实验
  README 记录删除范围、原因和保留的证据。
- `pre_train/` 只接收已选择、已评估并通过晋级门槛的稳定部署 corpus：选中的 checkpoint、晋级时
  导出的最终 ONNX、主指标、报告和小型配置快照；不得复制整个训练目录，也不得按最高编号或最新
  mtime 自动晋级。
  完整准入、`CURRENT.json`、promotion commit 和 tag 规则见
  [git-management.md](git-management.md#什么时候将模型加入-pre_train)。
- “训练完成”“仿真候选”“实机安全审核通过”“可部署”是不同状态，必须显式标注。
