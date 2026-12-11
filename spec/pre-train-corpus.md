# pre_train 模型 corpus 规范

状态：`v0.7-draft`

本文件把 `pre_train/` 的用途、目录契约、准入门槛、评估证据、`promotion.json` /
`CURRENT.json` 字段、Git 与回滚流程集中到一处，作为 [git-management.md](git-management.md)
晋级章节的操作细则。两者冲突时，本文件更新、更具体；`logs/` 的实验目录仍以
[experiment-logging.md](experiment-logging.md) 为准。

## 1. 目的与边界

`pre_train/` 是**经过选择和评估的稳定模型 corpus**，供部署、sim2sim、蒸馏和跨任务复用。
它不是训练目录的备份，也不是“最近一次训练”的镜像。

| 维度 | `logs/` | `pre_train/` |
| --- | --- | --- |
| 语义 | 训练过程与全部实验证据 | 选中的模型 + 可复现的最小证据 |
| 内容 | 所有阶段、所有 checkpoint、TensorBoard、失败 run | 每个 task-key 一个推荐版本 + 保留的回滚版本 |
| 生命周期 | 可清理、可归档 | 长期保留，带哈希与 tag |
| 进入条件 | 训练脚本直接写 | 通过 §3 准入并走完 §8 流程 |

核心原则：

1. **显式选择**：进入 corpus 的版本由 `CURRENT.json` 指针指定，不按编号最大、mtime 最新或
   W&B 状态推断。
2. **最小充分**：只复制复现和验收必需的文件；不复制整个 run、TensorBoard、optimizer 序列。
3. **可校验**：每个复制文件有 SHA-256；复制后在 `pre_train` 路径重新加载/回放一次。
4. **不覆盖**：新版本不优于 incumbent 时留在 `logs/`，不为“更新时间”替换 corpus。
5. **状态诚实**：`simulation-candidate` 不等于可部署；例外晋级必须写清例外。

## 2. 术语

| 术语 | 含义 |
| --- | --- |
| `task-key` | 含机器人与任务语义的目录名，如 `pikachu-v035-velocity-flat-biped-straight` |
| `run-id` | 来源 full/pilot run 的 `E<NN>-R<NN>-<YY-MM-DD>`，不得改写成 `best`/`final` |
| `promotion-id` | `<task-key>-<run-id>`，用于 `model/...` tag |
| incumbent | 同 task-key 当前推荐版本（`CURRENT.json` 指向） |
| guardrail | 主指标之外不得退化的约束（速度误差、跌倒、支撑、力矩/速度占用等） |

## 3. 准入条件

候选必须**同时**满足以下条件才能从 `logs/` 晋级。任一不满足时只能走 §4 例外流程。

1. **来源可追溯**：来自 `4-full/<run>`（或经批准的 `3-pilot` 例外），
   `config/run.json.status == "completed"`，checkpoint SHA-256 已记录。
2. **代码可复现**：训练使用 clean、已推送、可从远端取回的 commit；`agent.yaml`、`env.yaml`、
   启动命令、seed 完整，且配置哈希记入 `promotion.json`。
3. **选择有依据**：候选由**事先声明**的选择指标选出；不得用“最后一个 checkpoint”代替。
4. **评估完整**：完成固定协议的 nominal 评估，并用统一 disturbance evaluator 完成抗干扰测试
   （不是多 seed），保留原始 metrics、汇总、720p 主视频和报告。
5. **与 incumbent 同协议比较**：主指标更优，且 guardrail 无不可接受退化；若无 incumbent，
   必须达到任务预先定义的绝对门槛，并在 `promotion.json.incumbent` 记录基线来源。
6. **状态明确**：标记 `simulation-candidate`、`hardware-review-passed` 或 `deployable` 之一，
   并写明判定依据；仿真通过不能自动写成可部署。
7. **加载一致**：`pre_train` 路径下重新 load、`play` 和最终 ONNX 导出均通过，结果与来源一致；
   ONNX 必须在晋级事务中对选中的 checkpoint 生成，不得从训练 run 复制未验证的 ONNX；
   加载所需代码已进入 `main`（或已在 `promotion.json` 记录未合并状态为例外）。

## 4. 例外晋级

历史与现实中会出现有价值但未满足全部门槛的候选。允许晋级，但必须：

1. 创建来源 run 内的 `report/GATE_EXCEPTIONS.md`，逐条列出未满足的门槛、原因、影响和补做计划；
2. `promotion.json.admission` 写为 `saved-by-explicit-user-request-with-gate-exceptions`，
   并把同样的条目写入 `gate_exceptions` 数组；
3. `CURRENT.json.status` 不得高于 `simulation-candidate`；
4. 不得为满足门槛而改写已有 run 的日志、配置或评估结果。

例外是**记录在案的技术债**，不是先例：后续 full run 仍须满足全部条件。

## 5. 目录布局

```text
pre_train/rsl_rl/<robot>/<task>/<experiment>/
├── CURRENT.json                     # 显式指针：当前推荐版本与选择理由
└── <run-id>/
    ├── model_<iteration>.pt         # 唯一选中的 checkpoint
    ├── promotion.json
    ├── config/
    │   ├── agent.yaml
    │   ├── env.yaml
    │   └── run.json                 # 训练完成元数据（来源 run 的快照）
    ├── exports/
    │   └── model_<iteration>.onnx   # 晋级时导出最终模型；记录输入/输出契约与 SHA-256
    ├── metrics/
    │   ├── metrics_<protocol>_{...}.json|csv
    │   └── speed_sweep/*.json       # 多档速度扫描（若有）
    ├── report/
    │   ├── RUN_README.md
    │   ├── TRAINING_SUMMARY.md
    │   ├── GATE_EXCEPTIONS.md       # 有例外时必需
    │   ├── JOINT_LOAD_SUMMARY.md    # 关节负载/速度/扭矩/功率表
    │   ├── V035_*_report.pdf        # 图表 + 结论，供他人直接阅读
    │   ├── figures/*.png            # R 层图（R1..R4）
    │   └── metrics_full_*.csv       # 全量遥测 CSV（dashboard 可读）
    ├── evaluation/
    │   ├── README.md                # 本目录每个文件的来源与口径
    │   ├── video/<test_type>__<stem>.mp4   # fixed / random / matrix
    │   └── disturbance/
    │       ├── suite.json            # 一次调用的任务身份、base_commit、spec_read
    │       ├── static/{axis,negative_axis}/
    │       ├── {walking,crawling}_vx_<speed>/{axis,negative_axis}/
    │       │   ├── disturbance_protocol.json
    │       │   ├── manifest.json
    │       │   ├── README.md
    │       │   └── L1..L4/
    │       │       ├── video.mp4
    │       │       ├── timeseries.csv
    │       │       ├── summary.json
    │       │       ├── state_curves.png
    │       │       └── metrics_full_metadata.json
    ├── index.html                    # V035 风格抗干扰报告，直接引用 disturbance 原始证据
    └── README.md                    # 模型是什么 + 怎么 play + 怎么复现评估
```

`evaluation/` 是可交付的**评估证据**目录。抗干扰证据必须在晋升前用
`scripts/pipelines/evaluate_disturbance.py` 一次生成，不得手工创建、搬移或改写子目录。该入口固定
自动按任务生成：双足为 `static` / `walking_vx_<speed>` × `x` / `negative_x` × `L1`–`L4`；
四足为 `static` / `crawling_vx_0p3` × `y` / `negative_y` × `L1`–`L4`。四足默认前进速度固定为
`0.3 m/s`，双足速度必须显式传入并处于任务有效命令范围。入口在四组仿真都成功后原子替换
`evaluation/disturbance/`；中途失败不得留下半套证据。每个方向目录保存协议和哈希 manifest，每个 level 自包含视频、原始时序、汇总、
状态曲线和完整指标 metadata；同一次调用从这些原始证据生成 `evaluation/index.html`，不得另建
dashboard 目录、复制视频或复制数据。未实际运行的 case 不得伪造目录。
新晋级必须带 run 级 `README.md`，其中至少包含一条可直接执行的 `uv run play` 命令。

每次晋升事务必须在写 `promotion.json`、更新 `CURRENT.json` 和创建 model tag 之前自动执行上述入口；
评估失败即停止正常晋升，不得沿用旧 disturbance 结果冒充本次候选证据。跌倒结论调用任务自身
`fell_over`：双足竖直判据与四足 crawl 姿态/高度判据不可互换。

`<robot>` 用 snake_case；`<task>`/`<experiment>` 用 kebab-case。`CURRENT.json` 放在
`<experiment>/` 下。历史 `pikachu_v035/` 扁平目录保留为 legacy，不追溯迁移。

布局约束：

- `task-key` 必须能唯一确定机器人与任务，不得只用 `velocity` 这类泛名。
- 文件名保持录制脚本的原始 stem。dashboard 靠“同 stem 的 `.mp4` / `.recording.json`”自动
  关联视频，重命名会切断关联。
- 报告与图必须由脚本从原始数据生成（可复现），不得手填数字；输入/输出哈希写入
  `figures/plots_manifest.json`。
- 图表遵循 [evaluation-curves.md](evaluation-curves.md) 的 R 层口径；视频遵循
  [evaluation-report.md](evaluation-report.md)。

## 6. `promotion.json` 与 `CURRENT.json`

`promotion.json` 从 [templates/promotion.json](templates/promotion.json) 生成，字段不得删除。
至少包含：

| 字段 | 内容 |
| --- | --- |
| `schema_version` / `task_id` / `task_key` | 版本与任务身份 |
| `source_run` / `run_tag` | 来源 run 路径与 tag |
| `checkpoint` / `checkpoint_sha256` | 选中的权重与哈希 |
| `training_commit` / `training_branch` | 训练代码状态 |
| `config_sha256` | `agent.yaml`、`env.yaml` 的哈希 |
| `evaluation_protocol` | 协议名、命令、时长、频率、指标定义 |
| `primary_metric` | 名称、值、方向、incumbent 值 |
| `guardrails` | 名称、值、限值、方向、`passed`、incumbent 值 |
| `incumbent` | 同 task-key 的当前推荐版本或基线参照 |
| `status` / `admission` | 状态词与准入方式 |
| `gate_exceptions` | 未满足门槛的逐条说明（无则空数组） |
| `artifacts` | 模型、export、metrics、报告、视频的相对路径与哈希 |
| `follow_up` | 下一步与已知短板 |
| `promoted_by` / `promoted_at` | 晋级责任人与时间 |

`CURRENT.json`（[templates/pretrain-current.json](templates/pretrain-current.json)）只保存显式指针：

```json
{
  "schema_version": 1,
  "task_id": "...",
  "task_key": "...",
  "promotion": "<run-id>/promotion.json",
  "checkpoint": "<run-id>/model_<iter>.pt",
  "checkpoint_sha256": "...",
  "model_tag": "model/<task-key>/<promotion-id> 或 null",
  "status": "simulation-candidate",
  "selection_reason": "与 incumbent/父模型同协议对比的具体数字与结论",
  "updated_at": "..."
}
```

`selection_reason` 必须写数字（例如“主指标 0.471 → 0.560 m/s，guardrail 全部通过”），
不能写“效果更好”。

## 7. 评估证据标准

pre_train 的判断依据必须来自**独立、固定协议**的评估，而不是训练曲线：

1. **R 层曲线**：按 [evaluation-curves.md](evaluation-curves.md) 的 R1–R4 生成
   `figures/*.png`，并输出 `plots_manifest.json`（输入/输出 SHA-256）。
2. **全量遥测 CSV**：至少一份包含全部关节与足部指标的逐控制周期 CSV，
   由 `scripts/pipelines/record_v035_mixed.py` 之类脚本以 `MetricsCsvRecorder` 写出，
   列规范与 plot_logs 一致（`sample,sim_step,time_s,env_idx,network,<指标>`）。
3. **关节负载汇总**：`JOINT_LOAD_SUMMARY.md` 必须给出每个关节的扭矩/角速度/功率统计、
   规格占用峰值和 `>80%` 帧占比，并自动生成结论（扭矩/速度是否超规格）。
   额定值必须引用资产常量（如 `pikachu_v035_constants.py`），不得凭经验填写。
4. **混合命令证据（应当）**：一段 10–15 s 内切换前进/横移/转向/后退/斜向/站立的视频，
   用来暴露单一前进档看不出的短板；CSV 与视频同 stem，供 dashboard 关联。
5. **PDF 交付**：报告 PDF 必须包含协议、结论、关节负载表和全部 R 层图；
   开启 `pdf.fonttype = 42`，保证中文与数字可复制/检索。
6. **口径标注**：机体系与 heading 系的差别必须写明。crawl 任务的 `vel/act_*` 是 heading 系，
   而 `record_v035_mixed.py` 的 `summary.json.mean_measured` 是机体系；判断跟踪以 CSV
   `vel/act_*` 为准，summary 的 `mean_act` 字段给出同口径值。

## 8. 复制与校验流程

1. 逐文件复制，禁止 `cp -r` 整个 run。
2. 生成 `sha256sum` 清单并写入 `promotion.json.artifacts`；与来源 run 的同名文件比对。
3. 在 `pre_train` 路径重新执行：加载 checkpoint、跑 `play` 短评估、对选中的 checkpoint 导出
   最终 ONNX（晋级必做，不在训练 run 中预生成）、前向一次并核对输出 shape。
4. 确认 dashboard 能发现新 CSV：`logs/` 与 `pre_train/` 都在 `scripts/plot_logs/serve.py`
   的扫描根内，文件名必须匹配 `*metrics_*.csv`。
5. 做绝对路径、密钥、超大文件审计；报告和视频中的绝对路径应改为相对路径或只保留文件名。

## 9. Git 流程

1. 先把加载该模型所需的代码合入 `main`，再从更新后的 clean `main` 创建
   `promote/<task-key>-<run-id>`。
2. 在新分支上复制产物、写 `promotion.json`、更新 `CURRENT.json`、更新
   `docs/task_lineage.md` 与 `spec/`（若流程有变化）。
3. 单独 commit（代码与晋级产物分开），push，review 后合并。
4. 创建并 push annotated tag `model/<task-key>/<promotion-id>`；
   无 tag 时 `CURRENT.json` 只是本地指针，不得称为“当前推荐模型”。
5. 合并后确认 `main`、tag、`CURRENT.json` 和远端 SHA 一致。

## 10. 回滚与淘汰

- 每个 task-key 至少保留一个已知稳定的上一版本，`CURRENT.json` 指回它即完成回滚；
  回滚不需要删除新版本。
- 淘汰旧版本前做引用审计（报告、tag、其他实验、部署脚本），并记录淘汰原因与日期。
- 不得用删除 `CURRENT.json` 的方式“取消推荐”；应显式指向旧版本或写状态 `retired`。

## 11. 禁止事项

- 用最高编号 checkpoint、最新 mtime、W&B 页面状态作为晋级依据。
- 晋级 sanity/smoke/pilot checkpoint，或仍在写入的 checkpoint。
- 晋级没有独立评估、只有训练曲线、或评估协议与 incumbent 不可比的模型。
- 把 `pre_train` 当作 `logs/` 的镜像（复制整个目录、TensorBoard、optimizer 序列）。
- 在没有 `GATE_EXCEPTIONS.md` 的情况下写例外晋级。
- 把 `simulation-candidate` 描述为可部署，或在未做硬件复核时写 `deployable`。
- 在脚本、报告、配置快照里写入密码、密钥、内网凭据。

## 12. 最小检查表

晋级前：

```bash
git status --short                     # 必须为空（例外需记录）
git rev-parse HEAD
git branch -vv
uv run python -c "import json;print(json.load(open('pre_train/.../promotion.json'))['status'])"
sha256sum pre_train/rsl_rl/<robot>/<task>/<experiment>/<run-id>/**/*.{pt,onnx,yaml,json,csv,mp4}
```

晋级后：

```bash
# 1) 重新加载 + 短评估（与来源 run 数字一致）
uv run play Mjlab-Velocity-Flat-Pikachu-V035-Biped-Straight \
  --checkpoint pre_train/rsl_rl/<robot>/<task>/<experiment>/<run-id>/model_<iter>.pt

# 2) dashboard 能发现 CSV（文件名含 metrics_）
uv run python scripts/plot_logs/serve.py --port 8000

# 3) 报告 PDF 可检索（文字层不是乱码）
pdftotext pre_train/rsl_rl/<robot>/<task>/<experiment>/<run-id>/report/*.pdf - | head

# 4) tag 与指针一致
git tag -l 'model/<task-key>/*'
cat pre_train/rsl_rl/<robot>/<task>/<experiment>/CURRENT.json
```

## 13. 已执行案例

> 以下为历史事实记录；其中多 seed 描述不是当前门槛，当前只要求 nominal + 统一抗干扰脚本。

### `pikachu-v035-velocity-flat-biped-straight` / `E01-R08-26-11-03`

- 来源：`logs/rsl_rl/pikachu_v035/velocity-flat/biped-v033-e2-straight/3-pilot/E01-R08-26-11-03`
  （`3-pilot`，非 `4-full`），checkpoint `model_7494.pt`。
- 主指标：+0.64 m/s 命令实测 0.560 m/s（父模型 R07 0.471）；`hip_roll` 偏置 ±4.8° → 0.52/0.65°。
- 状态：`simulation-candidate`；准入例外见 `report/GATE_EXCEPTIONS.md`
  （非 4-full、dirty tree、未推送、代码未入 `main`、单 seed）。
- 证据：`report/figures/R1..R4`、`report/V035_biped_straight_report.pdf`、
  `report/JOINT_LOAD_SUMMARY.md`、`report/metrics_full-*.csv`、
  `videos/mixed_motion/`。
- 已知短板：纯转向命令 0.45 rad/s 实测 0.08 rad/s；膝角速度峰值 2.2× J4340 额定
  （3.77 rad/s），39% 帧超过 80% 额定。

### `pikachu-v035-velocity-flat-crawl` / `E01-R01-26-11-04`

- 来源：`.../crawl-gait-clock-e5/3-pilot/E01-R01-26-11-04`，checkpoint `model_46394.pt`。
- 主指标：`base_vx_std@0.16` 20.2 → 6.9 mm/s（历史 5 次重复；当前不作为门槛）。
- 证据与上面同构；混合命令 summary 的 `mean_measured` 是机体系，CSV `vel/act_*` 是
  heading 系，已在 `videos/README.md` 标注。

## 14. 与其他规范的关系

| 主题 | 规范 |
| --- | --- |
| 分支、commit/push、tag、晋级 Git 流程 | [git-management.md](git-management.md) |
| run 目录、阶段、日志、checkpoint 命名 | [experiment-logging.md](experiment-logging.md) |
| 评估协议、视频、报告结构 | [evaluation-report.md](evaluation-report.md) |
| 曲线分层（T/C/R）、指标口径 | [evaluation-curves.md](evaluation-curves.md) |
| 规范修改与冲突处理 | [governance.md](governance.md) |
