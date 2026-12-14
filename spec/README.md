# mjlab 迭代与训练规范

状态：`v0.7-draft`
适用范围：Pikachu fork 中新增或继续进行的模型接入、任务开发、训练、评估与交付。

**执行入口**：所有 Agent 先读工作区 `AGENTS.md`（唯一路由与 spec 目录表），再按下面的索引
读取主题规范。`spec/` 是流程规则的唯一正文；历史手册、run README、脚本注释和对话记忆都不是
规则来源。任务记录必须写明 `base_commit` 和 `spec_read`。
目标：让一次实验可解释、可复现、可比较、可追溯，并让 Agent 默认遵循同一套约定。

## 仓库经验简要总结

当前仓库已经形成了几项值得保留的习惯：

- 模型导入通过可重复执行的构建脚本完成，保留源文件 SHA-256、转换说明和几何审计结果；
- 任务由唯一 Task ID 绑定环境、回放环境、训练配置和 runner，并有任务谱系与状态；
- 训练前使用 `zero` / `random` agent 做 sanity check，再经过 smoke、pilot、full 分级放大；
- 正式 run 保留有效配置、TensorBoard、可恢复 checkpoint、代码身份和完成状态；
- 最终模型不靠“编号最大”猜测，而由选择记录、完成元数据和 checkpoint SHA-256 明确指定；
- 评估保存原始时序、汇总指标、视频、接触图和渲染元数据，结论区分 nominal 与抗干扰（disturbance）；
- 报告会记录失败尝试和退化结果，而不只展示最终成功模型；
- 框架改动有小型 fixture 单测，具体机器人和任务另有针对性配置测试。
- 运动学可达性和逐脚物理名称顺序必须实测核对；速度跟踪通过不能覆盖主动抬腿、交替支撑或滑移失败。

此前的问题是规则散落在历史训练手册、`AGENTS.md`、`CLAUDE.md`、实验 README 和脚本注释中，
不同时间的做法不一致。现在 `AGENTS.md` 只做路由，本目录是流程规则的唯一正文；历史手册、
run README 和脚本注释只作为事实记录，不再是规则来源，也不因新规范改写。

## 规范索引

| 主题 | 文档 | 何时阅读 |
| --- | --- | --- |
| Agent 默认行为与路由 | [agent-defaults.md](agent-defaults.md) | 所有 Agent 每次进入仓库 |
| 规范的维护与冲突处理 | [governance.md](governance.md) | 修改规范、遇到例外或冲突 |
| Git 分支、commit、push 与 pre_train 晋级 | [git-management.md](git-management.md) | 开始开发、训练、远端协作或晋级模型 |
| pre_train corpus 契约、例外晋级与回滚 | [pre-train-corpus.md](pre-train-corpus.md) | 维护已晋级模型、写 promotion/CURRENT、处理准入例外 |
| 模型导入与格式转换 | [model-import.md](model-import.md) | URDF/MJCF/mesh/电机参数接入 |
| 训练任务规范 | [training-task.md](training-task.md) | 新任务、奖励/观测/动作或训练变体 |
| 训练环境规范 | [training-environment.md](training-environment.md) | 配环境、同步机器、启动训练 |
| 实验、日志与模型保存 | [experiment-logging.md](experiment-logging.md) | 建实验目录、续训、清理、晋级模型 |
| 评估与报告 | [evaluation-report.md](evaluation-report.md) | 模型选择、视频、对比、交付报告 |
| Viser 回放场景外观 | [viewer-appearance.md](viewer-appearance.md) | play、sim2sim、gate 共用场景、正常照明、受控地面高光与哑光机器人 |
| 视频录制 | [video-recording.md](video-recording.md) | 时间基准、20 秒上限、命令覆盖矩阵与编码校验 |
| 评估曲线与指标 | [evaluation-curves.md](evaluation-curves.md) | 训练曲线、checkpoint sweep、行为响应和图表口径 |
| 开源 logging 调研 | [research/open-source-logging.md](research/open-source-logging.md) | 复核目录设计依据与取舍 |
| 不同 Agent 的默认接入 | [agent-integration.md](agent-integration.md) | 接入新的 Agent/IDE |
| 实验入口模板 | [templates/experiment-readme.md](templates/experiment-readme.md) | 创建新实验目录 |
| run README 模板 | [templates/run-readme.md](templates/run-readme.md) | 创建阶段内的新 run |
| metrics README 模板 | [templates/metrics-readme.md](templates/metrics-readme.md) | 记录 full 自动评估数据 |
| 评估报告模板 | [templates/evaluation-report.md](templates/evaluation-report.md) | 汇总正式候选与基线 |
| 模型晋级 manifest 模板 | [templates/promotion.json](templates/promotion.json) | 将 full 候选晋级到 pre_train |
| 当前推荐模型指针模板 | [templates/pretrain-current.json](templates/pretrain-current.json) | 更新 task 级 CURRENT.json |

## 快速使用

1. 新工作先确定属于哪一类，并读取对应主题规范。
2. 在训练前创建实验入口 README；门禁只要求 `3-pilot/`、`4-full/`，`1-sanity/`、`2-smoke/`
   是可选临时检查，测完可删除。run 使用 `E<实验序号>-R<批次>-<YY-MM-DD>`。
3. 按 [git-management.md](git-management.md) 创建单一职责分支；pilot/full 前确保 clean commit
   已推送，再使用仓库入口和 `uv run` 启动训练。
4. 训练结束后由 `config/run.json` 的完成状态、checkpoint SHA-256 和模型选择记录指定候选，不按
   文件名或修改时间猜测。
5. 用固定协议评估，保存机器可读数据，再写结论和交付状态。
6. 晋升前用 `scripts/pipelines/evaluate_disturbance.py` 一次生成完整抗干扰套件；不得手工创建或
   修改 `evaluation/disturbance/`。
7. 训练阶段（含 pilot/full）不导出 ONNX（`--agent.export-onnx False`）；只有晋级 `pre_train`
   时才对最终选中的 checkpoint 导出一次，并完成加载/推理一致性检查。

历史训练手册和实验报告继续作为事实记录；新工作若与本目录冲突，以本目录为准，并在必要时给旧
文档增加 superseded 提示。历史实验不要求一次性迁移。

## Pikachu UniForce 独立工程

新增 [能力 A 实施规范](force-follow.md)，记录本次用户指定工程范围、两份父模型、训练与监督流程。其余主题规范为 mjlab 基线快照，来源见 vendor_manifest.json。

UniForce 实时交互播放与 run 日志入口见 [viewer-appearance.md](viewer-appearance.md#uniforce-交互播放2026-12-12)。

2026-12-12：交互播放补充默认水平速度及阻挡测试显示，见 viewer-appearance.md。

2026-12-12：viewer-appearance 交互契约 v0.2，默认速度与最终目标按父模型 YAML 范围读取。

2026-12-12：force-follow v0.2，指定父模型 inputs 随代码分发到用户指定 GitHub 仓库。

2026-12-12：新增 [closed-loop-iteration.md](closed-loop-iteration.md) v0.1，定义能力 A 校准、估计力课程、视频 HUD 与受监督迭代。

2026-12-12：闭环视频箭头按 QA 反馈改为指向挂点的推力箭头，减少机身遮挡。

2026-12-14：新增 [history-force-estimation.md](history-force-estimation.md) v0.1，定义 UniFP 历史估计、冻结原策略与本次日志整理。

2026-12-14：history-force-estimation v0.2，按用户要求将新路线放入 unifp/，固定 E1/E2/E3 功能阶段，失败在当前阶段增加 R，采用 E1-R1 短名称。
