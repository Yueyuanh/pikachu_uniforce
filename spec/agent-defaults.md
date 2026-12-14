# Agent 默认指令

本文件是仓库内 Agent 的短入口。根目录的 Agent 原生配置负责自动引导到这里；不要把全部
主题规范复制进各 Agent 配置。

## 每次工作都必须遵守

1. 先确认任务范围和当前工作树，保留用户已有修改，不擅自清理、覆盖或移动实验产物。
2. 开始开发或训练前读取 `spec/git-management.md`：一个分支只承载一个任务/假设；smoke 前提交，
   pilot/full 前必须使用 clean、已推送且可取回的 commit。确认 `git ls-files spec/` 非空——规范
   自身必须受版本控制，本地未追踪的 `spec/` 不构成仓库约定。
3. 所有仓库 Python 命令使用 `uv run`；先用当前 CLI `--help` 核对参数，不照抄过时命令。
4. 训练与评估结论必须绑定 Task ID、有效配置、代码状态、checkpoint 路径与 SHA-256。
5. 不把“最新文件”“最高编号 checkpoint”或 W&B 页面状态当成训练完成和模型晋级的依据。
6. 训练遥测只用于观察优化过程；策略行为结论必须来自独立、固定协议的评估。
7. 阶段门禁只保留 `3-pilot` 与 `4-full`；`1-sanity`/`2-smoke` 是可选的临时检查，
   测完可删除，不作为晋级条件。正式候选必须走 `4-full`；跳过必须有记录的理由。run 命名为
   `E<实验序号>-R<批次>-<YY-MM-DD>`。
8. 修改代码后运行与改动风险相称的测试。提交/检查要求见 `spec/git-management.md`。
9. 一个 run 的配置、checkpoint、TensorBoard、指标、视频和报告必须在同一阶段 run 内；不移动活跃
   run 的 checkpoint、TensorBoard 或配置，归档、同步和清理都要有清单和哈希。
10. 不将密钥、密码、内网凭据写入脚本、日志、报告、配置快照或 Agent 指令。
11. 每个任务开始时记录 `base_commit`（`git rev-parse HEAD`）和 `spec_read`（实际读过的 spec
    列表），写入 run README 或 commit body；不得只凭对话记忆或旧版规范执行。
12. 发现代码、任务或历史文档与 spec 冲突时，先停：以 spec 为准修代码，或先改 spec（说明原因、
    影响、版本）再改代码。禁止在 AGENTS/CLAUDE/README/脚本注释里另写一套流程规则。

## 按任务读取

| 工作内容 | 必读规范 |
| --- | --- |
| 创建/切换/合并分支、commit、push、远程协作、pre_train 晋级 | `spec/git-management.md` |
| 维护 `pre_train` corpus、写 `promotion.json`/`CURRENT.json`、例外晋级、回滚 | `spec/pre-train-corpus.md` |
| URDF/MJCF/mesh、关节、电机、碰撞体、格式转换 | `spec/model-import.md` |
| 新 Task ID、奖励、观测、动作、随机化、课程、训练变体 | `spec/training-task.md` |
| Python/CUDA/GPU、依赖、远程机、同步、启动训练 | `spec/training-environment.md` |
| 实验目录、日志、checkpoint、续训、清理、pre_train 晋级 | `spec/experiment-logging.md` |
| 评估脚本、抗干扰晋升套件、指标、基线对比、报告与交付 | `spec/evaluation-report.md` |
| Viser play、sim2sim/gate、光照与高光、地面光泽、哑光材质、跟踪相机与可选步态显示 | `spec/viewer-appearance.md` |
| 视频时间基准、帧率、命令矩阵、编码校验 | `spec/video-recording.md` |
| 接入新 Agent/IDE、修改 AGENTS/CLAUDE 入口 | `spec/agent-integration.md` |
| 训练曲线、checkpoint 横向评估、速度响应、步态和执行器曲线 | `spec/evaluation-curves.md` |
| 修改本规范或处理例外 | `spec/governance.md` |

同一任务涉及多个主题时读取所有相关文件。只做普通框架代码修改时，按
`spec/git-management.md` 与根 `AGENTS.md` 的路由执行；根 `AGENTS.md` 不承载流程正文。

## 本工程能力 A

用户指定范围与能力 A 入口见 [force-follow.md](force-follow.md)。执行前优先读取。

能力 A 的闭环校准、持续训练、Codex 介入、视频 HUD 或重复日志清理：另读 [closed-loop-iteration.md](closed-loop-iteration.md)。

能力 A 后续 UniFP 历史估力、冻结父策略、2026-12-14 日志整理：另读 [history-force-estimation.md](history-force-estimation.md)，该主题优先于旧 campaign 的低层微调设置。

新路线目录与 E1/E2/E3、同阶段 R 重试以 history-force-estimation v0.2 为准，旧实验递增规则仅用于旧 campaign。
