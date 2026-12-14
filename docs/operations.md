# 能力 A 后台运行

本机入口：`scripts/pipelines/run_force_follow.sh`。代码、配置、父模型副本和所有新产物位于本工程，原 mjlab_pikachu 保持原样。

监督状态：`logs/operations/status.json`，每 10 秒更新。阶段日志：`logs/operations/*.log`。训练内部状态在对应 run 的 `config/run.json`。评估统一入口为 `logs/rsl_rl/pikachu_v038/interaction-flat/index.html`；详细页面在各 run 的 `report/html/selected_oracle_evaluation.html` 和 `report/html/selected_estimated_evaluation.html`，保留失败片段与 CSV。

运行程序由 systemd 用户服务 `pikachu-uniforce.service` 承载，脱离 VS Code 进程。命令：

```bash
systemctl --user status pikachu-uniforce.service
journalctl --user -u pikachu-uniforce.service -n 50
systemctl --user stop pikachu-uniforce.service
systemctl --user start pikachu-uniforce.service
```

监督器保存阶段完成清单，服务重启后跳过已完成阶段。程序中断的训练不会覆盖旧 run；遇到现存未完成 run 时走有记录的错误处理。断电、系统休眠会中断 GPU 计算；恢复后查看状态与日志。未设置自动开机登录之外的系统策略。

报错处理使用 [Codex 非交互模式](https://learn.chatgpt.com/docs/non-interactive-mode)：当前已登录 CLI，`codex exec --sandbox workspace-write` 读取此工程失败记录并修复。固定次数上限三次，每次记录事件、运行目标测试，再由监督器提交/推送、新 run 重训。认证/配额/权限失败会显示 blocked。

文件摘要按用户要求省略。训练先做 oracle 力教师，估计器闭环结果单独显示。当前估计器是名义 CPU GMO、几何接触、受摩擦约束 QP、20 帧小型 TCN 残差的研发实现，挂点先固定为躯干；拉手估计属于留出工况。准确度和实时耗时均待评估。

父模型及配置保存在随仓库提交的 `inputs`（2026-12-12 用户授权），clone 后即可获得两套父输入。原始 pre_train 路径保留作来源记录，播放速度范围读取本工程 inputs 内的 YAML。Python 环境本机通过 `.venv` 链接复用；`PYTHONPATH=src` 固定本工程代码。

本机已设置用户 linger，并安装/启用 systemd 服务。服务配置备份为 `configs/pikachu-uniforce.service`，其中路径对应本机；换机器时改为新工程路径后安装。

已验证的小规模训练：四足 16 环境、10 PPO 更新、保存/加载成功；正式 pilot 配置仍为 2048 环境 × 3000 更新。固定协议单项前向验证保留在 `logs/validation_frozen/`，它用于运行管线检查。

2026-12-12 新增：交互播放、默认速度和阻挡测试见 [interactive_play.md](interactive_play.md)。两个 Viser 播放服务独立于训练监督器。

## 2026-12-12 闭环迭代更新

新流程按 [closed-loop-iteration](../spec/closed-loop-iteration.md) 实现，从 E05 接续两个 E04 的显式选定模型。每姿态先做一轮，最多三轮；当前为 512 环境 × 1500 更新，500/1000/1499 快速比较，再录完整评估视频。参数在 configs/adaptation.json，监督配置在 configs/pipeline.json。

顺序：Codex 真实 IO 检查 → E04 HUD 对照视频 → 教师/估计闭环采集与学生校准 → 冻结本轮训练估计器 → 真实/估计力渐变 PPO → 新策略闭环再校准 → 双来源 checkpoint sweep → 全工况 HUD 视频/CSV → Codex 效果审阅与有效修正 → 新实验。

新增 GPU 本体历史学生估计器，支持批量 PPO；既有 CPU GMO/QP 估计器保留作历史对照。两种格式在 checkpoint 中明确区分。当前 actor 的速度、站立辅助观测和步态相位均使用实际混合命令；奖励和 critic 保持真值命令。

Codex 使用结构化输出（官方 [非交互模式](https://learn.chatgpt.com/docs/non-interactive-mode)）。旧 workspace-write 在本机的 bwrap loopback 初始化失败，新服务配置用 systemd 文件系统隔离约束可写范围，CLI 与本机当前权限一致；正式训练前先验证文件读写。结果、事件、请求和错误在 operations 的 codex/review 文件。无有效修改不会继续重复训练；认证/权限/模型请求失败时状态 blocked，保留原因。有效变化通过 AST/JSON 比较和目标测试后形成新提交并推送，才进入新实验。

失败时检查 `status.json` 中的 stage、log、error、codex_review；恢复前处理具体错误，保留结构化结果避免把旧结果当作新修复。服务退出不会清理原始数据。VS Code 退出后由 systemd 用户服务继续监督。

视频左上角 HUD：实际力 N、估计力（估计输入时）、最终输入 vx/vy/wz 和水平速度大小、真值目标与实测速度；橙色箭头指向受力部位。每段 H.264/720p/50 FPS/1×仿真时间，逐帧数值在 metrics/*.recording.json 的 frame_samples。

2026-12-12 清理：仅 E02/E03 未选中的 20 个 checkpoint，共 111602074 字节。清单 logs/operations/cleanup_20261212_151207.json。各轮数值有差异，故原视频、CSV、配置、遥测、选中 checkpoint 与估计器全部保留。
