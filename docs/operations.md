# 能力 A 后台运行

本机入口：`scripts/pipelines/run_force_follow.sh`。代码、配置、父模型副本和所有新产物位于本工程，原 mjlab_pikachu 保持原样。

监督状态：`logs/operations/status.json`，每 10 秒更新。阶段日志：`logs/operations/*.log`。训练内部状态在对应 run 的 `config/run.json`。评估页面为 run 下的 `selected_oracle_evaluation.html` 和 `selected_estimated_evaluation.html`，保留失败片段与 CSV。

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
