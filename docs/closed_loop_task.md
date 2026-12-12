# 能力 A 闭环校准与训练任务记录

2026-12-12。base_commit（mjlab）：513e1beb17c9c9c8210d5384100a80c956e6e1e2；project_base_commit：fc7dd9bdd05294be1f53721b643bdf59e954e726。

spec_read：工作区 mjlab/spec/agent-defaults.md；本工程 spec/agent-defaults.md、force-follow.md、closed-loop-iteration.md、video-recording.md、viewer-appearance.md、training-task.md、training-environment.md、experiment-logging.md、evaluation-report.md、evaluation-curves.md、git-management.md、governance.md。

E04 观察：四足真实力完整 9 项通过，估计闭环 0/9、无力漂移 0.623 m；双足真实力低速 RMSE 约 0.053–0.082 m/s，估计力横向工况误差进一步放大。E01–E04 训练代码均为 b3ff0ba；旧 Codex 进程因 bwrap 失败未修复，监督器仍重复训练。

实施：视频同步外力/HUD；新增 GPU 本体历史学生力估计器，先教师后闭环采集并校准；actor 混合输入、奖励始终真值；从两个 E04 显式模型微调；监督器对每轮结果审阅并要求有效修正，限定重复日志清理。完整方法与边界见 spec/closed-loop-iteration.md。文件摘要按用户明确要求省略。

HUD QA：首个 forward 抽帧的箭头被躯干遮挡，显示改为指向施力点的推入箭头，世界力方向与物理施力保持一致。
