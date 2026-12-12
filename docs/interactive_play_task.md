# UniForce 交互播放任务记录

日期：2026-12-12。目标：Viser 播放所选模型，鼠标直接拖动 link 施力、侧栏切换估计/真实力，并为全部 run 添加播放说明。

base_commit（mjlab）：513e1beb17c9c9c8210d5384100a80c956e6e1e2。
project_base_commit：b3ff0bafd7f62fa67604301aa2ec443b198ff0cb。

spec_read：mjlab/spec/agent-defaults.md；本工程 spec/agent-defaults.md、training-task.md、viewer-appearance.md、git-management.md、experiment-logging.md、governance.md。

本次不启动训练，不修改历史模型/训练配置/评估数据。播放作为新会话保存，交互功能通过目标单元测试、GPU 测试与浏览器操作检查。按用户要求省略文件摘要。

追加需求：默认水平速度可调，以反向拖动测试阻挡；默认速度为零时继续力跟随。只影响交互播放，记录默认速度、外力速度响应和限幅后的目标速度。
