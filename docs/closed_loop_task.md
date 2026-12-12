# 能力 A 闭环校准与训练任务记录

2026-12-12。base_commit（mjlab）：513e1beb17c9c9c8210d5384100a80c956e6e1e2；project_base_commit：fc7dd9bdd05294be1f53721b643bdf59e954e726。

spec_read：工作区 mjlab/spec/agent-defaults.md；本工程 spec/agent-defaults.md、force-follow.md、closed-loop-iteration.md、video-recording.md、viewer-appearance.md、training-task.md、training-environment.md、experiment-logging.md、evaluation-report.md、evaluation-curves.md、git-management.md、governance.md。

E04 观察：四足真实力完整 9 项通过，估计闭环 0/9、无力漂移 0.623 m；双足真实力低速 RMSE 约 0.053–0.082 m/s，估计力横向工况误差进一步放大。E01–E04 训练代码均为 b3ff0ba；旧 Codex 进程因 bwrap 失败未修复，监督器仍重复训练。

实施：视频同步外力/HUD；新增 GPU 本体历史学生力估计器，先教师后闭环采集并校准；actor 混合输入、奖励始终真值；从两个 E04 显式模型微调；监督器对每轮结果审阅并要求有效修正，限定重复日志清理。完整方法与边界见 spec/closed-loop-iteration.md。文件摘要按用户明确要求省略。

HUD QA：首个 forward 抽帧的箭头被躯干遮挡，显示改为指向施力点的推入箭头，世界力方向与物理施力保持一致。

实现中发现并修复 actor 辅助观测的真值泄漏：双足 stand_hold 使用独立的实际命令锚点状态，四足 crawl_phase 由实际命令门控；critic 与原奖励状态仍由真值命令驱动。GPU 合同检查包含此区别和 partial reset。

清理结果：仅删除 E02/E03 未选中 checkpoint 20 个，111602074 字节。各轮受 GPU 非确定性及估计闭环影响产生不同数值，未将它们当作相同视频；保留全部原视频、CSV、配置、选定模型、估计器和遥测。精确清单 logs/operations/cleanup_20261212_151207.json。

静态验证：15 项目标测试通过（supervisor/calibrate/video_hud/force_follow/interaction），包括拒绝格式化式无效修正、Codex blocked 结果、reset 窗口屏蔽及 HUD 图像范围。双足/四足 GPU 合同检查通过；视频样片生成并抽帧检查，继续调整箭头显示以避免遮挡。

后台交付（2026-12-12）：实现提交 1523c66，路径记录修正 4bbb848，分来源曲线修正 423495e，混合命令采样轨迹 60f5bd9；规范提交 bff71b4、7d49939。双足与四足分别用 16 环境完成 10 次 PPO 更新并保存 model_9，测试使用固定输出的探针估计器验证训练通路，策略质量仍须正式评估。另用 3 次更新验证 adaptation_trace.csv 的真值、估计、alpha 和实际命令字段。

真实 Codex preflight 已在 systemd 隔离服务内通过：执行 pwd，写入并读回 codex_io_probe.json，受版本控制文件保持 clean；结构化结果在 logs/operations/codex_preflight_result.json。相同服务隔离条件下 GitHub 远端读取成功。无需旧 bwrap 环境；本机 systemd 文件系统隔离检查成功。

视频样片：四足 E04 evaluation/video/fixed__hud_preview_oracle__forward.mp4。ffprobe 核实 H.264、1280×720、50/1、500 帧、10.000 秒；逐帧 frame_samples 500 条，外力区间和状态末时间匹配，3 秒抽帧确认橙色推力箭头及力/速度 HUD 可见。报告入口已重新生成。

后台 pikachu-uniforce.service 已启动 workflow v2，先补录 E04 的 HUD 对照，已进入 crawl_e05_calibrate_before；随后继续闭环学生校准、512 环境 ×1500 更新的真实/估计力课程、再校准与完整评估。新模型尚未完成验收。状态与阶段日志继续写 logs/operations，原状态保存在 status_before_closed_loop.json。

正式训练确认：首轮四足校准完成，教师/估计闭环各 128 条轨迹，留出分量 RMSE 0.34197 N、无力分量 RMSE 0.26190 N。2026-12-12 15:26 已确认 crawl_e05_train 持续更新，512 环境、1500 次更新，模型代码 3c5366af6d76f6fcb693a38d00dcd692074bf58f；GPU 显存约 1.5 GiB，单次更新约 0.9 秒，状态无错误。独立完整评估尚未进行。监督器修正已包括末轮 Codex 效果复核，以及每次自动修改后的对应姿态 GPU 合同检查。
