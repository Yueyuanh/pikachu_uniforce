# UniForce 交互播放任务记录

日期：2026-12-12。目标：Viser 播放所选模型，鼠标直接拖动 link 施力、侧栏切换估计/真实力，并为全部 run 添加播放说明。

base_commit（mjlab）：513e1beb17c9c9c8210d5384100a80c956e6e1e2。
project_base_commit：b3ff0bafd7f62fa67604301aa2ec443b198ff0cb。

spec_read：mjlab/spec/agent-defaults.md；本工程 spec/agent-defaults.md、training-task.md、viewer-appearance.md、git-management.md、experiment-logging.md、governance.md。

本次不启动训练，不修改历史模型/训练配置/评估数据。播放作为新会话保存，交互功能通过目标单元测试、GPU 测试与浏览器操作检查。按用户要求省略文件摘要。

追加需求：默认水平速度可调，以反向拖动测试阻挡；默认速度为零时继续力跟随。只影响交互播放，记录默认速度、外力速度响应和限幅后的目标速度。

实现提交：e62e8799941fc2d79f23080905c5ace5233b6d1a；对应规范提交 f835f0b、d02b676。补读 `spec/force-follow.md`，并遵循用户禁止文件摘要的要求。

完成结果：

- 七项目标测试通过（test_interaction、test_force_follow），Ruff 检查通过。
- 双足、四足 GPU 交互检查通过：选定 link 施力、真实/估计输入切换、0.10 m/s 默认命令下反向力降低目标速度、清力后保留默认速度、默认速度归零、重置和有限数值检查。
- 浏览器实测表面拖动、力源选择、默认 vx 输入与归零。相关事件、逐控制步 CSV 保存在对应 E04 run。CSV 字段完整性检查通过。
- 为已有 9 个可回放 run 更新 README、config/play.json、play.html 与 index 链接。后续 train/report 自动生成入口。
- 两个后台播放实例已安装、启用并启动，crawl 8080 / biped 8081；当前加载 E04 的 model_750 / model_2999。代码从 clean 的 e62e879 启动，session.json 保存代码身份。
- 交互画面通过复用场景组件检查。截图在两个 E04 run 的 report/figures/interactive_play.png。当前只检查 UniForce play 入口；未修改或重新检查原工程的 sim2sim/gate。

检查属于交互工具验证，历史策略验收继续为未通过；本轮未重训或晋级。当前 CPU 动力学估计与图形更新会使 Actual RT 低于 1×，网页显示实际值。
