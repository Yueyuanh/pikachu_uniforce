# 交互播放速度范围修正

日期：2026-12-12。用户要求默认行走速度按指定 pre-train 配置，修复原先统一 0.2 m/s 的误用。

base_commit（mjlab）：513e1beb17c9c9c8210d5384100a80c956e6e1e2。
project_base_commit：80f8b1d（开工时）。
spec_read：mjlab/spec/agent-defaults.md；本工程 spec/agent-defaults.md、force-follow.md、viewer-appearance.md、governance.md、git-management.md、experiment-logging.md、pre-train-corpus.md。

配置来源：指定的 biped-stand-hold-e08-23dof 和 crawl-posture-refine-e03-23dof 的 config/env.yaml 原始副本（inputs/biped、inputs/crawl）。双足 vx [-0.6,0.8]、vy [-0.5,0.5]；四足 vx [-0.15,0.5]、vy [-0.08,0.08]，单位 m/s。默认速度和最终合成指令按该非对称范围限幅；外力响应增量保留 E04 的 0.2 m/s 等设置。

只更新交互播放，不重训、不修改历史评估。按用户要求省略文件摘要；使用配置数值、路径和加载测试验证。

用户最终确认：允许读取本工程 inputs YAML，要求将 inputs 一并提交 GitHub。保留工程内相对 ROOT 的配置读取方式，完整分发两套父输入（各含 parent.pt、两个 YAML、source.json），合计约 12 MB。原 pre_train 路径仅作为来源说明。明确授权覆盖默认忽略模型文件的约定；不创建额外压缩包，不涉及模型晋级。

完成验证：原 pre_train 的 YAML 与 inputs 副本的三轴速度范围一致（直接比较配置数值，未计算文件摘要）。9 项目标测试通过，包含两套本地 YAML 搬迁读取测试；双足和四足 GPU 检查通过 0.40 m/s 指令及非对称边界限幅，并覆盖原交互力源切换与阻挡响应。输出在 logs/operations/check_pretrain_speed_biped.log、check_pretrain_speed_crawl.log。

规范提交：e0bd165、ef30bc7；速度修复实现提交：d7de460。父输入共 8 个文件，约 12 MB，按用户明确授权随仓库上传；没有改写原始父文件，也没有上传训练 logs。
