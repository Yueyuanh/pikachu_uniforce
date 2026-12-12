# 交互播放速度范围修正

日期：2026-12-12。用户要求默认行走速度按指定 pre-train 配置，修复原先统一 0.2 m/s 的误用。

base_commit（mjlab）：513e1beb17c9c9c8210d5384100a80c956e6e1e2。
project_base_commit：80f8b1d（开工时）。
spec_read：mjlab/spec/agent-defaults.md；本工程 spec/agent-defaults.md、force-follow.md、viewer-appearance.md、governance.md、git-management.md、experiment-logging.md、pre-train-corpus.md。

配置来源：指定的 biped-stand-hold-e08-23dof 和 crawl-posture-refine-e03-23dof 的 config/env.yaml 原始副本（inputs/biped、inputs/crawl）。双足 vx [-0.6,0.8]、vy [-0.5,0.5]；四足 vx [-0.15,0.5]、vy [-0.08,0.08]，单位 m/s。默认速度和最终合成指令按该非对称范围限幅；外力响应增量保留 E04 的 0.2 m/s 等设置。

只更新交互播放，不重训、不修改历史评估。按用户要求省略文件摘要；使用配置数值、路径和加载测试验证。
