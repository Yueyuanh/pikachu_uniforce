# 历史估力路线与日志整理任务记录

2026-12-14。base_commit（mjlab）：513e1beb17c9c9c8210d5384100a80c956e6e1e2。
project_base_commit：f0b958a217e95efa6287524cb0a97aab1c63c24b。
spec_read：工作区 mjlab/spec/agent-defaults.md；本工程 spec/agent-defaults.md、force-follow.md、closed-loop-iteration.md、experiment-logging.md、evaluation-report.md、training-task.md、git-management.md、governance.md。

用户确认 UniFP 历史估力路线，要求清理 interaction-flat 日志、集中 HTML 并交付实现计划。
新增 history-force-estimation.md：后续冻结 inputs 原始低层，只训练使用可部署历史信号的独立估计器；
本次不修改训练语义，不启动训练。原规范的低层微调约定只适用旧 campaign，历史结果保留。
用户明确禁止文件摘要，本任务以路径、大小、配置、Git commit 与引用审计追溯。

实施前确认训练服务 inactive；两个交互播放服务 active，因此保留它们引用的 E07 模型和估计器。
清理只涉及授权边界内完成的 smoke 与指定旧采集张量；原始评估时序、模型、视频、配置保留。
具体数量、字节、迁移和验证结果见下文。规范/计划与工具修改分别提交；不运行全量测试。


整理完成：62 个文件、1532286894 字节（约 1.43 GiB），清单
`logs/operations/history_archive_20261214_115845.json`。删除已完成的 smoke，以及 E05/E06 的前后校准张量和 E07 的前校准张量；保留两个 E07 最终校准数据集和全部 pilot 模型、原始评估与视频。
全部历史 HTML 已迁入各 run/report/html；统一入口 interaction-flat/index.html，修复相对链接。
页面生成器同步调整，避免以后再次散落。未改变历史指标或训练代码；本次跳过训练阶段，使用目录/引用检查、页面生成和目标测试验证。

规范与计划提交：b8e830e。工具提交：27b7fdf。145 个历史 HTML 已集中，新增 1 个总览；所有本地链接检查通过，run 根无散落 HTML。实际重新生成双足 E07 报告成功，9 项相关测试及 Ruff、git diff --check 通过。


2026-12-14 用户修正阶段语义：本轮 base_commit（mjlab）仍为 513e1beb17c9c9c8210d5384100a80c956e6e1e2，project_base_commit=caae8067810846f56adebe2af98893f3451bcaae。
spec_read：spec/agent-defaults.md、history-force-estimation.md、governance.md、git-management.md；experiment-logging.md 的目录约定经前轮读取，本轮由用户明确要求覆盖，未进行训练或变更历史 run。
新增 unifp/ 入口；计划固定 E1/E2/E3，失败增加本阶段 R。尚未建立执行 run 或启动训练；验证为计划编号与相对链接检查，不运行训练测试。
