# 本次任务记录

- 日期：2026-12-11，Asia/Shanghai。
- 请求：结合 uniforce 本地论文、双足和四足 pre_train 策略、现有框架，形成训练计划，保存至用户指定 docs 目录。
- 状态：文档设计完成；所有新增训练能力均待实现与验证。
- `base_commit`（开工时 mjlab HEAD）：`513e1beb17c9c9c8210d5384100a80c956e6e1e2`。
- `mjlab_pikachu_base_commit`：`68ac4e26c5382b8fb90f2375f81f27b15960b4a3`。
- 规范追踪检查：两个仓库 `git ls-files spec/` 均非空；读取根 AGENTS、CONVENTIONS 和各仓库入口。

## spec_read

本次实际读取：

- `mjlab/spec/agent-defaults.md`
- `mjlab/spec/training-task.md`
- `mjlab/spec/pre-train-corpus.md`
- `mjlab/spec/evaluation-report.md`
- `mjlab/spec/experiment-logging.md`
- `mjlab/spec/git-management.md`
- `mjlab/spec/training-environment.md`
- `mjlab_pikachu/spec/agent-defaults.md`
- `mjlab_pikachu/spec/training-environment.md`：读取默认规模、当前入口、同步缺口等相关章节。
- `mjlab_pikachu/spec/simulation-safety.md`：读取输入与范围、已有围栏行为相关章节。

## 范围和例外说明

- 用户指定方案保存位置，使用 `uniforce/pikachu_uniforce/docs/`；未创建实验 run。
- 本次为纯文档，训练阶段全部跳过；替代证据是本地论文正文与方法图检查、CURRENT/promotion、源码和配置核查。
- 按用户要求，未计算或核对文件摘要，未运行全量测试。Git commit ID 仅用于记录代码基线。
- 没有修改训练代码、资产、已有策略、指针、规范或已有工作树内容；没有提交、推送、同步、晋级和实机动作。
- 根路由指向 `mjlab/spec`，当前候选实际位于独立的 `mjlab_pikachu`；方案分别记录两个仓库的基线。进入实现时读取实施仓库全部适用主题规范，固定当时规则及有效配置，本次不跨仓库更改流程。

## 检查

- 本地两份 PDF 提取正文，并查看力估计图 3 和 CEER2 方法图所在页面。
- 在线核实三篇论文的标题与来源；正式文档给出原论文链接。
- 候选按 CURRENT 显式路径登记，保留模型归档中的失败状态和例外。
- 文档交付检查：本地链接可解析、没有新增训练结果声明、拟议参数标注为仿真起点或待冻结目标。

## 2026-12-11 实施阶段

用户追加授权独立工程、指定两个 V038 父模型、能力 A 训练、GitHub 推送、后台监督及报错唤起 Codex。base_commit 与框架来源 commit 保持上文所列。

本次重读根入口、CONVENTIONS，以及 mjlab/spec 下 agent-defaults、git-management、training-task、governance、training-environment、experiment-logging、evaluation-report、evaluation-curves、video-recording、model-import、pre-train-corpus；复制主题规范并新增 force-follow.md，记录用户指定范围和摘要例外。

依赖裁剪约 25 MB；保留核心仿真/PPO、V038 资产和父任务配置，移除自动扫描其他任务及无关旧手臂动作的自动导入。父权重与有效 YAML 复制至忽略入库的 inputs。

首轮 GPU reset 检查发现 PyTorch inference buffer 作用域问题，已将相关检查和评估运行保持在同一 inference 作用域，保留初次失败日志。后台监督实现与训练验证继续记录于 logs/operations。

实施检查补充：双足 actor/critic 为 87/99，四足为 83/103。两个父模型严格加载后均完成 1 与 4 环境 GPU 检查。四足 16 环境 × 10 更新的临时 smoke 完成 train/save。名义 CPU GMO + 接触约束投影单环境输出为有限值。720p/50 FPS 录像管线完成四个初始诊断 case，ffprobe 验证通过；该早期录像先于世界方向及独立 oracle 目标冻结，仅用于管线验证。

Codex CLI 非交互连接探针完成，正常返回 turn.completed；服务开启 linger，后台运行脱离编辑器。未计算文件摘要，未改源仓库。规范初始化 commit 为 1d30585；首个框架实现 commit 为 6c90357；后续修复保持追加提交。
