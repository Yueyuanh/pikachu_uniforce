# <run ID> - <一句话目的>

状态：`running | completed | interrupted | invalid | evaluated | selected | failed-not-promoted`
阶段：`3-pilot | 4-full`（`1-sanity`/`2-smoke` 仅可选临时检查）
日期：`YY-MM-DD`
Task ID：`<Task ID>`

## 简要总结

用 3-5 句话说明本次唯一主要变量、初始化/续训来源、环境数、更新数、是否正常结束、
核心结果和最重要的限制。没有独立评估时只能写 `completed`，不能写 `selected`
或“最终模型”；失败 run 必须直接说明失败行为和不晋级结论。

## 身份与结果

| 项目 | 内容 |
| --- | --- |
| run | `E01-R01-26-10-29` |
| seed / num envs / iterations | `<seed> / <num_envs> / <updates；注明 total 或 additional>` |
| branch / base commit | `<branch>` / `<base commit>` |
| 代码 commit / dirty patch | `<training commit>` / [`git.patch`](config/git.patch) 或 `无` |
| 已推送远端 / remote SHA | `<remote 或未核实>` / `<SHA 或未核实>` |
| 父 checkpoint / SHA-256 | `<相对路径或无，随机初始化>` / `<sha256 或无>` |
| 最终 checkpoint / SHA-256 | [`checkpoints/model_<iter>.pt`](checkpoints/model_<iter>.pt) / `<sha256>` |
| env / agent config | [`env.yaml`](config/env.yaml) / [`agent.yaml`](config/agent.yaml) |
| manifest / protocol | [`run.json`](config/run.json) / [`evaluation_protocol.json`](config/evaluation_protocol.json) |
| 外部 logger | TensorBoard：`tensorboard/`；W&B ID/URL（若有） |

核心指标：

| case | command | tracking / survival / task metric | 结论 |
| --- | --- | --- | --- |
| forward 80% | `<+vx m/s>` |  |  |
| backward 80% | `<-vx m/s>` |  |  |
| 任务专项指标 | `<目标>` |  |  |

没有执行的 case 写“未执行”，不得留空或用训练期 TensorBoard 数字代替。

## 训练曲线

有曲线时嵌入：

```markdown
![T1 training overview](evaluation/training_plots/T1_training_overview.png)
```

没有生成时明确写“未生成训练曲线；原始 TensorBoard event 已保留”。训练曲线只表示优化过程，
不替代独立评估；同时说明是否执行 checkpoint sweep 及 checkpoint 选择依据。

## 最终效果

[打开 720p 三分之四视角视频](evaluation/video/fixed__final-three-quarter-720p.mp4)（视频在 `evaluation/video/`，CSV/JSON 在 `metrics/`）

- 前进同步数据：[CSV](metrics/metrics_forward_vx_<encoded-speed>mps_p80_10s_50hz_with_target.csv) /
  [JSON](metrics/metrics_forward_vx_<encoded-speed>mps_p80_10s_50hz_with_target.json) /
  [视频](metrics/metrics_forward_vx_<encoded-speed>mps_p80_10s_50hz_with_target.mp4)
- 后退同步数据：[CSV](metrics/metrics_backward_vx_<encoded-speed>mps_p80_10s_50hz_with_target.csv) /
  [JSON](metrics/metrics_backward_vx_<encoded-speed>mps_p80_10s_50hz_with_target.json) /
  [视频](metrics/metrics_backward_vx_<encoded-speed>mps_p80_10s_50hz_with_target.mp4)
- 评估报告：[REPORT.md](report/REPORT.md)

未录制视频或未评估的 run 必须在本节明确说明，不能保留失效链接。

## 复现命令

命令必须在当前仓库实际执行入口的 `--help` 中存在，并包含 Task ID、seed、环境数、更新数、
输出位置和全部非默认训练参数。不得写伪参数或只写 `<完整参数>`。复现必须新建输出目录，
不得覆盖原 run。

### 训练

从随机策略开始的示例：

```bash
repro_root=$(mktemp -d)
uv run train <Task ID> \
  --log-root "$repro_root" \
  --env.scene.num-envs <num_envs> \
  --agent.seed <seed> \
  --agent.max-iterations <updates> \
  --agent.save-interval <interval> \
  --agent.experiment-name <experiment>/<stage> \
  --agent.run-name <run-id>-repro \
  --agent.resume False
```

续训必须显式绑定父 checkpoint。若 runner 只能在同一 experiment 根查找 checkpoint，
用临时根和只读软链接复现，不移动或复制原 checkpoint：

```bash
repro_root=$(mktemp -d)
experiment_root="$repro_root/<experiment>/<stage>"
mkdir -p "$experiment_root"
ln -s "$(pwd)/<父 run 的仓库相对路径>" "$experiment_root/parent-run"
uv run train <Task ID> \
  --log-root "$repro_root" \
  --env.scene.num-envs <num_envs> \
  --agent.seed <seed> \
  --agent.max-iterations <additional_updates> \
  --agent.save-interval <interval> \
  --agent.experiment-name <experiment>/<stage> \
  --agent.run-name <run-id>-repro \
  --agent.resume True \
  --agent.load-run '^parent-run$' \
  --agent.load-checkpoint '^model_<parent-iter>\.pt$'
```

正文身份表必须同时记录父 checkpoint SHA-256；只写“latest”不合规。

### Play

在 `mjlab/` 根目录执行，checkpoint 使用仓库相对路径：

```bash
uv run play <Task ID> \
  --checkpoint-file logs/rsl_rl/<robot>/<task>/<experiment>/<stage>/<run>/checkpoints/model_<iter>.pt \
  --viewer viser
```

默认环境数来自 play 配置；需要覆盖时添加当前 CLI 支持的 `--num-envs N`。

### 固定速度指标与同步视频

使用当前任务实际 evaluator；输出到新目录，避免覆盖历史证据。下面参数名必须按该脚本
`--help` 核实后替换：

```bash
repro_eval=$(mktemp -d)
uv run python <实际 evaluator> \
  --task <Task ID> \
  --checkpoint logs/rsl_rl/<robot>/<task>/<experiment>/<stage>/<run>/checkpoints/model_<iter>.pt \
  --output "$repro_eval/metrics_forward_vx_<encoded-speed>mps_p80_10s_50hz_with_target.json" \
  --video "$repro_eval/metrics_forward_vx_<encoded-speed>mps_p80_10s_50hz_with_target.mp4" \
  --num-envs 1 --seconds 10 --warmup 1 --seed 42 --command-x <forward-80>
```

说明如何生成 16 环境汇总（单 seed）和 backward 80% 档，并明确哪些命令复现已有证据、
哪些只会产生新的诊断结果。正式主视频必须为 1280x720、50 FPS、three-quarter、
`base_link` tracking，并保存协议与 SHA-256。

## 已知问题与下一步

- 失败或长尾行为：
- 未验证条件：
- 仿真到实机风险：
- 下一次实验：

## 规范例外

无。若有，逐条记录偏离条目、原因、影响、替代证据和补齐计划。原始完整 CLI 缺失时，
必须写明命令由有效配置重建，不能把重建命令描述为训练时原样保存的命令。
