# 评估与报告规范

## 评估协议

### 训练后的自动评估入口

已提供自动入口的任务（当前仅 V036 crawl）应在训练完成后立即通过
`uv run train <task> --evaluate-after-training` 执行固定协议评估。该入口必须验证精确的最终
checkpoint 存在，然后生成固定命令视频、2x2/覆盖视频，以及 80% 前进、80% 后退和零速保持的
CSV/JSON/MP4。其他任务使用自己的固定协议 evaluator；在自动入口补齐前，不把“自动”作为
full run 的门禁。评估子进程返回失败时必须失败；不得只依据 TensorBoard、reward 或 checkpoint
编号报告策略通过。

评估必须在运行前固化机器可读协议，至少包含：

- Task ID、checkpoint 相对路径与 SHA-256、代码和有效配置身份；
- 推理模式（确定性均值动作或采样）、seed、环境数、时长、warmup 和控制 dt；
- 命令/动作序列、初始状态、终止处理、随机化开关与参数；
- 指标定义、单位、坐标系、聚合方式和成功/失败阈值；
- renderer、相机、分辨率、FPS，以及是否启用调试可视化。

曲线必须遵循 [evaluation-curves.md](evaluation-curves.md)：训练遥测（T）、checkpoint 横向评估（C）
和行为响应（R）分层；改变时长、warmup、命令、随机化、采样率、指标公式或平滑窗口必须升级协议
版本，不能把不同口径的曲线直接叠加排序。

最终评估应当同时包含 nominal 和抗干扰（disturbance）条件；每次晋升事务必须自动调用
`scripts/pipelines/evaluate_disturbance.py` 的单命令完整套件，不得把它留给人工事后补跑。
双足固定为静止/行走 × 正/负 X × L1–L4；四足固定为静止/爬行 × 正/负 Y × L1–L4，四足
前进命令默认 `0.3 m/s`。不用多 seed 代替，也不得手工创建或修改结果目录。比较 baseline 与 candidate 时，
必须用同一任务构建、同一动力学、同一观测、同一命令和同一评估代码；否则标为跨协议参考，
不得直接排序。

训练期 TensorBoard/W&B 曲线不能代替独立评估。均值也不能掩盖振荡、跌倒和长尾；关键指标
应同时给出离散度、分位数或逐 rollout 数据。

## 最低产物

每个正式 case 至少保存：

- 原始或足够重算结论的时序数据（CSV/NPZ/JSON）；
- 汇总 JSON，包含协议与指标；
- 日志及退出状态；
- 需要人工观察时的 MP4、contact sheet 和 render metadata；
- 产物哈希或 manifest。

机器可读数据是证据源，图和表是派生物。重新作图不得改写原始评估数据。

产物必须保存在对应 run 内：原始时序和汇总 JSON 进入 `metrics/`；所有视频进入
`evaluation/video/`，文件名 `<test_type>__<data_stem>.mp4`（`fixed` / `random` / `matrix` /
`disturbance`）；训练曲线进入 `evaluation/training_plots/`；派生图和 HTML 报告分别进入
`report/figures/` 与 `report/html/`。视频与 CSV/JSON 分开存放，靠文件名前缀和 stem 关联。
完整目录和命名规则见 [experiment-logging.md](experiment-logging.md)。

晋级 `pre_train/` 时，nominal 视频继续进入 `<run>/evaluation/video/`；抗干扰入口直接生成
`<run>/evaluation/disturbance/`，无需也禁止再运行目录整理脚本。调用时必须显式传
`--run-dir` 和 `--task`；双足还必须传 `--walking-command-x`，四足不传时自动使用 `0.3 m/s`；有多个可施力 link 时传
`--random-body-names`。入口自动读取当前 Git HEAD 作为 `base_commit`，自动记录并用
`git ls-files --error-unmatch` 校验固定 `spec_read` 集合；调用者仅在确有额外规范时追加
`--spec-read`，仅在恢复历史上下文时覆盖 `--base-commit`。修正已有目录时，经核对目标后使用
`--replace`；脚本只在全套成功后替换旧目录。示例：

```bash
MUJOCO_GL=egl uv run python scripts/pipelines/evaluate_disturbance.py \
  --run-dir pre_train/rsl_rl/<robot>/<task>/<experiment>/<run> \
  --task <Task-ID> --walking-command-x 0.25 \
  --random-body-names left_arm_pitch_link,right_arm_pitch_link \
  --replace
```

四足调用不传速度和施力轴：

```bash
MUJOCO_GL=egl uv run python scripts/pipelines/evaluate_disturbance.py \
  --run-dir pre_train/rsl_rl/<robot>/<task>/<experiment>/<run> \
  --task <Crawl-Task-ID> --body-name base_link --replace
```

入口根据 Task ID 决定协议，调用者不得手工把双足改成 Y 或把四足改成 X。晋升过程中该命令非零退出时，
必须停止更新 `promotion.json`、`CURRENT.json` 和 model tag；只有用户在当前任务中明确批准的例外晋级
才可越过，并必须写入 `GATE_EXCEPTIONS.md`。

同一次调用还必须从各 level 的 `summary.json` 生成 V035 风格的
`evaluation/index.html`。页面直接引用 `evaluation/disturbance/` 中的原始 MP4、CSV、JSON 和曲线图，
不得为了页面另建 dashboard 目录或复制/硬链接媒体。页面必须同时提供四工况汇总矩阵与逐 case 表格；
逐 case 表至少包含状态、方向、L 等级、受力关节、推力、持续时间和是否摔倒，未摔倒/摔倒分别使用
绿色/红色标识。跌倒必须调用任务自身的 `fell_over` 终止函数：双足使用相对竖直姿态判据；四足使用
crawl 目标姿态误差与机身高度判据，禁止把四足正常前俯/四点着地姿态按双足 70° 判据判为跌倒。

目录契约见 [pre-train-corpus.md](pre-train-corpus.md)。

## locomotion 视频

locomotion 的时间基准、20 秒硬上限、画面编码、固定命令矩阵、覆盖型随机命令和自动校验统一遵循
[视频录制规范](video-recording.md)，不得在单个 run 中自行改变播放速度或只录前进方向。

每个 full run 必须产出前进和后退最大速度绝对值 80% 的两档，各 10 秒、50 Hz，并保存
CSV/JSON/MP4。有自动入口的任务用自动入口；其他任务用固定协议 evaluator。速度计算、文件名和
dashboard 查看方式以 [experiment-logging.md](experiment-logging.md) 为准。

视频用于检查行为和沟通，不能替代数值评估；精选片段不能冒充全量成功率。

## 报告结构

正式报告应按以下顺序组织：

1. 结论与当前状态：通过、未通过、仿真候选或可部署；
2. 评估对象与 checkpoint 身份；
3. 协议和与基线的可比性；
4. 核心指标、波动和失败案例；
5. 图、视频和原始数据链接；
6. 训练变量与因果限制；
7. 已知风险、未验证项和下一步。

报告必须保留退化和失败尝试，区分观察事实、推断和建议。涉及实机时，仿真结果不得表述为
安全证明；必须另列 actuator 余量、速度/力矩/温度限制和实机审核状态。
