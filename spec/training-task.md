# 训练任务规范

## 任务身份

- 每个任务必须有唯一、稳定的 Task ID，并注册 train env、play env、RL config 和 runner。
- Task ID 应遵循 `Mjlab-{Category}-{Terrain}-{Robot}-{Variant}` 的现有语义，避免把日期写进 ID。
- 新增、替代、阻塞或废弃任务时，必须更新 `docs/task_lineage.md`，保留历史 Task ID 和状态。
- 每个任务必须使用独立且可识别的 W&B project/tags，不能落入默认 `mjlab` 混合项目。

## 配置设计

- 动作空间必须列出受控关节、顺序、scale、offset、clip 和 actuator limit 的关系。
- 设置足端抬高目标前，必须在实际 `raw clip → scale → offset → joint clip` 范围内验证左右腿的
  运动学可达性，并检查脚底姿态。不能用加大奖励弥补目标不可达；V035 V9 的 ±0.4 rad 膝目标
  和 7 cm 抬脚目标曾发生冲突。步态验收必须同时看双侧抬脚、交替支撑和接触时滑移。
- 观测必须区分 actor/critic，说明单位、坐标系、归一化、历史、噪声和延迟。
- 奖励与终止项必须说明物理含义、符号、量纲/归一化和主要失效模式。
- train/play 差异必须显式：随机化、课程、命令采样、终止、episode 时长和可视化不能隐式漂移。
- 任务特有坐标约定必须写清楚，例如 body frame、heading frame、world frame 或接触顺序。
- 逐脚计算奖励或指标时，必须按物理名称核对足高 frame、contact primary 和足端 site 的实际解析顺序；
  维度相同不代表左右脚相同。配置测试应包含“一脚支撑、另一脚摆动”的非对称样例，证明摆动脚
  不会被当作支撑脚罚滑移，落地峰值也来自同一脚。评估 manifest 保留原始名称和重排索引。
- 新变体应从明确基线继承，只覆盖必要差异。一次实验应当优先验证一个主要假设；若必须联动
  多项，报告中要承认无法单独归因。

## 分级验证

1. **静态测试**：配置可实例化，名称/维度/限位/顺序有效，关键不变量有单测。
2. **可选 `1-sanity/`**：需要时用 `zero` 和 `random` agent 检查 NaN、reset、奖励、终止和接触行为；
   产物测完可删，不作为门禁。
3. **可选 `2-smoke/`**：需要时用少量环境和迭代验证保存、resume、日志、评估和视频管线；产物测完
   可删，不作为门禁。
4. **`3-pilot/`**：晋级门禁。对新任务、核心训练语义变化或准备 full 候选时，用中等资源验证学习
   方向、停止条件和候选门槛；低风险续训可以引用既有 pilot 并跳过。
5. **`4-full/`**：晋级门禁。只在需要正式候选时放大已经冻结的配置，不在运行中修改源码或配置；
   结束后必须产出固定前进/后退 80% 速度评估。有自动入口的任务（当前仅 V036 crawl）用自动入口，
   其他任务用固定协议 evaluator。

`1-sanity`/`2-smoke` 成功只证明管线可运行，不证明策略能学会。训练回报升高也不等于任务目标达成。

## Play 扰动接口

- 新任务的 play 环境必须把主要机器人注册为 `scene["robot"]`，保留稳定、非空且可读的
  `body_names`，并提供 `body_com_pos_w`、`body_com_quat_w` 与
  `write_external_wrench_to_sim()`。满足该共享契约后，Viser 自动提供扰动工具；不得在每个任务中
  复制一套专用 PUSH 实现。
- Viser 的 Controlled push 必须支持选择 link、L1-L4 等级、局部水平 `+/-X`、`+/-Y`、世界
  `+/-wZ` 和有限持续时间。方向必须是单选，X/Y 标签按 Viser 画面轴与仿真 link 轴的既定转换
  显示，不能让界面箭头与实际受力相反。它只作用于当前显示的 env；多环境 play 不得把力广播到
  隐藏环境。
- Random aerial projectiles 与 Controlled push 是独立扰动源。弹丸必须是模型编译时加入的、带
  `freejoint` 和 sphere collision geom 的真实动态刚体，由 MuJoCo 计算飞行、接触与反弹；不得用
  Viser 箭头或 `xfrc_applied` 模拟命中。界面配置初速度，随机选择空中来向、可碰撞 link 和附近
  撞击点，结束后把刚体回收到场外。
- 新 Task ID 的静态/sanity 检查必须分别在 `num_envs=1` 和 `num_envs>1` 下触发一次 Controlled push，
  并启用至少一次 Random aerial projectile；检查无 shape error、只写选中 env、脉冲结束后外力清零，
  reset 后不残留 viewer wrench。需要训练抗扰性时，仍应另外注册可复现的训练期 event/curriculum；
  交互 Viewer 扰动不能冒充训练随机化。

## 热启动与续训

- 必须记录父 checkpoint 路径与 SHA-256、加载 actor/critic/optimizer 的范围、起始迭代和新增长度。
- 改变观测、动作语义、关节顺序或 normalizer 契约时，默认禁止直接续训；确需迁移时提供显式迁移
  代码和兼容测试。
- `max_iterations` 的含义必须按当前 runner 核对并写入 metadata，避免把“新增轮数”误当总轮数。
- 探索噪声是否继承或重置必须记录。

## 完成定义

一个训练任务只有同时满足以下条件才可称为“完成”：训练进程正常结束、最终 checkpoint 有哈希、
有效配置和代码状态可追溯、固定协议评估已完成、候选选择有记录。否则只能写“训练结束”、
“中断”或“待评估”，不能写“最终模型”。
