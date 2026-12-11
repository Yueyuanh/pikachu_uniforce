# 论文与现有基础核查

核查日期：2026-12-11。下文区分本地记录、论文方法和本方案的设计建议。未运行模型评估。

## 1. 本地资料分别是什么

| 来源 | 核实的身份 | 本方案借鉴的部分 |
| --- | --- | --- |
| [`2609.13779v1.pdf`](../../2609.13779v1.pdf) | *Force-Aware Reinforcement Learning with Hybrid Sensorless Force Estimation for Wheeled-Legged Loco-Manipulation*；arXiv:2609.13779v1 | 广义动量观测器、带支撑接触约束的力分解、时序残差修正 |
| [`GEER2.pdf`](../../GEER2.pdf) | PDF 标题实际为 *CEER2: Directional and Tunable End-Effector and Root Compliance for Humanoid Loco-Manipulation*；arXiv:2609.38709v1 | 手部方向刚度、身体抗扰/受力跟随、高层残差与固定低层的组合 |
| [`UniFP/`](../../UniFP/) | *Learning a Unified Policy for Position and Force Control in Legged Loco-Manipulation* 的本地实现，README 指向 arXiv:2505.20829 | 力/位置命令联合训练、历史状态估力、虚拟交互外力 |

本项目沿用用户给定的 UniForce 名称。以上三个来源具有各自的方法和实现边界，迁移时分别标注。

在线身份来源：[力估计论文](https://arxiv.org/abs/2609.13779)、[CEER2](https://arxiv.org/abs/2609.38709)、[UniFP](https://arxiv.org/abs/2505.20829)、[UniFP 项目页](https://unified-force.github.io/)。本方案的具体参数提取自本地 PDF 与代码。

### 力估计论文：可迁移的主线

论文 II-B 至 II-D，公式 (3)-(16)、图 3：先从动力学得到混合扰动，再用接触可行性约束分配支撑力和末端力，最后通过因果 TCN 修正偏差。论文明确讨论了支撑力与末端力之间的分解歧义。

本地 PDF 第 5 页给出：50 Hz 数据，20 帧历史；TCN 的五个残差块 dilation 为 1、2、4、8、16，通道 64、kernel 3、dropout 0.1，Smooth-L1 监督。数据先按 rollout 分训练/验证/测试，再构造窗口。

迁移建议：先用这套估计思路，保留更简单的历史网络作基线。Pikachu 的脚底和肘部接触、23 个动作关节、执行器特性均需重新建模。论文中的轮腿动作和 PD 数值只用于理解原方法。

### CEER2：可迁移的响应定义

论文 III-A 至 III-E、图 2：手部目标位移为 `Δx = F/K`；身体受力跟随目标为 `v* = v_nom + F_net/B`；另有保持身体位置的 resistance 模式。低层具备 EE-root 跟踪接口，再冻结低层训练高层。

原文使用 100、200、400、600 N/m 的手部刚度锚点，以及 60、200 N·s/m 的身体阻尼。训练了 10 个手部专家，并按柔顺度 `C=1/K` 插值；身体模式采用离散选择。

迁移建议：借鉴局部与身体分开控制的结构。先做两个刚度档和一个阻尼档，测量实际响应后再扩展专家。头部旋转柔顺属于本项目新增研究项，CEER2 的结果主要覆盖手部平移与身体平面响应。

### UniFP：可复用的训练思想

本地实现基于 Isaac Gym，主要入口是 `legged_gym/envs/b2/legged_robot_b2z1_pos_force.py` 和 `b2z1_pos_force_config.py`。查看了 `compute_observations()`、外力注入、力相关奖励及训练配置。

迁移范围：命令采样、历史输入、受力目标生成思路。训练主线继续使用 mjlab_pikachu 的 MuJoCo/MuJoCo Warp；另建 Isaac Gym 训练栈会增加资产、关节与部署契约对齐工作。

## 2. pre_train 候选

下面路径均相对 [`mjlab_pikachu/`](../../../mjlab_pikachu/)。权重来自各目录 `CURRENT.json` 的显式指针，状态来自指针、promotion 和 sim2sim 源文件。没有执行摘要计算或比对。

| 用途 | checkpoint | 已有记录及使用建议 |
| --- | --- | --- |
| V038 双足站立 | `pre_train/rsl_rl/pikachu_v038/pilot/velocity-flat/biped-stand-hold-e08-23dof/E08-R01-26-11-30/model_999.pt` | `simulation-candidate`，`recommended=false`；记录写明 locomotion not passed。用于站立柔顺候选，先测稳定站立 |
| V038 四足 | `pre_train/rsl_rl/pikachu_v038/pilot/velocity-flat/crawl-posture-refine-e03-23dof/E03-R01-26-12-07/model_2250.pt` | `simulation-candidate`，`recommended=false`；用户指定供 sim2sim 使用。作为四足跟随的首选复测对象 |
| V0375 双足行走参考 | `pre_train/rsl_rl/pikachu_v0375/velocity-flat/biped-v037-source-e03-23dof/E03-R01-26-11-17/model_4997.pt` | 指针记录：命令 +0.64，实测 +0.5763 m/s；命令 -0.48，实测 -0.3895 m/s；单环境无跌倒。可作迁移参考，低速起停另测 |
| V0375 四足参考 | `pre_train/rsl_rl/pikachu_v0375/velocity-flat/crawl-yaw-window-reverse-sym-e04-23dof/E04-R01-26-11-25/model_2999.pt` | 指针记录后退门槛未通过：双臂窗口占比 79.1%，后腿相位偏移 RMS 从 0.1303 到 0.2013 rad。用于历史对照 |

V038 `preview/velocity-flat/` 两个指针仍指向 V0375 Task ID，文档中的历史性能应绑定 V0375 资产与配置。V038 的 CAD 零位转换和初始姿态在 `v0375_baseline.py` 中已有实现，可作为显式迁移入口的参考。

`src/mjlab/sim2sim/v038_pilot.py` 固定了当前 V038 双足与四足来源，和上述 V038 指针一致。所有候选均须经过本项目固定协议复测；本次只完成静态资料核查。

## 3. 当前代码提供了什么

路径相对 `mjlab_pikachu/`：

| 文件/接口 | 已确认事实 | 接入用途 |
| --- | --- | --- |
| `src/mjlab/tasks/velocity/config/pikachu_v038/__init__.py` | 独立注册双足、四足、stand-hold、posture-refine 等任务和 runner | 新交互任务单独注册，保留父任务语义 |
| `.../env_cfgs.py`、`v0375_baseline.py` | 继承 V0375 配方；有低速命令调整及资产迁移实现 | 基础复测、动作契约和命令接口复用 |
| `.../robot.py` | crawl 支撑几何含双脚、双肘；`left_hand/right_hand` site 加在 elbow link 上 | 四足接触建模与施力点定义；确认物理接触位置 |
| `src/mjlab/asset_zoo/robots/pikachu/pikachu_v038_constants.py` | 23 动作关节，左右臂各 4、左右腿各 5、头 3、尾 2 | 按实际顺序读写；手部优先平移与可达子空间，头部优先旋转 |
| `src/mjlab/entity/entity.py::write_external_wrench_to_sim()` | 世界系力/力矩写入 `xfrc_applied`，持续至下一次写入或 reset | 可重复外力注入；每步统一合成并显式清零 |
| `src/mjlab/entity/data.py::qfrc_actuator` | 仿真执行器贡献映射到关节 DoF；`joint_torques` 会抛异常 | 动力学估计器输入；硬件版本需另查力矩来源 |
| V038 两份存档 `config/env.yaml` 与仿真安全规范 | 存档 decimation=4；当前 sim2sim 控制周期记为 0.02 s | 初始按 50 Hz 设计；实现时从实际配置求 `dt` |

动作顺序见上述 constants：左臂 4 → 右臂 4 → 左腿 5 → 右腿 5 → head pitch/roll/yaw → tail pitch/yaw。scale、offset、clip、观测 normalizer 需绑定所选父 checkpoint 的有效配置。

## 4. 当前还缺什么

1. 已有速度策略尚无经本次核实的“任意手部位置目标 + 头部目标 + 身体速度”联合跟踪接口。局部柔顺要补训练这个接口。
2. 背部推力、绳索牵引、多位置接触的估计器及其独立测试集。
3. 可部署的基座速度/姿态、接触状态、关节力矩来源清单。仿真的真值应与硬件可用输入分栏。
4. 50 Hz 估计器和接触 QP 的吞吐、延迟实测；MuJoCo CPU 参考与 GPU 批量实现的一致性检查。
5. 有界柔顺参考、模式切换、失去牵引后的停步逻辑，以及它们和当前动作围栏的共同验证。

以上缺口均进入训练计划的阶段门槛，实施顺序避免让控制训练和估计误差互相掩盖。
